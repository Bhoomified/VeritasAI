"""Train and evaluate lightweight heads without serialising sklearn objects."""

from datetime import datetime, timezone
import csv, hashlib, json, time, zipfile
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn import metrics as M
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .v3_data import LABELS, discover, prepare, rgb
from .v3 import (
    SCHEMA,
    FILES,
    encoder,
    clip_visual,
    features,
    stack,
    logits,
    component,
    decide,
    digest,
    load_bundle,
)


def write(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False))


def fit(x, y):
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(
        scale.transform(x), y
    )
    return dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        weights=model.coef_.tolist(),
        bias=model.intercept_.tolist(),
    )


def metrics(y, p):
    k = p.shape[1]
    pred = p.argmax(1)
    confidence = p.max(1)
    bins = np.minimum(9, (confidence * 10).astype(int))
    ece = sum(
        abs((pred == y)[bins == i].sum() - confidence[bins == i].sum())
        for i in range(10)
    ) / len(y)
    m = dict(
        n=len(y),
        accuracy=M.accuracy_score(y, pred),
        balanced=M.balanced_accuracy_score(y, pred),
        macro_f1=M.f1_score(y, pred, average="macro", zero_division=0),
        weighted_f1=M.f1_score(y, pred, average="weighted", zero_division=0),
        mcc=M.matthews_corrcoef(y, pred),
        classes=M.classification_report(
            y, pred, labels=list(range(k)), output_dict=True, zero_division=0
        ),
        confusion=M.confusion_matrix(y, pred, labels=list(range(k))).tolist(),
        ece=float(ece),
        brier=float(np.mean(((p - np.eye(k)[y]) ** 2).sum(1)) / (2 if k == 2 else 1)),
        nll=M.log_loss(y, p, labels=list(range(k))),
    )
    truth = y != 0
    m.update(
        roc_auc=None,
        pr_auc=None,
        fnr=float(np.mean(pred[truth] == 0)) if truth.any() else None,
        fpr=float(np.mean(pred[~truth] != 0)) if (~truth).any() else None,
    )
    if k == 2:
        m.update(
            precision=m["classes"]["1"]["precision"] if (pred == 1).any() else None,
            recall=m["classes"]["1"]["recall"] if truth.any() else None,
            f1=(
                m["classes"]["1"]["f1-score"]
                if truth.any() or (pred == 1).any()
                else None
            ),
        )
    if len(set(y)) < k:
        m["undefined"] = (
            "One or more classes absent. AUC and rates without a denominator are unavailable."
        )
    if len(set(y)) == k:
        m["roc_auc"] = M.roc_auc_score(y, p[:, 1] if k == 2 else p, multi_class="ovr")
        if k == 2:
            tn, fp, fn, tp = np.array(m["confusion"]).ravel()
            f, t, _ = M.roc_curve(y, p[:, 1])
            i = np.argmin(abs(f + t - 1))
            pr, rc, _ = M.precision_recall_curve(y, p[:, 1])
            m.update(
                specificity=tn / (tn + fp),
                sensitivity=tp / (tp + fn),
                fpr=fp / (fp + tn),
                fnr=fn / (fn + tp),
                eer=float((f[i] + 1 - t[i]) / 2),
                pr_auc=M.auc(rc, pr),
            )
    return m


def plots(y, p, out):
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i in range(p.shape[1]):
        truth = (y == i).astype(int)
        x, t, _ = M.roc_curve(truth, p[:, i])
        pr, r, _ = M.precision_recall_curve(truth, p[:, i])
        obs, avg = calibration_curve(truth, p[:, i], n_bins=8)
        for ax, u, v, title in zip(
            axes,
            [x, r, avg],
            [t, pr, obs],
            ["ROC", "Precision vs recall", "Observed vs predicted"],
        ):
            ax.plot(u, v, label=LABELS[i])
            ax.set_title(title)
    axes[2].plot([0, 1], [0, 1], "k--")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "evaluation.png")
    plt.close(fig)


def tune(net, records, y, epochs, batch, seed, folder, patience, face_margin):
    """Transfer on train groups only. Neither the stack nor its calibration sees fitted validation examples."""
    from sklearn.model_selection import GroupShuffleSplit
    from .v3 import views, tensors

    train_ids = np.array([i for i, r in enumerate(records) if r["split"] == "train"])
    groups = [records[i]["group"] for i in train_ids]
    split = GroupShuffleSplit(n_splits=10, test_size=0.2, random_state=seed)
    for a, b in split.split(train_ids, groups=groups):
        if set(y[train_ids[a]]) == set(y[train_ids[b]]) == set(y):
            break
    else:
        raise ValueError("More independent train groups required for tuning")
    dev = next(net.parameters()).device
    head = torch.nn.Linear(1280, len(set(y))).to(dev)
    net.requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": head.parameters(), "lr": 0.001},
            {"params": net.features[-2:].parameters(), "lr": 0.00003},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    state = folder / "last.pt"
    best = folder / "best.pt"
    start, stale, minimum = 0, 0, float("inf")
    if state.exists():
        saved = torch.load(state, map_location=dev, weights_only=True)
        net.load_state_dict(saved["encoder"])
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start, stale, minimum = saved["progress"]
    for epoch in range(start, epochs):
        if stale >= patience:
            break
        torch.manual_seed(seed + epoch)
        net.features[-2:].requires_grad_(epoch > 0)
        # Keep BN statistics fixed on small batches.
        for training, indices in [(True, train_ids[a]), (False, train_ids[b])]:
            rng = np.random.default_rng(seed + epoch)
            total, count = 0.0, 0
            order = rng.permutation(indices)
            for offset in range(0, len(order), batch):
                images, targets = [], []
                for i in order[offset : offset + batch]:
                    crops = views(rgb(records[i]["path"]), face_margin)[0]
                    for x in crops:
                        if training and rng.random() < 0.5:
                            x = x[:, ::-1]
                        images.append(x)
                        targets.append(y[i])
                opt.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    for j in range(0, len(images), batch):
                        out = head(net(tensors(images[j : j + batch], dev)))
                        loss = torch.nn.functional.cross_entropy(
                            out,
                            torch.tensor(targets[j : j + batch], device=dev),
                            reduction="sum",
                        )
                        if training:
                            (loss / len(images)).backward()
                        total += loss.item()
                        count += len(out)
                if training:
                    opt.step()
            value = total / count
        scheduler.step()
        print("Epoch", epoch + 1, "validation CE", round(value, 5))
        if value < minimum:
            minimum, stale = value, 0
            torch.save(net.state_dict(), folder / "best.tmp")
            (folder / "best.tmp").replace(best)
        else:
            stale += 1
        torch.save(
            dict(
                encoder=net.state_dict(),
                head=head.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                progress=(epoch + 1, stale, minimum),
            ),
            folder / "last.tmp",
        )
        (folder / "last.tmp").replace(state)
    net.load_state_dict(torch.load(best, map_location=dev, weights_only=True))
    net.requires_grad_(False)
    return digest(best)


def train(
    root,
    work,
    mode="balanced",
    batch=16,
    seed=42,
    holdout=(),
    amp=False,
    epochs=0,
    patience=4,
    face_margin=1.25,
    cap=None,
    stage="all",
    clip=False,
):
    if (
        batch < 1
        or epochs < 0
        or patience < 1
        or not 1 <= face_margin <= 2
        or stage not in {"all", "prepare", "tune", "features"}
    ):
        raise ValueError("Invalid training configuration")
    start = time.monotonic()
    work = Path(work)
    cache = work / "cache" / SCHEMA / ("amp" if amp else "fp32")
    out = work / "veritasai_outputs"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "status.json", {"complete": False})
    target = work / (
        "Smoke_ONLY.zip" if mode == "smoke" else "VeritasAI_Trained_Models.zip"
    )
    if target.exists():
        raise FileExistsError(
            f"Preserve {target}. Choose a new work folder or move the previous archive first."
        )
    records = prepare(
        discover(root),
        seed,
        32 if mode == "smoke" else (cap or {"balanced": 1500, "full": None}[mode]),
        holdout,
    )
    labels = LABELS[: len(set(r["label"] for r in records))]
    k = len(labels)
    y = np.array([labels.index(r["label"]) for r in records])
    summary = [
        {
            key: r[key]
            for key in (
                "sha",
                "split",
                "label",
                "group",
                "width",
                "height",
                "codec",
                "dataset",
                "phash",
            )
        }
        for r in records
    ]
    for item, row in zip(summary, records):
        for field in ("generator", "manipulation_type", "generator_version"):
            item[field] = row.get(field, "") or ""
    write(out / "splits.json", summary)
    print(Counter((r["split"], r["label"], r["codec"]) for r in records))
    if stage == "prepare":
        return out
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    try:
        net = encoder().to(device)
    except Exception as exc:
        raise RuntimeError(
            "EfficientNet-B0 weights required. Enable Kaggle internet or populate the torchvision cache."
        ) from exc
    cfg = dict(
        face_margin=face_margin,
        source={
            name: digest(Path(__file__).with_name(name))
            for name in ("v3.py", "v3_data.py", "v3_train.py", "v3_eval.py")
        },
        seed=seed,
        batch=batch,
        mode=mode,
        epochs=epochs,
        patience=patience,
        opencv=cv2.__version__,
        torch=str(torch.__version__),
        amp=amp,
        split=digest(out / "splits.json"),
    )
    cfg["clip"] = clip
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    cache = cache / key
    cache.mkdir(parents=True, exist_ok=True)
    if epochs:
        cache = cache / tune(
            net, records, y, epochs, batch, seed, cache, patience, face_margin
        )
        cache.mkdir(exist_ok=True)
    if stage == "tune":
        return out
    if clip:
        net.clip_visual = clip_visual(True).to(device)
    data = []
    for offset in range(0, len(records), batch):
        rows = records[offset : offset + batch]
        paths = [cache / (r["sha"] + ".json") for r in rows]
        missing = [(r, p) for r, p in zip(rows, paths) if not p.exists()]
        if missing:
            vals = features(
                net,
                [rgb(r["path"]) for r, _ in missing],
                batch,
                amp,
                face_margin=face_margin,
            )
            for (_, p), (v, info) in zip(missing, vals):
                tmp = p.with_suffix(".tmp")
                write(tmp, [{n: x.tolist() for n, x in v.items()}, info])
                tmp.replace(p)
        data.extend(json.loads(p.read_text()) for p in paths)
        if offset % (batch * 25) == 0:
            print("Cached", offset + len(rows), "/", len(records))

    if stage == "features":
        return out

    def ids(part):
        return [i for i, r in enumerate(records) if r["split"] == part]

    branches = {}
    for name in ("whole", "frequency", "noise", "patch", "face", "clip"):
        idx = [i for i in ids("train") if name in data[i][0]]
        if len(set(y[idx])) == k and min(Counter(y[idx]).values()) >= 2:
            branches[name] = fit([data[i][0][name] for i in idx], y[idx])
    scores = [component(branches, v, k) for v, _ in data]
    z = np.stack([stack(s) for s in scores])
    f = ids("fusion")
    heads = dict(branches=branches, fusion=fit(z[f], y[f]))
    raw = logits(heads["fusion"], z)
    c = ids("calibration")

    def temp(a, c=c):
        return float(
            minimize_scalar(
                lambda t: M.log_loss(y[c], softmax(a[c] / t, axis=1)),
                bounds=(0.1, 20),
                method="bounded",
            ).x
        )

    temperature = temp(raw)
    prob = softmax(raw / temperature, axis=1)
    confidence = prob[c].max(1)
    correct = prob[c].argmax(1) == y[c]
    cutoff = next(
        (
            float(t)
            for t in np.arange(0.55, 0.96, 0.025)
            if (confidence >= t).sum() >= max(4, len(c) // 4)
            and correct[confidence >= t].mean() >= 0.8
        ),
        1.0,
    )
    spec = dict(
        schema=SCHEMA,
        architecture="ImageNet EfficientNet-B0"
        + (" + OpenAI CLIP ViT-B/32" if clip else "")
        + ", standardized logistic heads, logistic stack",
        input_rgb=[224, 224, 3],
        feature_order=list(branches),
        device=device,
        preprocessing={
            "face_margin": face_margin,
            "jpeg": 90,
            "patch_sizes": [128, 224, 256],
        },
        calibration="temperature",
        limitations=["Domain dependent", "No mask or generator identification"],
        parameters=sum(p.numel() for p in net.parameters()),
        configuration=cfg,
        configuration_sha256=key,
        labels=labels,
        mode=mode,
        temperature=temperature,
        minimum=cutoff,
        seed=seed,
        amp=amp,
        datasets=sorted(set(r["dataset"] for r in records if r["split"] == "train")),
        split_sha256=digest(out / "splits.json"),
        date=datetime.now(timezone.utc).isoformat(),
        eligible=bool(
            mode != "smoke"
            and cutoff < 1
            and min(Counter(y[c]).values()) >= 20
            and M.balanced_accuracy_score(y[c], prob[c].argmax(1)) > 1 / k
        ),
    )
    test = ids("test")
    results = {
        "fusion": metrics(y[test], prob[test]),
        "uncalibrated": metrics(y[test], softmax(raw[test], axis=1)),
    }
    votes = []
    spec["branch_temperature"] = {}
    for n in branches:
        valid = [i for i in c if scores[i][n] is not None]
        a = np.array([s[n] if s[n] is not None else np.zeros(k) for s in scores])
        usable = [i for i in test if scores[i][n] is not None]
        if len(set(y[valid])) == k:
            spec["branch_temperature"][n] = temp(a, valid)
            q = softmax(a / spec["branch_temperature"][n], axis=1)
            if usable:
                results[n] = metrics(y[usable], q[usable])
            q[[i for i, s in enumerate(scores) if s[n] is None]] = np.nan
            votes.append(q)
        if mode == "full":
            reduced = np.stack(
                [stack({name: v for name, v in s.items() if name != n}) for s in scores]
            )
            alt = logits(fit(reduced[f], y[f]), reduced)
            results["without_" + n] = metrics(
                y[test], softmax(alt[test] / temp(alt), axis=1)
            )
    results["mean"] = metrics(y[test], np.nanmean(votes, axis=0)[test])
    picks = [
        i for i in test if decide(spec, heads, *data[i])["category"] != "inconclusive"
    ]
    results["fusion"].update(
        coverage=len(picks) / len(test),
        selective_accuracy=(
            float(np.mean(y[picks] == prob[picks].argmax(1))) if picks else None
        ),
    )
    results["fusion"].update(
        abstention=1 - len(picks) / len(test),
        selective_risk=1 - results["fusion"]["selective_accuracy"] if picks else None,
    )
    from .v3_eval import diagnostics, transforms

    for r, (_, info) in zip(records, data):
        r["quality"] = "poor" if info["poor"] else "usable"
    diagnostics(records, test, c, y, prob, results, out, seed)
    if mode == "full":
        for subset in [("face", "whole"), ("face", "frequency"), ("whole", "noise")]:
            if set(subset) <= branches.keys():
                reduced = np.stack([stack({n: s[n] for n in subset}) for s in scores])
                alt = logits(fit(reduced[f], y[f]), reduced)
                results["+".join(subset)] = metrics(
                    y[test], softmax(alt[test] / temp(alt), axis=1)
                )
    for source in sorted(set(r["dataset"] for r in records)):
        for part in ("test", "external"):
            subset = [i for i in ids(part) if records[i]["dataset"] == source]
            if subset:
                results[part + "/" + source] = metrics(y[subset], prob[subset])
    for key in sorted(set(r.get("generator", "") for r in records) - {""}):
        subset = [i for i in ids("external") if records[i].get("generator") == key]
        if subset:
            results["generator/" + key] = metrics(y[subset], prob[subset])
    # Use external reference negatives only. Other generators never enter this contrast.
    for family in sorted(set(holdout)):
        external = ids("external")
        positives = [
            i for i in external if records[i].get("generator") == family and y[i] == 1
        ]
        negatives = [i for i in external if y[i] == 0]
        if positives and negatives:
            subset = negatives + positives
            results["unseen_vs_camera/" + family] = metrics(y[subset], prob[subset])
    for name, op in transforms().items():
        subset = test[: min(len(test), 256)] if mode != "full" else test
        changed = []
        for j in range(0, len(subset), batch):
            for v, _ in features(
                net,
                [op(rgb(records[i]["path"])) for i in subset[j : j + batch]],
                batch,
                face_margin=face_margin,
            ):
                changed.append(stack(component(branches, v, k)))
        results[name] = metrics(
            y[subset], softmax(logits(heads["fusion"], changed) / temperature, axis=1)
        )
    plots(y[test], prob[test], out)
    with (out / "comparison.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "n", "accuracy", "macro_f1", "ece"])
        for n, r in results.items():
            w.writerow([n, r["n"], r["accuracy"], r["macro_f1"], r["ece"]])
    spec["elapsed_seconds"] = time.monotonic() - start
    spec["peak_cuda_bytes"] = (
        torch.cuda.max_memory_allocated() if device == "cuda" else None
    )
    write(out / "manifest.json", spec)
    write(out / "heads.json", heads)
    write(out / "metrics.json", results)
    torch.save(net.cpu().state_dict(), out / "encoder.pt")
    (out / "card.md").write_text(
        f"# {SCHEMA}\n{spec['architecture']} ({epochs} requested tuning epochs), logistic heads and temperature scaling. Mode {mode}. Review splits and permissions before installation. No generator attribution, verified provenance or localisation.\n"
    )
    write(out / "checksums.json", {n: digest(out / n) for n in FILES})
    load_bundle(out, testing=True)
    if mode == "smoke" or spec["eligible"]:
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
            for n in sorted(FILES | {"checksums.json"}):
                zf.write(out / n, n)
        print(target, digest(target))
    else:
        print("Calibration gate failed. Research outputs only.")
    write(out / "status.json", dict(complete=True, seconds=time.monotonic() - start))
    return out
