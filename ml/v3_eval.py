"""Fixed operating points and diagnostic plots. No external or test labels used to fit."""

import numpy as np
import cv2


def jpeg(x, q):
    return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def transforms():
    def crop(x):
        h, w = x.shape[:2]
        return x[h // 10 : h - h // 10, w // 10 : w - w // 10]

    def scale(x, f):
        return cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)

    return {
        "jpeg60": lambda x: jpeg(x, 60),
        "blur": lambda x: cv2.GaussianBlur(x, (7, 7), 2),
        "resize": lambda x: scale(x, 0.6),
        "central_crop": crop,
        "simulated_screenshot": lambda x: scale(scale(x, 1.3), 1 / 1.3),
        "colour": lambda x: np.clip(x * [1.08, 1, 0.94], 0, 255).astype("uint8"),
        "sharpen": lambda x: cv2.addWeighted(
            x, 1.5, cv2.GaussianBlur(x, (5, 5), 1), -0.5, 0
        ),
        "repeated_jpeg": lambda x: jpeg(jpeg(x, 85), 75),
        "simulated_messaging": lambda x: jpeg(scale(x, 0.75), 70),
    }


def diagnostics(records, test, cal, y, p, results, out, seed):
    from .v3_train import metrics
    import matplotlib.pyplot as plt

    y = np.asarray(y)
    groups = {}
    for i in test:
        groups.setdefault(records[i]["group"], []).append(i)
    if len(groups) >= 30:
        rng = np.random.default_rng(seed)
        correct = p.argmax(1) == y
        counts = np.array([[correct[g].sum(), len(g)] for g in groups.values()])
        draws = counts[rng.integers(len(counts), size=(500, len(counts)))].sum(1)
        results["fusion"]["group_accuracy_ci95"] = np.quantile(
            draws[:, 0] / draws[:, 1], [0.025, 0.975]
        ).tolist()
    reference = 1 - p[cal, 0][y[cal] == 0]
    fixed = {}
    for fpr in [0.01, 0.05]:
        if len(reference) * fpr >= 1:
            threshold = float(np.quantile(reference, 1 - fpr, method="higher"))
            ai = 1 - p[test, 0] > threshold
            fixed[str(fpr)] = dict(
                threshold=threshold,
                recall=float(ai[y[test] != 0].mean()),
                realised_fpr=float(ai[y[test] == 0].mean()),
            )
    results["fusion"]["fixed_fpr"] = fixed or None
    for field in ("generator", "manipulation_type", "codec", "quality"):
        for split in ("test", "external"):
            bins = {}
            for i, r in enumerate(records):
                name = r.get(field)
                if name and r["split"] == split:
                    bins.setdefault(name, []).append(i)
            for name, idx in bins.items():
                results[f"{split}/{field}/{name}"] = metrics(y[idx], p[idx])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4))
    cm = np.array(results["fusion"]["confusion"])
    a.imshow(cm, cmap="Blues")
    for (i, j), n in np.ndenumerate(cm):
        a.text(
            j, i, str(n), ha="center", color="white" if n > cm.max() / 2 else "black"
        )
    a.set(
        xlabel="Prediction",
        ylabel="Reference",
        title="Test confusion matrix",
        xticks=range(len(cm)),
        yticks=range(len(cm)),
    )
    ids = np.argsort(-p[test].max(1))
    errors = (p[test].argmax(1) != y[test])[ids]
    count = np.arange(1, len(ids) + 1)
    b.plot(count / len(ids), np.cumsum(errors) / count)
    b.set(
        xlabel="Coverage",
        ylabel="Error among decided",
        title="Confidence-only risk curve",
    )
    fig.tight_layout()
    fig.savefig(out / "risk.png")
    plt.close(fig)
