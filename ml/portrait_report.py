"""Publishable aggregate results for ml.portrait_pilot."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def report(out):
    out = Path(out)
    data = json.loads((out / "metrics.json").read_text())
    models = data["models"]
    names = {"baseline": "Frozen encoder", "fine_tuned": "Last two stages tuned"}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    fig.suptitle("VeritasAI   /   FFHQ and StyleGAN2 portraits", fontsize=15, weight="bold")
    for ax, (stage, name), color in zip(axes[1:], names.items(), ["#335975", "#006f70"]):
        curve = [row for row in data["history"] if row["stage"] == stage]
        axes[0].plot([r["epoch"] for r in curve], [r["val_auc"] for r in curve],
                     "o-", label=name, color=color)
        m = models[stage]["test"]
        c = m["confusion"]
        matrix = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(map(max, matrix)))
        for i in range(2):
            for j in range(2):
                n = matrix[i][j]
                ax.text(j, i, str(n), ha="center", va="center", fontsize=15,
                        color="white" if n > max(map(max, matrix))/2 else "#122235")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Real", "Generated"],
               yticklabels=["Real", "Generated"], ylabel="Actual", xlabel="Predicted",
               title=f"{name}\nTest accuracy {m['accuracy']:.1%}")
    axes[0].set(title="Model selection", xlabel="Epoch within stage", ylabel="Validation ROC-AUC")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.2)
    fig.savefig(out/"comparison.png", dpi=150)
    plt.close(fig)
    lines = [
        "# VeritasAI portrait classification pilot",
        "",
        f"Validation selected **{names[data['selected_by_validation']]}** before test evaluation.",
        "This experiment covers real FFHQ portraits and StyleGAN2 faces from one collection.",
        "It does not establish performance on other generators, face swaps, videos or general photographs.",
        "",
        "![Validation curves and held-out test confusion matrices](comparison.png)",
        "",
        "## Held-out test results",
        "",
        "The first table applies the fitted threshold to every usable test face, before human review.",
        "",
        "| EfficientNet-B0 | Accuracy | ROC-AUC | PR-AUC | Precision | Recall | F1 | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in names.items():
        m = models[key]["test"]
        scores = [f"{m[k]:.4f}" if m[k] is not None else "—"
                  for k in ["roc_auc", "pr_auc", "precision", "recall", "f1", "ece"]]
        lines.append(f"| {name} | {m['accuracy']:.2%} | " + " | ".join(scores) + " |")
    lines += ["", "## Review policy", "",
              "The second table shows the results after withholding scores inside the uncertainty band.",
              "Risk is the fraction wrong among automatic decisions. The 10% calibration target is empirical.",
              "", "| Model | Threshold | Band ± | Decided | To review | Error among decided |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, name in names.items():
        m = models[key]["test"]
        p = m["policy"]
        n = round(m["n"] * p["coverage"])
        risk = "—" if p["selective_risk"] is None else f"{p['selective_risk']:.2%}"
        lines.append(f"| {name} | {p['threshold']:.4f} | {p['band']:.2f} | {n} | {m['n']-n} | {risk} |")
    lines += ["", "## Data and limitations", "",
              f"[Source images and labels]({data['source'][:-4]}/tree/{data['revision']}) · "
              f"seed {data['seed']} · {data['device']} · [raw measurements](metrics.json)",
              "", "| Partition | Real | Generated |", "|---|---:|---:|"]
    for key, s in data["splits"].items():
        lines.append(f"| {key} | {s['real']} | {s['generated']} |")
    lines += ["", f"Of 6,000 inputs, {data['excluded']['near_duplicate']} perceptual near-duplicates "
              f"and {data['excluded']['no_face']} without a usable face were excluded.",
              "The test partition comes from data_crossval. Identity labels were unavailable, so repeated identities cannot be ruled out.",
              "The real files were PNG and generated files JPEG. We matched JPEG settings before a shared quality-95 pass.",
              "Differences in source processing may still influence results. Use an independent dataset before deployment.",
              "", "Training used ImageNet features, a linear head and then two unfrozen encoder stages.",
              "Early stopping used validation ROC-AUC. Platt scaling, Youden threshold and the review band used a separate calibration split.",
              "The confusion matrices use all usable test faces. Neither model has been evaluated with actual human reviewers."]
    (out/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    import sys
    report(sys.argv[1])
