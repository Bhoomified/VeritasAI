"""Paper tables and figures generated ONLY from result files.

  python -m ml.report --results results/ --bench results/benchmarks --out paper/generated

Inputs
  results/results.csv          rows appended by ml.train_head / ml.finetune (mean±std over seeds)
  results/benchmarks/*.json    raw efficiency measurements from ml.benchmark
Outputs (in --out)
  efficiency.md / efficiency.tex     backbone + detector cost tables
  accuracy.md / accuracy.tex         accuracy table (omitted if no real runs exist)
  latency_backbones.png              horizontal bar chart of CPU latency
  auc_vs_cost.png                    test / cross-dataset AUC against per-video GMACs (if real runs exist)
  report.json                        provenance: which files produced which artefact

Rows flagged `synthetic=True` (fixture runs that only verify code paths) are always excluded.
Nothing is ever interpolated or filled in: a missing metric is printed as "--".
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ACC_COLS = [("test_roc_auc", "Test AUC"), ("test_eer", "Test EER"), ("test_ece", "Test ECE"),
            ("test_coverage", "Coverage")]
# chart colours: one series -> one hue; the proposed backbone is the highlighted bar
BAR, FOCUS, INK, GRID = "#2a4a6e", "#338ced", "#1b2433", "#d5dbe3"


def mean_of(v):
    """'0.8123±0.0100' -> 0.8123 ; '' / None -> None."""
    if v in (None, ""):
        return None
    try:
        return float(str(v).split("±")[0])
    except ValueError:
        return None


def load_runs(results_dir: Path) -> list[dict]:
    p = Path(results_dir) / "results.csv"
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return [r for r in csv.DictReader(f) if str(r.get("synthetic", "False")).lower() != "true"]


def latest_json(bench_dir: Path, pattern: str):
    files = sorted(Path(bench_dir).glob(pattern))
    return (json.loads(files[-1].read_text()), str(files[-1])) if files else (None, None)


def _fmt(v, d=2):
    return "--" if v is None else f"{v:.{d}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out) + "\n"


def tex_table(header, rows, caption, label):
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$").replace("×", r"$\times$")
    cols = "l" + "r" * (len(header) - 1)
    body = "\n".join(" & ".join(esc(c) for c in r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[t]\n\\centering\\footnotesize\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{' & '.join(esc(h) for h in header)} \\\\\n\\midrule\n"
            f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def efficiency_rows(bb, models):
    rows_b, rows_m = [], []
    base = next((r for r in (bb or []) if r["model"] == "resnext50_32x4d"), None)
    for r in bb or []:
        red = base["gmacs_per_video"] / r["gmacs_per_video"] if base else None
        rows_b.append([r["model"], _fmt(r["params_M"]), _fmt(r["gmacs_per_video"]), _fmt(r["mean_ms"], 1),
                       _fmt(r["p95_ms"], 1), (_fmt(red, 1) + "×") if red else "--"])
    for r in models or []:
        rows_m.append([r["model"], _fmt(r["params_M"]), _fmt(r["gmacs_per_video"]), _fmt(r["mean_ms"], 1),
                       _fmt(r["p95_ms"], 1)])
    return rows_b, rows_m


def variant(r) -> str:
    """Head plus what distinguishes the run: the --tag suffix of run_id and a non-default frame count."""
    head, rid = r.get("head", ""), r.get("run_id", "")
    tag = rid.split(head, 1)[1].lstrip("_") if head and head in rid else ""
    frames = str(r.get("frames", ""))
    return head + (f" [{tag}]" if tag else "") + (f" [{frames} frames]" if frames and frames != "16" else "")


def accuracy_rows(runs):
    rows = []
    for r in runs:
        cross = [k for k in r if k.startswith("cross") and k.endswith("_roc_auc")]
        rows.append([r.get("approach", ""), r.get("backbone", ""), variant(r), r.get("dataset", ""),
                     r.get("val_auc_best", "--")] + [r.get(c) or "--" for c, _ in ACC_COLS]
                    + ["; ".join(f"{k.split('_')[0]} {r[k]}" for k in cross) or "--",
                       r.get("gmacs", r.get("gflops", "--")) or "--"])
    return rows


def plot_latency(bb, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bb = sorted(bb, key=lambda r: r["mean_ms"])
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(bb) + 0.9))
    y = range(len(bb))
    ax.barh(y, [r["mean_ms"] for r in bb], height=0.55,
            color=[FOCUS if r["model"] == "efficientnet_b0" else BAR for r in bb])
    for i, r in enumerate(bb):
        ax.text(r["mean_ms"], i, f"  {r['mean_ms']:.0f} ms", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), [r["model"] for r in bb], fontsize=8)
    ax.set_xlabel("Mean CPU latency per 16-frame video (ms)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, max(r["mean_ms"] for r in bb) * 1.18)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_auc_vs_cost(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [(mean_of(r.get("gmacs") or r.get("gflops")), mean_of(r.get("test_roc_auc")), r) for r in runs]
    pts = [p for p in pts if p[0] and p[1] is not None]
    if not pts:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=36, color=FOCUS, label="Test (in-domain)", zorder=3)
    cx = [(p[0], mean_of(next((v for k, v in p[2].items() if k.startswith("cross") and k.endswith("_roc_auc")), None)))
          for p in pts]
    cx = [c for c in cx if c[1] is not None]
    if cx:
        ax.scatter([c[0] for c in cx], [c[1] for c in cx], s=36, marker="s", color="#e76624", label="Cross-dataset", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("GMACs per video (log scale)")
    ax.set_ylabel("ROC-AUC")
    ax.grid(color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def build(results_dir, bench_dir, out) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prov = {"results_dir": str(results_dir), "artefacts": {}}
    bb, f_bb = latest_json(bench_dir, "bench_backbones_*.json")
    md, f_md = latest_json(bench_dir, "bench_models_*.json")
    rows_b, rows_m = efficiency_rows(bb and bb["backbones"], md and md["models"])
    if rows_b or rows_m:
        hb = ["Backbone", "Params (M)", "GMACs/video", "Mean ms", "p95 ms", "MAC reduction"]
        hm = ["Detector", "Params (M)", "GMACs/video", "Mean ms", "p95 ms"]
        env = (bb or md)["env"]
        note = f"\nMeasured on {env['cpu']}, {env['torch_threads']} threads, PyTorch {env['torch']}, 16 frames at 224 px.\n"
        (out / "efficiency.md").write_text(md_table(hb, rows_b) + "\n" + md_table(hm, rows_m) + note)
        (out / "efficiency.tex").write_text(
            (tex_table(hb, rows_b, "Backbone cost per 16-frame video (CPU, batch 1).", "tab:backbones") if rows_b else "")
            + (tex_table(hm, rows_m, "Complete detector cost per video (CPU, batch 1).", "tab:detectors") if rows_m else ""))
        prov["artefacts"]["efficiency"] = [f for f in (f_bb, f_md) if f]
    if bb:
        plot_latency(bb["backbones"], out / "latency_backbones.png")
        prov["artefacts"]["latency_backbones.png"] = [f_bb]
    runs = load_runs(results_dir)
    prov["real_runs"] = len(runs)
    if runs:
        ha = ["Approach", "Backbone", "Head", "Train data", "Val AUC"] + [h for _, h in ACC_COLS] + ["Cross AUC", "GMACs"]
        rows = accuracy_rows(runs)
        (out / "accuracy.md").write_text(md_table(ha, rows))
        (out / "accuracy.tex").write_text(tex_table(ha, rows, "Detection results (mean $\\pm$ std over seeds).", "tab:accuracy"))
        prov["artefacts"]["accuracy"] = [str(Path(results_dir) / "results.csv")]
        if plot_auc_vs_cost(runs, out / "auc_vs_cost.png"):
            prov["artefacts"]["auc_vs_cost.png"] = [str(Path(results_dir) / "results.csv")]
    else:
        (out / "accuracy.md").write_text("No real (non-synthetic) training runs recorded yet; no accuracy is reported.\n")
    (out / "report.json").write_text(json.dumps(prov, indent=1))
    return prov


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--bench", default="results/benchmarks")
    ap.add_argument("--out", default="paper/generated")
    a = ap.parse_args(argv)
    print(json.dumps(build(Path(a.results), Path(a.bench), Path(a.out)), indent=1))


if __name__ == "__main__":
    main()
