"""Draws the paper figures from the saved test-split tables in results/ (no model or GPU needed).

  python paper/make_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R02 = ROOT / "results" / "02_train_router"
R03 = ROOT / "results" / "03_answer_cascades"
OUT = Path(__file__).resolve().parent / "figures" / "fig_policies.png"
BLUE, YELLOW, RED, GREEN, GREY = "#1F4E9C", "#E3A800", "#C8102E", "#5FA65A", "#7f7f7f"


def rows(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return {r["policy"]: r for r in csv.DictReader(f)}


def point(r: dict) -> tuple:
    return float(r["gflops/query"]) / 1000.0, 100 * float(r["accuracy"])


def main() -> None:
    q, c = rows(R02 / "results_test.csv"), rows(R03 / "cascade_results_test.csv")
    hull = json.loads((R02 / "results.json").read_text())["fixed_mix_frontier"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    ax.plot([h[0] / 1000 for h in hull], [100 * h[1] for h in hull], "--", color=GREEN, lw=2,
            label="fixed-agent mix (no router)", zorder=1)
    for name in ["A_direct_small", "B_direct_large", "C_rag_small", "D_rag_large", "E_iterative_large"]:
        x, y = point(q["always " + name])
        ax.scatter(x, y, marker="s", s=30, color="black", zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(5, -11), fontsize=7.5)
    question_only = [("router: correctness @ tau*", BLUE, "neural router, correctness"),
                     ("router: oracle @ tau*", BLUE, "neural router, oracle label"),
                     ("kNN (k=15) @ tau*", YELLOW, "kNN"),
                     ("logistic regression, correctness @ tau*", RED, "logistic regression")]
    for key, col, lab in question_only:
        x, y = point(q[key])
        hollow = key.startswith("router: oracle")
        ax.scatter(x, y, marker="o", s=42, color="white" if hollow else col, edgecolor=col if hollow else "white",
                   lw=1.4 if hollow else 0.6, zorder=4, label=("question-only: " + lab) if lab else None)
    cascades = [("learned, A+C signals (else E) @ tau*", BLUE, "cascade: learned A+C, else E"),
                ("agreement rule (A+C, else E) @ tau*", YELLOW, "cascade: agreement rule, else E"),
                ("learned, C signals only (else E) @ tau*", RED, "cascade: learned C only, else E"),
                ("learned, A+C signals (else D) @ tau*", GREY, "cascade: learned A+C, else D")]
    for key, col, lab in cascades:
        x, y = point(c[key])
        ax.scatter(x, y, marker="^", s=52, color=col, edgecolor="black", lw=0.5, zorder=4, label=lab)
    x, y = point(c["perfect accept (upper bound) @ tau*"])
    ax.scatter(x, y, marker="D", s=40, color="white", edgecolor="black", lw=1.2, zorder=4,
               label="cascade ceiling (C kept exactly when right)")
    x, y = point(q["oracle (upper bound)"])
    ax.scatter(x, y, marker="*", s=170, color="black", zorder=4, label="oracle router")
    ax.set_xlabel("mean compute per question (TFLOPs)")
    ax.set_ylabel("answer accuracy (%)")
    ax.set_xlim(-0.5, 21)
    ax.set_ylim(10, 65)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.8, loc="lower right", frameon=True)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print("wrote", OUT)
    oracle_split()
    shared_range()
    by_dataset()


def oracle_split() -> None:
    """Where the oracle's accuracy comes from (test split; counts from the per-question answers, Section 4)."""
    parts = [("always E is right", 45.7, BLUE), ("C right, E wrong", 4.3, YELLOW),
             ("only A, B or D right", 11.0, GREEN), ("no agent right", 39.0, RED)]
    fig, ax = plt.subplots(figsize=(7.2, 2.1), dpi=200)
    left = 0.0
    for lab, v, col in parts:
        ax.barh(0, v, left=left, color=col, edgecolor="white", lw=1.5, height=0.55, label=f"{lab} ({v:.1f})")
        if v > 8:
            ax.text(left + v / 2, 0, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if col in (BLUE, RED) else "black")
        left += v
    ax.axvline(61.0, color="black", lw=1, ls=":")
    ax.text(61.8, -0.45, "oracle 61.0%", ha="left", va="top", fontsize=7.5)
    ax.set_xlim(0, 100); ax.set_ylim(-0.75, 0.4); ax.set_yticks([])
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.45))
    ax.set_xlabel("share of the 300 test questions (%)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = OUT.parent / "fig_oracle_split.png"; fig.savefig(out, facecolor="white"); print("wrote", out)


def shared_range() -> None:
    """Mean accuracy over the compute range all question-only curves cover (15.6-17.6 TFLOPs)."""
    r = json.loads((R02 / "results.json").read_text())["mean_accuracy_shared_range"]
    items = [("kNN, oracle label", "kNN (k=15)", YELLOW), ("neural router, correctness", "router: correctness", BLUE),
             ("fixed-agent mix", "fixed-agent mix (no router)", GREEN),
             ("neural router, no gate", "router: oracle, no gate (ablation)", BLUE),
             ("neural router, oracle label", "router: oracle", BLUE),
             ("logistic regression, correctness", "logistic regression, correctness", RED)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    for i, (lab, key, col) in enumerate(items):
        m, sd = r[key]
        ax.errorbar(100 * m, i, xerr=100 * sd if sd else None, fmt="o", color=col, ms=8, capsize=3, lw=1.2)
        ax.text(100 * m + 0.15 + 100 * sd, i, f"{100 * m:.1f}", va="center", fontsize=8)
    ax.set_yticks(range(len(items)), [i[0] for i in items], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(44, 46.5); ax.set_ylim(len(items) - 0.4, -0.6)
    ax.set_xlabel("mean accuracy over 15.6-17.6 TFLOPs per question (%)")
    ax.grid(axis="x", alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = OUT.parent / "fig_shared_range.png"; fig.savefig(out, facecolor="white"); print("wrote", out)


def by_dataset() -> None:
    """Best cascade against always E, per dataset, with the share of questions escalated."""
    rows_ = json.loads((R03 / "cascade_results.json").read_text())["by_dataset"]
    names = {"hotpotqa": "HotpotQA", "musique": "MuSiQue", "nq_open": "NQ-Open", "squad": "SQuAD"}
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    w = 0.38
    for i, r in enumerate(rows_):
        ax.bar(i - w / 2, 100 * r["always_E_iterative_large_acc"], w, color=GREEN, label="always E" if i == 0 else None)
        ax.bar(i + w / 2, 100 * r["cascade_acc"], w, color=BLUE, label="best cascade" if i == 0 else None)
        ax.text(i + w / 2, 100 * r["cascade_acc"] + 1.5,
                f"{100 * r['escalation_rate']:.0f}% escalated\n{100 * r['cost_vs_strongest']:.0f}% of E's compute",
                ha="center", fontsize=7)
    ax.set_xticks(range(len(rows_)), [names[r["index"]] for r in rows_])
    ax.set_ylabel("accuracy (%)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = OUT.parent / "fig_by_dataset.png"; fig.savefig(out, facecolor="white"); print("wrote", out)


if __name__ == "__main__":
    main()


def crossval_figure() -> None:
    """Gain over the fixed-agent mix at the same compute, five-fold cross-validation over all 2,000 questions."""
    r = json.loads((ROOT / "results" / "04_crossval" / "crossval.json").read_text())["policies"]
    items = [("kNN, oracle label", YELLOW), ("kNN, correctness", YELLOW), ("logistic regression, oracle label", RED),
             ("logistic regression, correctness", RED), ("neural router, oracle label", BLUE),
             ("neural router, correctness", BLUE)]
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=200)
    for i, (name, col) in enumerate(items):
        x = r[name]
        g, (lo, hi) = 100 * x["gain_vs_fixed_mix"], (100 * v for v in x["gain_vs_fixed_mix_ci95_seed0"])
        hollow = "oracle label" in name
        ax.errorbar(g, i, xerr=[[g - lo], [hi - g]], fmt="o", ms=7, capsize=3, color=col,
                    mfc="white" if hollow else col, mew=1.4)
        ax.text(hi + 0.15, i, f"{100 * x['accuracy']:.1f}% at {100 * x['cost_vs_strongest']:.0f}% of E's compute",
                va="center", fontsize=7)
    ax.axvline(0, color=GREEN, lw=1.5, ls="--")
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel("accuracy minus fixed-agent mix at the same compute (points, 95% bootstrap CI)")
    ax.set_xlim(-4.5, 4.5); ax.grid(axis="x", alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = OUT.parent / "fig_crossval.png"; fig.savefig(out, facecolor="white"); print("wrote", out)


if __name__ == "__main__":
    crossval_figure()
