"""Five-fold cross-validation over all questions, from the saved answers (no agent is re-run).

The fixed train/val/test split scores policies on 300 test questions, where a paired difference of one or two points
cannot be detected. Here every question is a test question exactly once: the questions are split into five folds,
stratified by source dataset; for each fold the other four are split again into training and validation (85/15,
stratified), routers and baselines are trained and their threshold tau* is chosen on validation exactly as in
notebook 02, and the test fold is scored. Results are pooled over the 2,000 test predictions.

  python -m agentic_rag_router.crossval --data-dir <folder with oracle_labels.csv> --out results/04_crossval
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines as bl
from . import evaluation as ev

TAUS = np.linspace(0, 1, 41)


def load(data_dir: Path):
    oracle = pd.read_csv(data_dir / "oracle_labels.csv")
    order = json.loads((data_dir / "manifest.json").read_text())["agent_cost_order"]
    qids = json.loads((data_dir / "query_emb_qids.json").read_text())
    emb = np.load(data_dir / "query_emb.npy")
    pos = {q: i for i, q in enumerate(qids)}
    X = emb[[pos[q] for q in oracle["qid"]]].astype(np.float32)
    C = oracle[[f"correct__{a}" for a in order]].to_numpy(dtype=int)
    FL = oracle[[f"flops__{a}" for a in order]].to_numpy(dtype=float)
    y = oracle["oracle_label"].to_numpy(dtype=int)
    return oracle, order, X, C, FL, y


def stratified_folds(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(len(groups), dtype=int)
    for g in np.unique(groups):
        idx = rng.permutation(np.flatnonzero(groups == g))
        fold[idx] = np.arange(len(idx)) % k
    return fold


def pick_tau(fn, val_scores, C_va, FL_va) -> float:
    """Cheapest tau (on validation) within 1 point of the strongest agent's validation accuracy (as notebook 02)."""
    target = C_va[:, -1].mean() - 0.01
    stats = [(float(t), ev.policy_metrics(fn(val_scores, float(t)), C_va, FL_va)) for t in TAUS]
    ok = [(t, m["gflops"]) for t, m in stats if m["accuracy"] >= target]
    return min(ok, key=lambda x: x[1])[0] if ok else max(stats, key=lambda x: x[1]["accuracy"])[0]


def learned_scores(X, C, y, tr, va, te, K, neural_seeds, with_neural=True):
    """name -> list over seeds of (policy function, val scores, test scores)."""
    out = {
        "kNN, oracle label": [(ev.confidence_escalation, bl.knn_proba(X[tr], y[tr], X[va], K),
                               bl.knn_proba(X[tr], y[tr], X[te], K))],
        "kNN, correctness": [(ev.cheapest_confident, bl.knn_correctness(X[tr], C[tr], X[va]),
                              bl.knn_correctness(X[tr], C[tr], X[te]))],
    }
    lr = bl.fit_logistic_regression(X[tr], y[tr], K)
    out["logistic regression, oracle label"] = [(ev.confidence_escalation, lr(X[va]), lr(X[te]))]
    lrc = bl.fit_logistic_correctness(X[tr], C[tr])
    out["logistic regression, correctness"] = [(ev.cheapest_confident, lrc(X[va]), lrc(X[te]))]
    if with_neural:
        from .train import TrainConfig, predict, train_router
        for name, cfg, T, fn in (("neural router, correctness", TrainConfig(objective="correctness"), C,
                                  ev.cheapest_confident),
                                 ("neural router, oracle label", TrainConfig(objective="oracle"), y,
                                  ev.confidence_escalation)):
            runs = []
            for s in neural_seeds:
                m, _ = train_router(X[tr], T[tr], X[va], T[va], K, cfg, seed=s, device="cpu")
                runs.append((fn, predict(m, X[va], cfg.objective), predict(m, X[te], cfg.objective)))
            out[name] = runs
    return out


def run(data_dir: Path, folds: int = 5, seed: int = 0, neural_seeds=(0, 1, 2), with_neural=True,
        n_boot: int = 2000) -> dict:
    oracle, order, X, C, FL, y = load(data_dir)
    n, K = C.shape
    fold = stratified_folds(oracle["dataset"].to_numpy(), folds, seed)
    choices: dict = {}          # name -> array (n_seeds, n) of chosen agents
    taus: dict = {}
    for f in range(folds):
        te = np.flatnonzero(fold == f)
        rest = np.flatnonzero(fold != f)
        inner = stratified_folds(oracle["dataset"].to_numpy()[rest], 100, seed + 1 + f)
        va, tr = rest[inner < 15], rest[inner >= 15]
        for name, runs in learned_scores(X, C, y, tr, va, te, K, neural_seeds, with_neural).items():
            arr = choices.setdefault(name, np.full((len(runs), n), -1))
            for r, (fn, sv, st) in enumerate(runs):
                t = pick_tau(fn, sv, C[va], FL[va])
                taus.setdefault(name, []).append(t)
                arr[r, te] = fn(st, t)
        print(f"fold {f + 1}/{folds} done", flush=True)
    for k, a in enumerate(order):
        choices[f"always {a}"] = np.full((1, n), k)
    choices["oracle (upper bound)"] = y[None, :]

    hull = ev.fixed_mix_frontier(C, FL)
    rows = np.arange(n)
    strongest = C[:, -1].astype(bool)
    reference = choices["logistic regression, correctness"][0]
    rng = np.random.default_rng(seed)
    boot = [rng.integers(0, n, n) for _ in range(n_boot)]

    def gain(ch, idx):
        acc = C[idx, ch[idx]].mean()
        cost = FL[idx, ch[idx]].mean() / 1e9
        return acc - ev.frontier_accuracy(ev.fixed_mix_frontier(C[idx], FL[idx]), cost)

    results = {}
    for name, arr in choices.items():
        per_seed = []
        for ch in arr:
            m = ev.policy_metrics(ch, C, FL, y)
            m["fixed_mix_accuracy_same_compute"] = ev.frontier_accuracy(hull, m["gflops"])
            m["gain_vs_fixed_mix"] = m["accuracy"] - m["fixed_mix_accuracy_same_compute"]
            per_seed.append(m)
        ch0 = arr[0]
        g_boot = [gain(ch0, b) for b in boot]
        res = {k: float(np.mean([m[k] for m in per_seed])) for k in
               ("accuracy", "gflops", "cost_vs_strongest", "routing_accuracy", "fixed_mix_accuracy_same_compute",
                "gain_vs_fixed_mix")}
        res["accuracy_sd_over_seeds"] = float(np.std([m["accuracy"] for m in per_seed]))
        res["gain_vs_fixed_mix_ci95_seed0"] = [float(np.percentile(g_boot, 2.5)), float(np.percentile(g_boot, 97.5))]
        hit0 = C[rows, ch0].astype(bool)
        res["mcnemar_vs_always_strongest_seed0"] = ev.mcnemar_exact(hit0, strongest)
        res["mcnemar_vs_logreg_correctness_seed0"] = ev.mcnemar_exact(hit0, C[rows, reference].astype(bool))
        res["seeds"] = len(per_seed)
        if name in taus:
            res["tau_star_per_fold_and_seed"] = taus[name]
        results[name] = res
    return {"questions": int(n), "folds": folds, "agents": order, "fixed_mix_frontier": hull,
            "policies": results}


def table(r: dict) -> str:
    lines = ["| Policy | Accuracy (%) | Share of strongest's compute | Gain vs fixed mix (points) [95% CI] | "
             "McNemar p vs strongest |", "|---|---|---|---|---|"]
    for name, x in r["policies"].items():
        lo, hi = x["gain_vs_fixed_mix_ci95_seed0"]
        lines.append("| {} | {:.1f}{} | {:.0f}% | {:+.1f} [{:+.1f}, {:+.1f}] | {:.3g} |".format(
            name, 100 * x["accuracy"], " ± {:.1f}".format(100 * x["accuracy_sd_over_seeds"]) if x["seeds"] > 1 else "",
            100 * x["cost_vs_strongest"], 100 * x["gain_vs_fixed_mix"], 100 * lo, 100 * hi,
            x["mcnemar_vs_always_strongest_seed0"]["p_value"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="results/04_crossval")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--neural-seeds", default="0,1,2")
    ap.add_argument("--no-neural", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    t0 = time.time()
    r = run(Path(a.data_dir), a.folds, neural_seeds=[int(s) for s in a.neural_seeds.split(",")],
            with_neural=not a.no_neural, n_boot=a.n_boot)
    r["minutes"] = round((time.time() - t0) / 60, 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crossval.json").write_text(json.dumps(r, indent=1))
    (out / "crossval.md").write_text("# Five-fold cross-validation, all {} questions\n\n".format(r["questions"])
                                     + table(r) + "\n")
    print(table(r))


if __name__ == "__main__":
    main()
