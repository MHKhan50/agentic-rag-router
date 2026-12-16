import json

import numpy as np
import pandas as pd

from agentic_rag_router import crossval


def make_data(tmp_path, n=200, k=3, d=16, seed=0):
    rng = np.random.default_rng(seed)
    order = [f"A{i}" for i in range(k)]
    X = rng.normal(size=(n, d)).astype(np.float32)
    C = (rng.random((n, k)) < np.linspace(0.3, 0.6, k)).astype(int)
    y = np.where(C.any(1), C.argmax(1), k - 1)
    df = pd.DataFrame({"qid": [f"q{i}" for i in range(n)], "dataset": rng.choice(["a", "b"], n), "oracle_label": y})
    for j, a in enumerate(order):
        df[f"correct__{a}"] = C[:, j]
        df[f"flops__{a}"] = (j + 1) * 1e11
    df.to_csv(tmp_path / "oracle_labels.csv", index=False)
    (tmp_path / "manifest.json").write_text(json.dumps({"agent_cost_order": order}))
    (tmp_path / "query_emb_qids.json").write_text(json.dumps(list(df.qid)))
    np.save(tmp_path / "query_emb.npy", X)
    return tmp_path


def test_every_question_is_scored_once(tmp_path):
    r = crossval.run(make_data(tmp_path), folds=5, with_neural=False, n_boot=50)
    assert r["questions"] == 200
    p = r["policies"]["logistic regression, correctness"]
    assert 0 <= p["accuracy"] <= 1 and p["seeds"] == 1
    assert abs(r["policies"]["always A2"]["gain_vs_fixed_mix"]) < 1e-9  # a single agent lies on the frontier


def test_folds_are_stratified():
    groups = np.array(["a"] * 50 + ["b"] * 50)
    f = crossval.stratified_folds(groups, 5, 0)
    assert all(np.sum((f == k) & (groups == "a")) == 10 for k in range(5))
