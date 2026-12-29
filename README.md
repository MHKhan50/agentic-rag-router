# Agentic RAG Router

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24339546.svg)](https://doi.org/10.5281/zenodo.24339546)
[![tests](https://github.com/MHKhan50/agentic-rag-router/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/agentic-rag-router/actions/workflows/tests.yml)

**Cost-aware neural routing of queries to specialist retrieval-augmented agents.**

A multi-agent RAG system wastes compute when every query goes to its most
expensive pipeline, and loses accuracy when hard queries go to a cheap one.
This project learns a router that reads a query and sends it to the
*cheapest agent that can still answer it correctly*, and measures that
trade-off with real models, real benchmarks and full cost accounting.

Model weights: [MHkhan50/agentic-rag-router](https://huggingface.co/MHkhan50/agentic-rag-router) on Hugging Face (both routers, with config and model card).

> **Status:** the oracle dataset (2,000 questions, five agents), router training and answer-level
> cascades are done. Paper: [`paper/main.pdf`](paper/main.pdf); saved results: [`results/`](results/).

## Main result

On the 300 test questions an oracle that picks the cheapest correct agent reaches 61.0% accuracy at 61% of
the strongest agent's compute (strongest agent alone: 45.7%). A gated neural router, logistic regression and
kNN over question embeddings stay within 1.5 points of a fixed mix of agents at the same compute, and
answer-level cascades do no better: the best matches the strongest agent's accuracy at 110% of its compute.
Even a cascade that knew exactly when the small RAG agent is right would reach only 50.0%; the other 11 points
come from questions that only agents A, B or D answer.

![Routing policies compared](paper/figures/fig_policies.png)

### Use it: will routing pay off for your agents?

```bash
python -m agentic_rag_router.payoff outcomes.csv --cost A=1,B=2.5,C=4,D=6,E=10
```

Before training a router, label a sample of your own questions with which agents answered correctly (one 0/1
column per agent) and give each agent's relative cost. The tool reports the best single agent, the oracle (the
ceiling no router can beat) and the best fixed mix at the oracle's cost, and the gap between them. The paper's
result is that learned routers recovered little of that gap, so a small gap means "use the fixed mix", and a large
one means "test a simple router on held-out questions first". Standard library only.

### Five-fold cross-validation over all 2,000 questions

`notebooks/05_crossval_cpu.ipynb` re-scores every question-only policy so that each question is a test question once
(results in `results/04_crossval/`). Every router lies 0.3 to 1.7 points below the fixed-agent mix at its own
compute, no 95% interval reaches more than 0.6 points above it, and the oracle's lead over the mix is 18.2 points.

![Gain over the fixed-agent mix, five-fold cross-validation](paper/figures/fig_crossval.png)

![Who can answer each test question](paper/figures/fig_oracle_split.png)

*Of the 300 test questions, the strongest agent alone answers 45.7%; another agent is needed for only 15.3%, and no
agent answers 39.0%. That 15.3% is all a router can win.*

![Always the strongest agent against the best cascade, per dataset](paper/figures/fig_by_dataset.png)

*Per dataset, the best answer cascade matches the strongest agent's accuracy only by escalating 80 to 100% of
questions, at 101 to 118% of its compute.*

## Research question

Can a lightweight neural router over sentence embeddings close most of the
accuracy gap between the cheapest and the strongest RAG agent, at a fraction
of the strongest agent's compute, and does it stay reliable on code-mixed
(English / Roman Urdu) queries?

## Agents

| Agent | Generator (Apache-2.0) | Strategy |
|---|---|---|
| `A_direct_small` | Qwen2.5-1.5B-Instruct | answer from parametric knowledge |
| `B_direct_large` | Qwen2.5-7B-Instruct | answer from parametric knowledge |
| `C_rag_small` | Qwen2.5-1.5B-Instruct | dense retrieval once (top-5), answer |
| `D_rag_large` | Qwen2.5-7B-Instruct | dense retrieval once (top-5), answer |
| `E_iterative_large` | Qwen2.5-7B-Instruct | up to 3 interleaved reason / retrieve steps; repeated queries end the search |

Model size × retrieval form a 2 × 2 grid (A–D), with iterative retrieval (E)
on top, so the results separate what a larger model buys from what retrieval
buys.

Retriever and router features: `intfloat/multilingual-e5-base` (768-d,
94 languages). All agents share one prompt format and greedy decoding, so
differences come from the model and the retrieval strategy only.

## Benchmark questions

| Source | Split | Role |
|---|---|---|
| NQ-Open | validation | open-domain, often answerable without retrieval |
| SQuAD v1.1 | validation | single-hop, needs evidence |
| HotpotQA (distractor) | validation | 2-hop |
| MuSiQue-Ans | validation (answerable) | 2–4 hop connected reasoning |

All paragraphs are pooled into **one shared corpus**, so retrieval faces
cross-question and cross-dataset distractors rather than a per-question
oracle context.

## Oracle labels

Each question is answered by every agent. A prediction is correct when it is
an exact match, contains the gold answer, or reaches token F1 ≥ 0.6 (SQuAD
normalisation, with number words mapped to digits). The threshold is above
0.5 because half-overlap answers ("Articles 101(3) and 102" for "Articles 106
and 107") were wrong in every case inspected.
The label is the cheapest correct agent, with agents ranked by **measured**
mean FLOPs (≈ 2 × parameters × tokens processed). Questions no agent answers
are labelled with the strongest agent and flagged. Every per-agent score and
cost is kept, so labels can be rebuilt for other thresholds or cost weights
without re-running any model. Splits are 70/15/15, stratified by source.

## Repository layout

```
src/agentic_rag_router/
  config.py        experiment configuration (single source of truth)
  data.py          dataset loading, sampling, pooled corpus
  embedder.py      multilingual E5 encoder
  retrieval.py     exact dense retrieval
  llm.py           batched generation with token/time accounting
  prompts.py       shared prompt templates and output parsing
  agents.py        the four agent strategies
  pipeline.py      resumable run of all agents
  metrics.py       EM / F1 / containment
  oracle.py        oracle labels, splits, summary tables
  router.py        gated MLP router
  train.py         router training (oracle and correctness objectives)
  baselines.py     fixed, random, kNN and logistic-regression routers
  evaluation.py    accuracy/cost, Pareto AUC, bootstrap CI, McNemar, ECE
  orchestrator.py  inference-time routing with confidence escalation
  cascade.py       answer-level cascades: cheap agents first, escalate on weak signals
notebooks/
  01_build_oracle_dataset.ipynb
  02_train_router.ipynb
scripts/make_notebook.py
tests/test_core.py
tests/test_cascade.py
```

## Reproduce

**Kaggle (recommended).** Import `notebooks/01_build_oracle_dataset.ipynb`
from this repository, set *Accelerator: GPU T4 x2* and *Internet: On*, run
with `RUN_MODE = "smoke"`, check the tables, then set `RUN_MODE = "full"`.
The full run (2,000 questions) needs about 13–18 GPU hours on T4 x2, so it spans two Kaggle sessions. Start it with *Save Version → Save & Run All (Commit)*. After 11 hours the pipeline saves its work and stops with a `TimeBudgetReached` message; attach that version's output as an input (*Add Input → Your Work*) and run it again, and it continues where it stopped. The 7B model is spread over both GPUs with at most 60% of each GPU's memory used for weights, and a batch that still runs out of memory is retried as two half batches. Then run
`notebooks/02_train_router.ipynb` in the same session (or attach notebook 01's
output as an input) to train the router and all baselines.

`notebooks/03_answer_cascades.ipynb` needs no GPU: attach notebook 01's output as an input and run it. It
keeps the small RAG agent's answer when cheap signals look reliable (agreement between the two small
agents, refusals, retrieval similarity) and escalates otherwise, and compares this with the
question-only routers at the same compute.

**Tests (CPU, no downloads).**

```bash
pip install numpy pandas pytest
pytest -q
```

## Roadmap

1. Oracle dataset (English) — implemented
2. Router training with fixed, random, kNN and logistic-regression baselines,
   Pareto AUC, 5 seeds, bootstrap CIs, McNemar, ECE, gate ablation — implemented
3. Answer-level cascades (agreement, refusal and retrieval signals) — implemented, notebook 03
4. Code-mixed English / Roman Urdu query set with human-checked sample
5. Further baselines: zero-shot LLM router, complexity classifier
6. Public release of dataset and leaderboard (router weights: released on Hugging Face)

## How to cite

```bibtex
@misc{hussain2026router,
  author    = {Hussain, Muzammal},
  title     = {{Routers and Cascades Miss a 15-Point Oracle Gap in Multi-Agent RAG}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24464707},
  url       = {https://doi.org/10.5281/zenodo.24464707}
}
```

Software (code, notebooks, results): [doi:10.5281/zenodo.24339546](https://doi.org/10.5281/zenodo.24339546).

## Licence

Code and router weights: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).
Derived datasets: CC BY-SA 4.0, inherited from the sources — NQ-Open
(CC BY-SA 3.0), SQuAD v1.1 (CC BY-SA 4.0), HotpotQA (CC BY-SA 4.0),
MuSiQue (CC BY 4.0).

## Limits

- The payoff check measures the best a router could gain on your questions (the oracle); a trained router gets less.
- Results come from public QA benchmarks; enterprise documents may behave differently.
- Answers are scored automatically, which can miss answers that are right but worded differently.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
