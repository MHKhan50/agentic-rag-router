# Released router weights

Same files as the Hugging Face model [MHkhan50/agentic-rag-router](https://huggingface.co/MHkhan50/agentic-rag-router), kept here so the paper's routers can be fetched straight from this repository. Saved by `notebooks/02_train_router.ipynb` (last cell) from the run that reproduced the paper's numbers.

- `router_correctness.pt`: P(correct) for each of the five agents (seed 4, lowest validation loss).
- `router_oracle.pt`: which agent is the cheapest correct one (seed 0, lowest validation loss).
- `router.py`: the network. `config.json`: agent order, embedding model, τ*, test metrics, oracle-dataset manifest.

Usage and the full model card: see the Hugging Face page. Licence: Apache-2.0 (as the rest of the code).
