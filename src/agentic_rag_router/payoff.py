"""Will routing pay off for *your* agents? Check before building a router.

    python -m agentic_rag_router.payoff outcomes.csv --cost A=1,B=2.5,C=4,D=6,E=10

outcomes.csv: one row per question, one 0/1 column per agent (1 = that agent answered correctly), e.g. from a
small labelled sample of your own traffic. Costs are each agent's relative compute.

The paper's main finding is that a learned router stayed within 1.5 points of a fixed mix of agents at the same
compute, even though a perfect oracle was far ahead. So before training a router, compare three numbers on your own
data: the best single agent, the best fixed mix at each budget, and the oracle (cheapest correct agent per
question, the ceiling no router can beat). If the oracle is barely above the fixed mix, a router cannot pay off;
if the gap is wide, it may, but the paper shows that closing it from the question text alone is hard.
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
from typing import Dict, List


def load(path: str) -> List[Dict[str, int]]:
    with open(path, newline="") as fh:
        return [{k: int(float(v)) for k, v in r.items() if k not in ("id", "question")} for r in csv.DictReader(fh)]


def oracle(rows, cost: Dict[str, float]):
    acc = cst = 0.0
    cheapest = min(cost, key=cost.get)
    for r in rows:
        ok = [a for a in cost if r.get(a)]
        if ok:
            a = min(ok, key=cost.get)
            acc += 1
        else:
            a = cheapest
        cst += cost[a]
    return acc / len(rows), cst / len(rows)


def single(rows, cost):
    return {a: (sum(r.get(a, 0) for r in rows) / len(rows), cost[a]) for a in cost}


def fixed_mix(rows, cost, steps: int = 20):
    """Best accuracy reachable by sending a fixed share of questions to each of two agents (no routing)."""
    s = single(rows, cost)
    pts = list(s.values())
    for a, b in combinations(cost, 2):
        for i in range(1, steps):
            w = i / steps
            pts.append((w * s[a][0] + (1 - w) * s[b][0], w * s[a][1] + (1 - w) * s[b][1]))
    return pts


def best_at(points, budget):
    ok = [acc for acc, c in points if c <= budget + 1e-9]
    return max(ok) if ok else 0.0


def report(rows, cost) -> str:
    oa, oc = oracle(rows, cost)
    s = single(rows, cost)
    best_agent = max(s, key=lambda a: (s[a][0], -s[a][1]))
    mix = best_at(fixed_mix(rows, cost), oc)
    gap = oa - mix
    lines = [f"{len(rows)} questions, {len(cost)} agents.",
             f"Best single agent: {best_agent}, accuracy {s[best_agent][0]:.1%} at cost {s[best_agent][1]:g}.",
             f"Oracle (cheapest correct agent): {oa:.1%} at average cost {oc:.2f}.",
             f"Best fixed mix at that cost: {mix:.1%}.",
             f"Headroom for a router: {gap:+.1%} points."]
    if gap < 0.03:
        lines.append("Verdict: a router cannot pay off here; use the best fixed mix.")
    else:
        lines.append("Verdict: there is room, but the paper found learned routers recover little of it; test a "
                     "simple router on held-out questions before building more.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agentic_rag_router.payoff")
    ap.add_argument("outcomes")
    ap.add_argument("--cost", required=True, help="e.g. A=1,B=2.5,C=4")
    a = ap.parse_args(argv)
    cost = {k: float(v) for k, v in (x.split("=") for x in a.cost.split(","))}
    text = report(load(a.outcomes), cost)
    print(text)
    return text


if __name__ == "__main__":
    main()
