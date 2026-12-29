"""Synthetic eval results with known planted faults."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

LETTERS = "ABCD"


def simulate(n_models: int = 24, n_items: int = 120, wrong_keys: int = 6, dead: int = 24,
             broken: int = 3, duplicates: int = 2, seed: int = 7):
    """Return (rows, truth). truth maps item id -> planted fault."""
    rng = np.random.default_rng(seed)
    ability = np.linspace(-1.5, 1.5, n_models) + rng.normal(0, 0.1, n_models)
    kinds = (["wrong-key"] * wrong_keys + ["too-easy"] * dead + ["broken"] * broken
             + ["ok"] * (n_items - wrong_keys - dead - broken - duplicates))
    if len(kinds) + duplicates != n_items:
        raise ValueError("more faults than items")
    kinds = [str(k) for k in rng.permutation(kinds)] + ["duplicate"] * duplicates

    rows, truth, made, used = [], {}, [], set()
    for j, kind in enumerate(kinds):
        iid = f"q{j + 1:03d}"
        if kind != "ok":
            truth[iid] = kind
        if kind == "duplicate":
            src = made[int(rng.integers(len(made)))]
            rows += [dict(r, item=iid) for r in src]
            continue
        while True:
            a, b = int(rng.integers(12, 99)), int(rng.integers(3, 49))
            if (a, b) not in used:
                used.add((a, b))
                break
        true = int(rng.integers(4))
        others = [c for c in range(4) if c != true]
        key = int(rng.choice(others)) if kind == "wrong-key" else true
        diff = rng.normal(-0.4, 1.0) if kind == "ok" else rng.normal(-1.2, 0.5)
        disc = rng.uniform(1.0, 2.2)
        knows = rng.random(n_models) < 1 / (1 + np.exp(-disc * (ability - diff)))
        if kind == "too-easy":
            knows[:] = True
        block = []
        for i in range(n_models):
            pick = true if knows[i] else int(rng.choice(others))
            if kind == "broken":
                pick = int(rng.choice(others))
            block.append({"model": f"model-{i + 1:02d}", "item": iid, "score": int(pick == key),
                          "answer": LETTERS[pick], "key": LETTERS[key], "question": f"What is {a} * {b}?"})
        if kind == "ok":
            made.append(block)
        rows += block
    return rows, truth


def write_csv(rows, path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
