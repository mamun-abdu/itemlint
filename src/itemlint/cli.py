"""Command line interface."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from . import __version__, report, stats, synth
from .core import check, trim
from .io import InputError, load


def _inputs(p):
    p.add_argument("paths", nargs="+", help="result files, globs or directories")
    p.add_argument("--metric", help="score column, lm-eval metric, Inspect scorer or promptfoo named score")
    p.add_argument("--filter", help="lm-eval filter name, e.g. flexible-extract")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="itemlint", description="Find broken, dead and redundant questions in an eval set.")
    ap.add_argument("--version", action="version", version=f"itemlint {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="flag suspicious items")
    _inputs(c)
    c.add_argument("--alpha", type=float, default=0.05, help="cutoff for the inverted-item test (default 0.05)")
    c.add_argument("--fdr", action="store_true", help="apply the cutoff to Benjamini-Hochberg adjusted p-values")
    c.add_argument("--consensus", type=float, default=0.6, help="share of models that must share a wrong answer (default 0.6)")
    c.add_argument("--limit", type=int, default=10, help="rows to print (default 10)")
    c.add_argument("--report", metavar="FILE", help="write a .md or .html report")
    c.add_argument("--csv", metavar="FILE", help="write per-item statistics")
    c.add_argument("--json", action="store_true", help="print JSON")
    c.add_argument("--strict", action="store_true", help="exit with status 1 if any item needs review")

    t = sub.add_parser("trim", help="pick a smaller subset of items")
    _inputs(t)
    t.add_argument("-n", "--size", type=int, required=True, help="number of items to keep")
    t.add_argument("-o", "--out", metavar="FILE", help="write the kept item IDs, one per line")
    t.add_argument("--json", action="store_true", help="print JSON")

    pl = sub.add_parser("plan", help="estimate how many items a target reliability needs")
    pl.add_argument("paths", nargs="*", help="result files to measure reliability from")
    pl.add_argument("--metric")
    pl.add_argument("--filter")
    pl.add_argument("--reliability", type=float, help="current reliability, instead of files")
    pl.add_argument("--items", type=int, help="current number of items, instead of files")
    pl.add_argument("--target", type=float, default=0.9, help="target reliability (default 0.9)")

    d = sub.add_parser("demo", help="write a synthetic example file")
    d.add_argument("-o", "--out", default="synthetic.csv")
    d.add_argument("--seed", type=int, default=7)
    return ap


def _run(a) -> int:
    if a.cmd == "check":
        rep = check(load(a.paths, a.metric, a.filter), alpha=a.alpha, fdr=a.fdr, consensus=a.consensus)
        if a.report:
            report.write_report(rep, a.report)
        if a.csv:
            report.write_items_csv(rep, a.csv)
        print(json.dumps(rep.to_dict(), indent=2) if a.json else report.to_text(rep, a.limit))
        return 1 if a.strict and rep.queue else 0
    if a.cmd == "trim":
        t = trim(load(a.paths, a.metric, a.filter), a.size)
        if a.out:
            Path(a.out).write_text("\n".join(t.items) + "\n", encoding="utf-8")
        print(json.dumps(t.to_dict(), indent=2) if a.json else report.trim_text(t))
        return 0
    if a.cmd == "plan":
        if a.paths:
            if a.reliability is not None or a.items is not None:
                raise InputError("give files or --reliability and --items, not both")
            m = load(a.paths, a.metric, a.filter)
            rel, k = stats.cronbach_alpha(m.scores), m.scores.shape[1]
            if not (math.isfinite(rel) and 0 < rel < 1):
                raise InputError(f"measured reliability is {report.num(rel)}; planning needs a value between 0 and 1")
        elif a.reliability is not None and a.items is not None:
            rel, k = a.reliability, a.items
        else:
            raise InputError("give result files, or both --reliability and --items")
        need = stats.items_needed(rel, k, a.target)
        print(f"Now:     {k} items, reliability {rel:.3f}")
        print(f"Target:  {need} items for reliability {a.target:g}")
        print("This assumes new items behave like the current ones (Spearman-Brown).")
        return 0
    rows, truth = synth.simulate(seed=a.seed)
    synth.write_csv(rows, a.out)
    print(f"Wrote synthetic results to {a.out} with {len(truth)} planted faults. Run: itemlint check {a.out}")
    return 0


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return _run(a)
    except (ValueError, OSError) as e:
        print(f"itemlint: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
