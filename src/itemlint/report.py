"""Text, Markdown, HTML and CSV output."""

from __future__ import annotations

import csv
import html
import math
from pathlib import Path

from .core import FLAGS, Report, Trim


def num(v: float, d: int = 2) -> str:
    return "-" if v is None or not math.isfinite(v) else f"{v:.{d}f}"


def pval(v: float) -> str:
    if not math.isfinite(v):
        return "-"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _score(v: float, rep: Report) -> str:
    return f"{v * 100:.0f}%" if rep.binary else num(v)


def _short(s: str | None, n: int) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def table(head, rows, right=()) -> str:
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]

    def line(r):
        return "  ".join(c.rjust(w[i]) if i in right else c.ljust(w[i]) for i, c in enumerate(r)).rstrip()

    return "\n".join([line(head), "  ".join("-" * n for n in w), *map(line, rows)])


def _summary(rep: Report):
    name = "Reliability (KR-20)" if rep.binary else "Reliability (Cronbach alpha)"
    lo, hi = rep.alpha_ci
    ci = f"  (95% CI {num(lo, 3)} to {num(hi, 3)})" if math.isfinite(lo) else ""
    out = [("Models", str(rep.n_models)), ("Items", str(rep.n_items)), (name, num(rep.alpha, 3) + ci)]
    if rep.queue and math.isfinite(rep.alpha_clean):
        out.append(("Without flagged items", num(rep.alpha_clean, 3)))
    return out


def _counts(rep: Report):
    return [(f, rep.count(f), why) for f, why in FLAGS.items() if rep.count(f)]


def _head(rep: Report):
    return ["item", "flag", "mean", "top 1/3", "low 1/3", "r", "p", "note"]


def _row(it, rep: Report, width: int | None = None):
    note = it.detail or (it.text or "")
    return [it.id, ",".join(it.flags), _score(it.mean, rep), _score(it.top, rep), _score(it.bottom, rep),
            num(it.r), pval(it.p), _short(note, width) if width else note]


def to_text(rep: Report, limit: int = 10) -> str:
    s = _summary(rep)
    w = max(len(k) for k, _ in s)
    out = [f"{k:<{w}}  {v}" for k, v in s]
    counts = _counts(rep)
    if counts:
        out += ["", table(["flag", "items", "meaning"], counts, right={1})]
    q = rep.queue
    if q and limit:
        out += ["", "Review these first:", table(_head(rep), [_row(it, rep, 48) for it in q[:limit]], right={2, 3, 4, 5, 6})]
        if len(q) > limit:
            out.append(f"... and {len(q) - limit} more. Use --limit {len(q)} or --csv to see all.")
    if rep.notes:
        out += [""] + [f"Note: {n}" for n in rep.notes]
    out += ["", rep.verdict]
    return "\n".join(out)


def trim_text(t: Trim) -> str:
    rows = [("Items kept", f"{len(t.items)} of {t.n_full}"),
            ("Reliability, full set", num(t.alpha_full, 3)),
            ("Reliability, subset", num(t.alpha_subset, 3)),
            ("Held-out rank agreement", num(t.heldout_rho, 3)),
            ("Same-size random subset", num(t.random_rho, 3)),
            ("Held-out score shift", f"{t.heldout_bias:+.3f}" if math.isfinite(t.heldout_bias) else "-")]
    w = max(len(k) for k, _ in rows)
    return "\n".join(f"{k:<{w}}  {v}" for k, v in rows)


def _md(c) -> str:
    return " ".join(str(c).split()).replace("|", "\\|")


def _md_table(head, rows) -> str:
    lines = ["| " + " | ".join(map(_md, head)) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(map(_md, r)) + " |" for r in rows]
    return "\n".join(lines)


def _model_rows(rep: Report):
    return [[m.name, _score(m.mean, rep), num(m.fit), "odd" if m.odd else ""] for m in sorted(rep.models, key=lambda m: -m.mean)]


def to_markdown(rep: Report) -> str:
    out = ["# itemlint report", rep.verdict, _md_table(["", "value"], _summary(rep))]
    out += [f"> {n}" for n in rep.notes]
    if _counts(rep):
        out += ["## Flags", _md_table(["flag", "items", "meaning"], _counts(rep))]
    if rep.queue:
        out += ["## Review queue", f"r is the item-rest correlation. Items are flagged inverted at {rep.rule}.",
                _md_table(_head(rep) + ["question"], [_row(it, rep) + [it.text or ""] for it in rep.queue])]
    out += ["## Models", _md_table(["model", "mean", "fit", ""], _model_rows(rep))]
    return "\n\n".join(out) + "\n"


CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2328}
h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:2rem}.v{font-size:1.1rem;border-left:4px solid #b45309;padding:.4rem .8rem;background:#fffbeb}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:.35rem .6rem;border-bottom:1px solid #e5e7eb;vertical-align:top}
th{background:#f6f8fa}td{font-variant-numeric:tabular-nums}.n{color:#6b7280}"""


def _html_table(head, rows) -> str:
    def e(c):
        return html.escape(str(c))
    th = "".join(f"<th>{e(c)}</th>" for c in head)
    body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def to_html(rep: Report) -> str:
    e = html.escape
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
           f"<title>itemlint report</title><style>{CSS}</style></head><body>",
           f"<h1>itemlint report</h1><p class='v'>{e(rep.verdict)}</p>", _html_table(["", "value"], _summary(rep))]
    out += [f"<p class='n'>{e(n)}</p>" for n in rep.notes]
    if _counts(rep):
        out.append("<h2>Flags</h2>" + _html_table(["flag", "items", "meaning"], _counts(rep)))
    if rep.queue:
        out.append(f"<h2>Review queue</h2><p class='n'>r is the item-rest correlation. Items are flagged inverted at {e(rep.rule)}.</p>")
        out.append(_html_table(_head(rep) + ["question"], [_row(it, rep) + [it.text or ""] for it in rep.queue]))
    out.append("<h2>Models</h2>" + _html_table(["model", "mean", "fit", ""], _model_rows(rep)))
    return "\n".join(out) + "</body></html>\n"


def write_report(rep: Report, path) -> None:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".md", ".markdown"):
        path.write_text(to_markdown(rep), encoding="utf-8")
    elif ext in (".html", ".htm"):
        path.write_text(to_html(rep), encoding="utf-8")
    else:
        raise ValueError("report file must end in .md or .html")


def write_items_csv(rep: Report, path) -> None:
    cols = ["id", "mean", "r", "p", "q", "top", "bottom", "flags", "detail", "key", "text"]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for it in rep.items:
            row = []
            for c in cols:
                v = getattr(it, c)
                if c == "flags":
                    v = ";".join(v)
                elif isinstance(v, float):
                    v = f"{v:.6g}" if math.isfinite(v) else ""
                row.append("" if v is None else v)
            w.writerow(row)
