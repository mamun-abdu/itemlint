"""Readers that turn eval output into one models x items matrix."""

from __future__ import annotations

import csv
import glob
import json
import math
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".eval"}
MODEL_KEYS = ("model", "model_name", "system", "run")
ITEM_KEYS = ("item", "item_id", "id", "question_id", "qid", "sample_id", "doc_id")
SCORE_KEYS = ("score", "correct", "passed", "pass", "success", "accuracy", "acc", "value")
TEXT_KEYS = ("question", "text", "prompt", "input")
ANSWER_KEYS = ("answer", "response", "prediction", "choice")
KEY_KEYS = ("key", "target", "gold", "expected")
LM_EVAL_NAME = re.compile(r"^samples_(.+)_(\d{4}-\d{2}-\d{2}T[\d.-]+)\.jsonl$")
INSPECT_VALUES = {"C": 1.0, "I": 0.0, "P": 0.5, "N": 0.0}
TRUE = {"true", "yes", "pass", "passed", "correct"}
FALSE = {"false", "no", "fail", "failed", "incorrect"}


class InputError(ValueError):
    pass


@dataclass
class Record:
    model: str
    item: str
    score: float
    text: str | None = None
    answer: str | None = None
    key: str | None = None
    fingerprint: str | None = None
    identity: str | None = None


@dataclass
class Matrix:
    """Scores with one row per model and one column per item."""

    scores: np.ndarray
    models: list[str]
    items: list[str]
    text: dict[str, str] = field(default_factory=dict)
    keys: dict[str, str] = field(default_factory=dict)
    answers: dict[str, dict[str, str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    identity: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_array(cls, scores, models=None, items=None) -> "Matrix":
        x = np.asarray(scores, dtype=float)
        if x.ndim != 2:
            raise InputError("scores must be a 2-D array (models x items)")
        models = [str(m) for m in models] if models is not None else [f"m{i}" for i in range(x.shape[0])]
        items = [str(i) for i in items] if items is not None else [str(j) for j in range(x.shape[1])]
        if len(models) != x.shape[0] or len(items) != x.shape[1]:
            raise InputError("model or item names do not match the shape of scores")
        return _drop_incomplete(cls(x, models, items))


def _drop_incomplete(m: Matrix) -> Matrix:
    keep = np.isfinite(m.scores).all(axis=0)
    dropped = int((~keep).sum())
    if dropped:
        m.notes.append(f"Skipped {dropped} item(s) that not every model has a score for.")
        m.scores = m.scores[:, keep]
        m.items = [it for it, k in zip(m.items, keep) if k]
    return m


def _num(v, where: str) -> float:
    if v is None:
        return math.nan
    if isinstance(v, (bool, int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("", "na", "n/a", "nan", "none", "null"):
            return math.nan
        if s in TRUE:
            return 1.0
        if s in FALSE:
            return 0.0
        try:
            return float(s)
        except ValueError:
            pass
    raise InputError(f"{where}: cannot read {v!r} as a score")


def _str(v) -> str | None:
    if v is None or v == "":
        return None
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def _pick(row: dict, names, override=None):
    if override:
        return override if override in row else None
    return next((n for n in names if n in row), None)


def _choose(available, wanted, what, where):
    available = list(available)
    if wanted is not None:
        if wanted in available:
            return wanted
        raise InputError(f"{where}: no {what} named {wanted!r}. Found: {', '.join(map(str, available)) or 'none'}")
    if not available:
        raise InputError(f"{where}: no {what} found")
    return available[0]


# generic ---------------------------------------------------------------

def _generic(rows, path: Path, opts) -> list[Record]:
    if not rows:
        raise InputError(f"{path}: file is empty")
    if not isinstance(rows[0], dict):
        raise InputError(f"{path}: expected one object per row")
    head = rows[0]
    sk = _pick(head, SCORE_KEYS, opts.get("metric"))
    if sk is None:
        if opts.get("metric"):
            raise InputError(f"{path}: no column named {opts['metric']!r}")
        if path.suffix.lower() in (".csv", ".tsv"):
            return _wide(rows, path)
        raise InputError(f"{path}: no score field. Use one of {', '.join(SCORE_KEYS)} or pass --metric")
    mk, ik = _pick(head, MODEL_KEYS), _pick(head, ITEM_KEYS)
    tk, ak, kk = _pick(head, TEXT_KEYS), _pick(head, ANSWER_KEYS), _pick(head, KEY_KEYS)
    out = []
    for i, r in enumerate(rows):
        out.append(Record(
            model=str(r.get(mk)) if mk else path.stem,
            item=str(r.get(ik)) if ik else str(i),
            score=_num(r.get(sk), f"{path} row {i + 1}"),
            text=_str(r.get(tk)), answer=_str(r.get(ak)), key=_str(r.get(kk)),
        ))
    return out


def _wide(rows, path: Path) -> list[Record]:
    cols = list(rows[0])
    if len(cols) < 3:
        raise InputError(f"{path}: no score column. Use model,item,score or one column per item")
    return [Record(str(r[cols[0]]), c, _num(r[c], f"{path} row {i + 1}")) for i, r in enumerate(rows) for c in cols[1:]]


# lm-evaluation-harness -------------------------------------------------

def _lm_answer(r, metric):
    """Recover the chosen option of a multiple-choice sample when it is unambiguous."""
    resp = r.get("filtered_resps") or []
    if len(resp) == 1 and isinstance(resp[0], str):
        return resp[0], _str(r.get("target"))
    if metric != "acc" or len(resp) < 2 or "acc_mutual_info" in r:
        return None, None
    try:
        lls = [float(x[0]) for x in resp]
        gold = int(str(r.get("target")))
    except (TypeError, ValueError, IndexError):
        return None, None
    pred = int(np.argmax(lls))
    if not 0 <= gold < len(lls) or float(pred == gold) != float(r["acc"]):
        return None, None
    return str(pred), str(gold)


def _lm_eval(rows, path: Path, opts) -> list[Record]:
    head = rows[0]
    metric = _choose(head.get("metrics") or [], opts.get("metric"), "metric", path)
    filters = list(dict.fromkeys(r.get("filter", "none") for r in rows))
    flt = _choose(filters, opts.get("filter"), "filter", path)
    m = LM_EVAL_NAME.match(path.name)
    model = path.resolve().parent.name if m else path.stem
    out = []
    for r in rows:
        if r.get("filter", "none") != flt:
            continue
        score = _num(r.get(metric), f"{path} doc {r['doc_id']}")
        answer, key = _lm_answer(r, metric)
        doc = r.get("doc")
        text = None
        if isinstance(doc, dict):
            tk = _pick(doc, ("question", "question_stem", "query", "goal", "problem", "sentence", "ctx", "text"))
            text = _str(doc.get(tk)) if tk else None
        # The same question can follow different passages, so compare the whole document.
        out.append(Record(model, str(r["doc_id"]), score, text, answer, key, r.get("doc_hash"), _str(doc) or ""))
    return out


# inspect_ai ------------------------------------------------------------

def _inspect_value(v, where):
    if isinstance(v, str) and v in INSPECT_VALUES:
        return INSPECT_VALUES[v]
    return _num(v, where)


def _inspect_text(v):
    if isinstance(v, list):
        parts = []
        for msg in v:
            c = msg.get("content") if isinstance(msg, dict) else msg
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            if c:
                parts.append(str(c))
        return "\n".join(parts) or None
    return _str(v)


def _inspect(log: dict, path: Path, opts) -> list[Record]:
    status = log.get("status", "success")
    if status != "success":
        raise InputError(f"{path}: this Inspect run has status {status!r}, not 'success'")
    samples = list({(str(s["id"]), s.get("epoch", 1)): s for s in log.get("samples") or []}.values())
    if not samples:
        raise InputError(f"{path}: the Inspect log has no samples")
    scorers = list(dict.fromkeys(k for s in samples for k in (s.get("scores") or {})))
    wanted, sub = opts.get("metric"), None
    if wanted and wanted not in scorers and "." in wanted:
        wanted, sub = wanted.split(".", 1)
    scorer = _choose(scorers, wanted, "scorer", path)
    model = (log.get("eval") or {}).get("model") or path.stem

    def value(v):
        if isinstance(v, dict):
            return _inspect_value(v.get(_choose(v, sub, f"key in scorer {scorer!r}", path)), str(path))
        return _inspect_value(v, str(path))

    reduced = {}
    for red in log.get("reductions") or []:
        if red.get("scorer") == scorer:
            reduced = {str(s.get("sample_id")): s.get("value") for s in red.get("samples") or []}
            break
    grouped = defaultdict(list)
    for s in samples:
        grouped[str(s["id"])].append(s)
    out = []
    for sid, group in grouped.items():
        scored = [s["scores"][scorer] for s in group if scorer in (s.get("scores") or {})]
        if not scored:
            continue
        if sid in reduced and len(group) > 1:
            score = value(reduced[sid])
        else:
            vals = [value(s.get("value")) for s in scored]
            vals = [v for v in vals if math.isfinite(v)]
            score = sum(vals) / len(vals) if vals else math.nan
        answer = _str(scored[0].get("answer")) if len(group) == 1 else None
        s0 = group[0]
        target = s0.get("target")
        key = _str(target) if not isinstance(target, list) else (_str(target[0]) if len(target) == 1 else None)
        text = _inspect_text(s0.get("input"))
        ident = json.dumps([text, s0.get("choices")]) if s0.get("choices") else text
        out.append(Record(model, sid, score, text, answer, key, identity=ident))
    return out


def _read_eval_zip(path: Path) -> dict:
    if sys.version_info < (3, 14):
        try:
            import zipfile_zstd  # noqa: F401
        except ImportError:
            pass
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if "header.json" not in names or "summaries.json" not in names:
                raise InputError(f"{path}: not a finished Inspect .eval log")
            log = json.loads(z.read("header.json"))
            log["samples"] = json.loads(z.read("summaries.json"))
            if "reductions.json" in names:
                log["reductions"] = json.loads(z.read("reductions.json"))
            return log
    except NotImplementedError:
        raise InputError(f"{path}: Inspect .eval logs use zstd. Run: pip install zipfile-zstd") from None
    except zipfile.BadZipFile:
        raise InputError(f"{path}: not a valid .eval file") from None


# promptfoo -------------------------------------------------------------

def _promptfoo(summary: dict, path: Path, opts) -> list[Record]:
    rows = summary["results"]

    def provider(r):
        p = r.get("provider") or {}
        return str(p) if isinstance(p, str) else str(p.get("label") or p.get("id") or path.stem)

    prompts = {r.get("promptIdx", 0) for r in rows}
    metric = opts.get("metric")
    out = []
    for r in rows:
        name = provider(r)
        if len(prompts) > 1:
            label = (r.get("prompt") or {}).get("label") or ""
            name += f" [{label if 0 < len(label) <= 30 else 'prompt ' + str(r.get('promptIdx', 0))}]"
        if r.get("failureReason") == 2:
            score = math.nan  # provider error, not a wrong answer
        elif metric in (None, "score"):
            score = _num(r.get("score", r.get("success")), str(path))
        elif metric == "success":
            score = _num(r.get("success"), str(path))
        else:
            named = r.get("namedScores") or {}
            score = _num(named[_choose(named, metric, "named score", path)], str(path))
        case = r.get("testCase") or {}
        vars_ = r.get("vars") or case.get("vars") or {}
        text = case.get("description") or r.get("description")
        if not text and vars_:
            text = " | ".join(str(v) for v in vars_.values())
        item = r.get("repeatGroupId") or str(r.get("testIdx"))
        out.append(Record(name, item, score, _str(text), identity=_str(vars_) if vars_ else ""))
    return out


# loading ---------------------------------------------------------------

def read_file(path, metric=None, filter=None) -> list[Record]:
    path = Path(path)
    opts = {"metric": metric, "filter": filter}
    suffix = path.suffix.lower()
    if suffix == ".eval":
        return _inspect(_read_eval_zip(path), path, opts)
    try:
        if suffix in (".csv", ".tsv"):
            with path.open(newline="", encoding="utf-8-sig") as f:
                return _generic(list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ",")), path, opts)
        if suffix in (".jsonl", ".ndjson"):
            with path.open(encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if isinstance(data.get("eval"), dict) and ("samples" in data or "status" in data):
                    return _inspect(data, path, opts)
                res = data.get("results")
                if isinstance(res, dict) and isinstance(res.get("results"), list):
                    return _promptfoo(res, path, opts)
                if isinstance(res, list) and "version" in data:
                    return _promptfoo(data, path, opts)
                hint = " For lm-eval, pass the samples_*.jsonl files written by --log_samples." if path.name.startswith("results_") else ""
                raise InputError(f"{path}: unrecognised JSON layout.{hint}")
            rows = data
        else:
            raise InputError(f"{path}: unsupported file type {suffix!r}")
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise InputError(f"{path}: {e}") from None
    if rows and isinstance(rows[0], dict):
        if "doc_id" in rows[0] and "metrics" in rows[0]:
            return _lm_eval(rows, path, opts)
    return _generic(rows, path, opts)


def _expand(paths) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for p in map(str, paths):
        path = Path(p)
        if path.is_dir():
            found = sorted(f for f in path.rglob("*") if f.suffix.lower() in SUFFIXES and f.is_file())
            lm = [f for f in found if LM_EVAL_NAME.match(f.name)]
            files += lm or found
        elif path.exists():
            files.append(path)
        else:
            hits = sorted(glob.glob(p))
            if not hits:
                raise InputError(f"{p}: no such file")
            files += map(Path, hits)
    if not files:
        raise InputError("no input files found")
    return files


def load(paths, metric: str | None = None, filter: str | None = None) -> Matrix:
    """Load one or more result files (paths, globs or directories)."""
    files = _expand(paths)
    tasks = {m.group(1) for f in files if (m := LM_EVAL_NAME.match(f.name))}
    if len(tasks) > 1:
        raise InputError(f"files cover several lm-eval tasks ({', '.join(sorted(tasks))}). Check one task at a time")

    per_file = [(f, read_file(f, metric, filter)) for f in files]
    owners = defaultdict(set)
    for f, recs in per_file:
        for name in {r.model for r in recs}:
            owners[name].add(f)

    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    models: dict[str, int] = {}
    items: dict[str, int] = {}
    text, keys, prints, ident = {}, {}, {}, {}
    answers: dict[str, dict[str, str]] = defaultdict(dict)
    for f, recs in per_file:
        for r in recs:
            name = r.model if len(owners[r.model]) == 1 else f"{r.model} ({f.stem})"
            models.setdefault(name, len(models))
            items.setdefault(r.item, len(items))
            cell = cells[(name, r.item)]
            if math.isfinite(r.score):
                cell.append(r.score)
            if r.text:
                text.setdefault(r.item, r.text)
            if r.identity is not None:
                ident.setdefault(r.item, r.identity)
            if r.key:
                keys.setdefault(r.item, r.key)
            if r.answer:
                answers[r.item][name] = r.answer
            if r.fingerprint and prints.setdefault(r.item, r.fingerprint) != r.fingerprint:
                raise InputError(f"{f}: item {r.item} has different content than in another file")

    x = np.full((len(models), len(items)), np.nan)
    repeats = 0
    for (name, item), vals in cells.items():
        if vals:
            x[models[name], items[item]] = sum(vals) / len(vals)
            repeats += len(vals) > 1
    m = Matrix(x, list(models), list(items), text, keys, dict(answers), identity=ident)
    if repeats:
        m.notes.append(f"Averaged repeated scores in {repeats} model/item cell(s).")
    return _drop_incomplete(m)
