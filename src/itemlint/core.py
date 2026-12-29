"""Find suspicious items in an eval set."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from . import stats
from .io import InputError, Matrix

MIN_MODELS = 5
FLAGS = {
    "inverted": "Stronger models fail more than weaker ones. Check the key.",
    "consensus": "Most models agree on one answer that is not the key.",
    "all-fail": "No model passes. Broken key, broken grader, or very hard.",
    "duplicate": "Same question text as an earlier item.",
    "all-pass": "Every model passes, so it separates nobody.",
    "constant": "Every model gets the same score.",
}
REVIEW = ("inverted", "consensus", "all-fail", "duplicate")


@dataclass
class Item:
    id: str
    mean: float
    r: float
    p: float
    q: float
    top: float
    bottom: float
    flags: list[str] = field(default_factory=list)
    detail: str = ""
    text: str | None = None
    key: str | None = None

    @property
    def needs_review(self) -> bool:
        return any(f in REVIEW for f in self.flags)


@dataclass
class ModelCheck:
    name: str
    mean: float
    fit: float
    odd: bool


@dataclass
class Report:
    n_models: int
    n_items: int
    binary: bool
    alpha: float
    alpha_ci: tuple[float, float]
    alpha_clean: float
    items: list[Item]
    models: list[ModelCheck]
    notes: list[str]
    rule: str

    def count(self, flag: str) -> int:
        return sum(flag in it.flags for it in self.items)

    @property
    def queue(self) -> list[Item]:
        """Items worth a human look, most suspicious first."""
        def order(it: Item):
            both = "inverted" in it.flags and "consensus" in it.flags
            rank = -1 if both else min(REVIEW.index(f) for f in it.flags if f in REVIEW)
            return rank, it.r if math.isfinite(it.r) else 0.0
        return sorted((it for it in self.items if it.needs_review), key=order)

    @property
    def verdict(self) -> str:
        n = len(self.queue)
        dead = self.count("all-pass") + self.count("constant")
        parts = []
        if math.isfinite(self.alpha) and self.alpha < 0.7:
            parts.append(f"Reliability is low ({self.alpha:.2f}), so rankings from this set are shaky.")
        if n:
            parts.append(f"{n} of {self.n_items} items need a look before you trust this eval.")
        else:
            parts.append("No suspicious items found.")
        if dead:
            parts.append(f"{dead} more give every model the same score." if n else f"{dead} give every model the same score.")
        return " ".join(parts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["verdict"] = self.verdict
        d["counts"] = {f: self.count(f) for f in FLAGS}
        return _clean(d)


def _clean(v):
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def _validate(m: Matrix, min_models: int = MIN_MODELS):
    n, k = m.scores.shape
    if n < min_models:
        raise InputError(f"need at least {min_models} models or runs, got {n}. Item checks compare models against each other")
    if k < 3:
        raise InputError(f"need at least 3 items shared by every model, got {k}")


def _consensus(m: Matrix, j: int, share: float, totals: np.ndarray):
    item = m.items[j]
    given = m.answers.get(item)
    if not given:
        return None
    wrong, right, total = Counter(), 0, 0
    shown, picked = {}, {}
    for i, name in enumerate(m.models):
        a = given.get(name)
        if a is None:
            continue
        total += 1
        if m.scores[i, j] >= 1:
            right += 1
        elif m.scores[i, j] <= 0:
            a_n = _norm(a)
            wrong[a_n] += 1
            picked[i] = a_n
            shown.setdefault(a_n, a)
    if not wrong or total < MIN_MODELS:
        return None
    a_n, c = wrong.most_common(1)[0]
    g = max(2, round(len(totals) / 3))
    strongest = np.argsort(-(totals - m.scores[:, j]), kind="stable")[:g]
    backed = sum(picked.get(int(i)) == a_n for i in strongest) > g / 2
    if c / total >= share and c > right and backed:
        key = m.keys.get(item)
        msg = f"{c} of {total} models answered {shown[a_n][:40]!r}"
        return msg + (f"; key is {key[:40]!r}" if key else "")
    return None


def _model_checks(m: Matrix) -> list[ModelCheck]:
    x = m.scores
    n, k = x.shape
    total = x.sum(axis=0)
    fits = []
    for i in range(n):
        others = (total - x[i]) / (n - 1)
        if x[i].std() < 1e-12 or others.std() < 1e-12:
            fits.append(math.nan)
        else:
            fits.append(float(np.corrcoef(x[i], others)[0, 1]))
    finite = [f for f in fits if math.isfinite(f)]
    typical = float(np.median(finite)) if finite else math.nan
    out = []
    for i, name in enumerate(m.models):
        f = fits[i]
        # Only call a run odd when the rest of the panel clearly agrees on difficulty.
        odd = bool(k >= 30 and typical >= 0.2 and math.isfinite(f) and f < 0.05 and typical - f > 0.2)
        out.append(ModelCheck(name, float(x[i].mean()), f, odd))
    return out


def check(m: Matrix, alpha: float = 0.05, fdr: bool = False, consensus: float = 0.6,
          n_boot: int = 1000, seed: int = 0) -> Report:
    """Run every item check on a matrix."""
    _validate(m)
    if not 0 < alpha < 1:
        raise InputError("alpha must be between 0 and 1")
    if not 0 < consensus <= 1:
        raise InputError("consensus must be in (0, 1]")
    x = m.scores
    n, k = x.shape
    binary = bool(np.isin(x, (0.0, 1.0)).all())
    unit = binary or (x.min() >= 0 and x.max() <= 1)

    r = stats.item_rest(x)
    p = np.array([stats.corr_pvalue_less(float(v), n) for v in r])
    q = stats.bh_adjust(p)
    top, bottom = stats.group_means(x)
    means = x.mean(axis=0)
    totals = x.sum(axis=1)
    flat = np.ptp(x, axis=0) <= 1e-12
    test = q if fdr else p

    seen: dict[str, str] = {}
    items = []
    for j, iid in enumerate(m.items):
        it = Item(iid, float(means[j]), float(r[j]), float(p[j]), float(q[j]), float(top[j]), float(bottom[j]),
                  text=m.text.get(iid), key=m.keys.get(iid))
        details = []
        if flat[j]:
            if unit and means[j] == 0:
                it.flags.append("all-fail")
            elif unit and means[j] == 1:
                it.flags.append("all-pass")
            else:
                it.flags.append("constant")
        elif r[j] < 0 and test[j] <= alpha:
            it.flags.append("inverted")
        if unit:
            msg = _consensus(m, j, consensus, totals)
            if msg:
                it.flags.append("consensus")
                details.append(msg)
        ident = m.identity.get(iid, it.text)
        if ident:
            t = _norm(ident)
            if t in seen:
                it.flags.append("duplicate")
                details.append(f"same text as {seen[t]}")
            else:
                seen[t] = iid
        it.detail = "; ".join(details)
        items.append(it)

    rel = stats.cronbach_alpha(x)
    keep = np.array([not it.needs_review for it in items])
    clean = stats.cronbach_alpha(x[:, keep]) if keep.sum() >= 2 else math.nan
    models = _model_checks(m)

    notes = list(m.notes)
    if n < 15:
        notes.append(f"Only {n} models. Per-item correlations are noisy below about 15, so treat flags loosely.")
    if not math.isfinite(rel):
        notes.append("Every model has the same total score, so reliability cannot be measured.")
    for mc in models:
        if mc.odd:
            notes.append(f"{mc.name} does not follow the other models (fit {mc.fit:.2f}). Check for misaligned item IDs or a broken run.")
    rule = f"{'BH-adjusted q' if fdr else 'one-sided p'} <= {alpha:g}"
    return Report(n, k, binary, rel, stats.alpha_ci(x, n_boot=n_boot, seed=seed), clean, items, models, notes, rule)


@dataclass
class Trim:
    items: list[str]
    n_full: int
    alpha_full: float
    alpha_subset: float
    heldout_rho: float
    random_rho: float
    heldout_bias: float

    def to_dict(self) -> dict:
        return _clean(asdict(self))


def _select(x: np.ndarray, size: int, allowed: np.ndarray) -> np.ndarray:
    """Keep informative items spread across the difficulty range."""
    r = stats.item_rest(x)
    cand = np.flatnonzero(allowed & np.isfinite(r) & (r > 0))
    if len(cand) < size:
        raise InputError(f"only {len(cand)} usable items have a positive item-rest correlation; ask for fewer than {size}")
    cand = cand[np.argsort(x[:, cand].mean(axis=0), kind="stable")]
    bins = np.array_split(cand, min(10, size))
    quota = [len(b) * size / len(cand) for b in bins]
    take = [int(qv) for qv in quota]
    for b in sorted(range(len(bins)), key=lambda b: quota[b] - take[b], reverse=True)[: size - sum(take)]:
        take[b] += 1
    chosen = [b[np.argsort(-r[b], kind="stable")[:t]] for b, t in zip(bins, take)]
    return np.sort(np.concatenate(chosen))


def trim(m: Matrix, size: int, splits: int = 20, seed: int = 0) -> Trim:
    """Pick a smaller item set and measure, on held-out models, how well it keeps the ranking."""
    _validate(m, 8)
    x = m.scores
    n, k = x.shape
    if not 2 <= size < k:
        raise InputError(f"size must be between 2 and {k - 1}")
    rep = check(m, n_boot=0)
    allowed = np.array([not it.needs_review for it in rep.items])
    dup = np.array(["duplicate" not in it.flags for it in rep.items])
    chosen = _select(x, size, allowed)

    rng = np.random.default_rng(seed)
    rho, base, bias = [], [], []
    n_held = max(4, n // 3)
    for _ in range(splits):
        perm = rng.permutation(n)
        held, train = perm[:n_held], perm[n_held:]
        try:
            sub = _select(x[train], size, dup)
        except InputError:
            continue
        full = x[held].mean(axis=1)
        part = x[np.ix_(held, sub)].mean(axis=1)
        rho.append(stats.spearman(full, part))
        bias.append(float((part - full).mean()))
        for _ in range(5):
            rnd = rng.choice(k, size, replace=False)
            base.append(stats.spearman(full, x[np.ix_(held, rnd)].mean(axis=1)))

    def avg(v):
        v = [a for a in v if math.isfinite(a)]
        return float(np.mean(v)) if v else math.nan

    return Trim([m.items[j] for j in chosen], k, stats.cronbach_alpha(x), stats.cronbach_alpha(x[:, chosen]),
                avg(rho), avg(base), avg(bias))
