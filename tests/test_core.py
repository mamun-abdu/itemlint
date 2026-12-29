import csv
import json

import numpy as np
import pytest

import itemlint
from itemlint import InputError, Matrix, check, load, synth, trim
from itemlint.cli import main


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    rows, truth = synth.simulate()
    f = tmp_path_factory.mktemp("d") / "demo.csv"
    synth.write_csv(rows, f)
    return f, truth


def panel(n=20, k=60, seed=0):
    rng = np.random.default_rng(seed)
    a = np.linspace(-2, 2, n)[:, None]
    return (rng.random((n, k)) < 1 / (1 + np.exp(-2 * (a - rng.normal(0, 0.8, k))))).astype(float)


def test_planted_faults(demo):
    f, truth = demo
    rep = check(load(f), n_boot=100)
    by = {it.id: it for it in rep.items}
    for iid, kind in truth.items():
        if kind == "broken":
            assert "all-fail" in by[iid].flags
        if kind == "too-easy":
            assert by[iid].flags == ["all-pass"]
        if kind == "duplicate":
            assert "duplicate" in by[iid].flags
    wrong = [i for i, k in truth.items() if k == "wrong-key"]
    assert sum(by[i].needs_review for i in wrong) >= len(wrong) // 2
    assert sum(it.id not in truth for it in rep.queue) <= 2
    assert rep.alpha_clean > rep.alpha


def test_inverted_item():
    x = panel()
    x[:, 0] = (np.arange(20) < 10).astype(float)
    rep = check(Matrix.from_array(x), fdr=True, n_boot=0)
    assert rep.queue[0].id == "0" and rep.queue[0].flags == ["inverted"]
    assert rep.queue[0].top == 0 and rep.queue[0].bottom == 1


def test_consensus_needs_strong_models():
    x = panel()
    x[:, 0] = 0
    x[15:, 0] = 1  # the five strongest pass
    m = Matrix.from_array(x)
    m.answers["0"] = {name: ("B" if i < 15 else "A") for i, name in enumerate(m.models)}
    assert "consensus" not in check(m, n_boot=0).items[0].flags
    x[:, 0] = 0
    m.answers["0"] = {name: "b " for name in m.models}
    assert "consensus" in check(m, n_boot=0).items[0].flags


def test_odd_model():
    x = panel(k=150)
    x[10] = np.random.default_rng(3).permutation(x[10])
    rep = check(Matrix.from_array(x), n_boot=0)
    assert [mc.name for mc in rep.models if mc.odd] == ["m10"]


def test_continuous_scores():
    x = panel() * 0.5 + 0.25
    x[:, 0] = 0.5
    rep = check(Matrix.from_array(x), n_boot=0)
    assert not rep.binary and rep.items[0].flags == ["constant"]


def test_clean_and_degenerate():
    rep = check(Matrix.from_array(np.ones((6, 5))), n_boot=10)
    assert "No suspicious" in rep.verdict and len(rep.notes) == 2
    json.dumps(rep.to_dict(), allow_nan=False)


def test_rejects_small_inputs():
    with pytest.raises(InputError, match="at least 5"):
        check(Matrix.from_array(panel(n=3)))
    with pytest.raises(InputError):
        check(Matrix.from_array(panel()), alpha=2)


def test_trim(demo):
    f, truth = demo
    t = trim(load(f), 40, splits=5)
    assert len(set(t.items)) == 40 and t.heldout_rho > 0.8
    assert not any(truth.get(i) in ("too-easy", "broken", "duplicate") for i in t.items)
    with pytest.raises(InputError):
        trim(load(f), 500)


def test_cli_check(demo, tmp_path, capsys):
    f, _ = demo
    m = load(f)
    assert main(["check", str(f), "--report", str(tmp_path / "r.md"), "--csv", str(tmp_path / "i.csv")]) == 0
    assert "Review these first" in capsys.readouterr().out
    assert "## Review queue" in (tmp_path / "r.md").read_text()
    assert len(list(csv.DictReader((tmp_path / "i.csv").open()))) == len(m.items)
    assert main(["check", str(f), "--json", "--strict", "--report", str(tmp_path / "r.html")]) == 1
    assert json.loads(capsys.readouterr().out)["n_models"] == 24
    assert "<table>" in (tmp_path / "r.html").read_text()


def test_html_escapes():
    from itemlint.report import to_html
    x = panel()
    x[:, 0] = 0
    m = Matrix.from_array(x)
    m.text["0"] = "<script>alert(1)</script>"
    out = to_html(check(m, n_boot=0))
    assert "<script>" not in out and "&lt;script&gt;" in out


def test_cli_other(demo, tmp_path, capsys):
    f, _ = demo
    assert main(["trim", str(f), "-n", "30", "-o", str(tmp_path / "keep.txt")]) == 0
    assert len((tmp_path / "keep.txt").read_text().split()) == 30
    assert main(["plan", "--reliability", "0.5", "--items", "100", "--target", "0.8"]) == 0
    assert "400 items" in capsys.readouterr().out
    assert main(["plan", str(f)]) == 0
    assert main(["plan"]) == 2
    assert main(["demo", "-o", str(tmp_path / "s.csv")]) == 0
    assert main(["check", "missing.csv"]) == 2
    assert itemlint.__version__
