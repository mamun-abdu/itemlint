import json
import sys
from pathlib import Path

import numpy as np
import pytest

from itemlint import InputError, Matrix, load
from itemlint.io import read_file

DATA = Path(__file__).parent / "data"


def dump(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_long_csv(tmp_path):
    f = tmp_path / "r.csv"
    f.write_text("model,item,score,answer,key\na,1,1,B,B\na,2,0,C,A\nb,1,true,B,B\nb,2,false,D,A\n")
    m = load(f)
    assert m.models == ["a", "b"] and m.scores.tolist() == [[1, 0], [1, 0]]
    assert m.answers["2"]["b"] == "D" and m.keys["2"] == "A"


def test_wide_csv(tmp_path):
    f = tmp_path / "w.csv"
    f.write_text("model,q1,q2\na,1,0.5\nb,0,1\n")
    assert load(f).scores.tolist() == [[1, 0.5], [0, 1]]


def test_one_file_per_model_with_gaps_and_repeats(tmp_path):
    dump(tmp_path / "a.jsonl", [{"id": 1, "correct": 1}, {"id": 1, "correct": 0}, {"id": 2, "correct": 1}])
    dump(tmp_path / "b.jsonl", [{"id": 1, "correct": 1}])
    m = load(str(tmp_path / "*.jsonl"))
    assert m.items == ["1"] and m.scores[0, 0] == 0.5 and len(m.notes) == 2


def lm_row(i, gold, lls, flt="none", h=None):
    pred = int(np.argmax(lls))
    return {"doc_id": i, "doc": {"question": f"Q{i}"}, "target": str(gold), "arguments": {},
            "resps": [[[str(v), "False"]] for v in lls], "filtered_resps": [[str(v), "False"] for v in lls],
            "filter": flt, "metrics": ["acc", "acc_norm"], "doc_hash": h or f"h{i}",
            "acc": float(pred == gold), "acc_norm": 1.0}


def test_lm_eval(tmp_path):
    for name, lls in (("org__a", [-1, -2]), ("org__b", [-3, -2])):
        d = tmp_path / name
        d.mkdir()
        dump(d / "samples_arc_easy_2026-01-02T03-04-05.123.jsonl", [lm_row(0, 0, lls), lm_row(0, 0, [-9, 0], "other")])
        (d / "results_2026-01-02T03-04-05.123.json").write_text("{}")
    m = load(tmp_path)
    assert m.models == ["org__a", "org__b"] and m.scores.ravel().tolist() == [1, 0]
    assert m.answers["0"]["org__b"] == "1" and m.text["0"] == "Q0"
    assert load(tmp_path, metric="acc_norm").scores.sum() == 2
    assert load(tmp_path, filter="other").scores.sum() == 0
    with pytest.raises(InputError, match="acc_norm"):
        load(tmp_path, metric="nope")


def test_lm_eval_mismatch(tmp_path):
    a = dump(tmp_path / "a.jsonl", [lm_row(0, 0, [-1, -2])])
    b = dump(tmp_path / "b.jsonl", [lm_row(0, 0, [-1, -2], h="zzz")])
    with pytest.raises(InputError, match="different content"):
        load([a, b])
    c = dump(tmp_path / "samples_x_2026-01-02T03-04-05.jsonl", [lm_row(0, 0, [-1, -2])])
    d = dump(tmp_path / "samples_y_2026-01-02T03-04-05.jsonl", [lm_row(0, 0, [-1, -2])])
    with pytest.raises(InputError, match="several"):
        load([c, d])


def test_real_inspect_eval_log():
    if sys.version_info < (3, 14):
        pytest.importorskip("zipfile_zstd")
    recs = read_file(DATA / "inspect_demo.eval")
    assert [(r.model, r.item, r.score) for r in recs] == [("mockllm/model", "a", 1.0), ("mockllm/model", "b", 0.0)]


def inspect_log(samples, **kw):
    return {"version": 2, "status": "success", "eval": {"task": "t", "model": "m/x"}, "samples": samples, **kw}


def test_inspect_json(tmp_path):
    f = tmp_path / "log.json"
    f.write_text(json.dumps(inspect_log([
        {"id": 1, "epoch": 1, "input": [{"role": "user", "content": "hi"}], "target": "A", "scores": {"match": {"value": "C", "answer": "A"}}},
        {"id": 2, "epoch": 1, "input": "yo", "target": ["B"], "scores": {"match": {"value": "P"}}},
        {"id": 3, "epoch": 1, "input": "err", "target": "B", "error": {"message": "x"}},
    ])))
    recs = read_file(f)
    assert [r.score for r in recs] == [1.0, 0.5] and recs[0].text == "hi" and recs[1].key == "B"


def test_inspect_epochs_and_dict_scores(tmp_path):
    f = tmp_path / "log.json"
    s = [{"id": 1, "epoch": e, "input": "q", "target": "A", "scores": {"s": {"value": {"f1": v, "em": 0}}}} for e, v in ((1, 1.0), (2, 0.5))]
    f.write_text(json.dumps(inspect_log(s)))
    assert read_file(f)[0].score == 0.75
    assert read_file(f, metric="s.em")[0].score == 0
    f.write_text(json.dumps(inspect_log(s, reductions=[{"scorer": "s", "samples": [{"sample_id": 1, "value": {"f1": 1.0}}]}])))
    assert read_file(f)[0].score == 1.0
    f.write_text(json.dumps(inspect_log(s, status="error")))
    with pytest.raises(InputError, match="status"):
        read_file(f)


def pf_row(prov, idx, ok, **kw):
    return {"promptIdx": 0, "testIdx": idx, "testCase": {"vars": {"q": f"Q{idx}"}}, "provider": {"id": prov},
            "prompt": {"raw": "{{q}}", "label": "{{q}}"}, "vars": {"q": f"Q{idx}"}, "failureReason": 0 if ok else 1,
            "success": ok, "score": float(ok), "namedScores": {"style": 0.5}, **kw}


def test_promptfoo(tmp_path):
    rows = [pf_row("a", 0, True), pf_row("b", 0, False), pf_row("a", 1, True), pf_row("b", 1, False, failureReason=2)]
    f = tmp_path / "out.json"
    f.write_text(json.dumps({"evalId": "e", "results": {"version": 3, "results": rows, "prompts": [], "stats": {}}, "config": {}}))
    m = load(f)
    assert m.items == ["0"] and m.scores.ravel().tolist() == [1, 0] and m.text["0"] == "Q0"
    assert load(f, metric="style").scores.sum() == 1


def test_promptfoo_repeats_and_prompts(tmp_path):
    rows = [pf_row("a", i, i == 0, repeatGroupId="test-0-vars-0", repeatIndex=i) for i in range(2)]
    rows.append(pf_row("a", 0, True, promptIdx=1, prompt={"raw": "p", "label": "cot"}, repeatGroupId="test-0-vars-0"))
    f = tmp_path / "out.json"
    f.write_text(json.dumps({"results": {"version": 3, "results": rows}}))
    m = load(f)
    assert m.models[1] == "a [cot]" and m.scores.ravel().tolist() == [0.5, 1.0]


@pytest.mark.parametrize("name,body", [("a.csv", "model,item,score\na,1,maybe\n"), ("a.jsonl", "{bad"),
                                       ("a.json", '{"x": 1}'), ("a.txt", "x"), ("a.jsonl", ""), ("a.eval", "nope")])
def test_bad_input(tmp_path, name, body):
    f = tmp_path / name
    f.write_text(body)
    with pytest.raises(InputError):
        load(f)


def test_missing_and_shape():
    with pytest.raises(InputError):
        load("does-not-exist.csv")
    with pytest.raises(InputError):
        Matrix.from_array([1, 2, 3])
