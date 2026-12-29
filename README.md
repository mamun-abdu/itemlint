# itemlint

Find the broken questions in your LLM eval before you trust its scores.

Give itemlint the per-question results of several models. It points out questions that look mis-keyed, questions nobody or everybody passes, and duplicates, and it tells you how reliable the eval is overall.

```console
$ itemlint check examples/synthetic.csv --limit 5
Models                 24
Items                  120
Reliability (KR-20)    0.953  (95% CI 0.931 to 0.964)
Without flagged items  0.957

flag       items  meaning
---------  -----  ----------------------------------------------------------
inverted       2  Stronger models fail more than weaker ones. Check the key.
consensus      3  Most models agree on one answer that is not the key.
all-fail       3  No model passes. Broken key, broken grader, or very hard.
duplicate      2  Same question text as an earlier item.
all-pass      26  Every model passes, so it separates nobody.

Review these first:
item  flag                mean  top 1/3  low 1/3      r      p  note
----  ------------------  ----  -------  -------  -----  -----  ----------------------------------------
q116  inverted,consensus    8%       0%      25%  -0.44  0.016  21 of 24 models answered 'C'; key is 'B'
q056  inverted             21%       0%      38%  -0.39  0.029  What is 43 * 12?
q007  consensus            12%       0%      25%  -0.33  0.056  17 of 24 models answered 'A'; key is 'D'
q099  consensus             4%       0%      12%  -0.32  0.062  21 of 24 models answered 'A'; key is 'D'
q040  all-fail              0%       0%       0%      -      -  What is 16 * 5?
... and 4 more. Use --limit 9 or --csv to see all.

9 of 120 items need a look before you trust this eval. 26 more give every model the same score.
```

The data above is synthetic. No API key or model call is involved; everything is computed from scores you already have.

## Why bother

Eval sets collect mistakes: a wrong answer key, an ambiguous question, a grader that rejects valid answers. They quietly cap every model's score, and a wrong key can reward the weaker model.

Take `q116` from the example. The strongest third of the models pass it 0% of the time and the weakest third 25%. 21 of the 24 models answered C, but the key says B. That pattern is what a wrong key looks like, and in this file it is one.

The example has 6 planted wrong keys. itemlint flagged 4 of them and raised no false alarms. It also found that 26 of the 120 questions are passed by every model, so about a fifth of the eval budget buys no information.

![Item-rest correlation against pass rate. Questions with planted wrong keys sit below zero.](https://raw.githubusercontent.com/mamun-abdu/itemlint/main/docs/items.png)

## Install

itemlint is not on PyPI yet. Install from GitHub (Python 3.10+, numpy is the only dependency):

```bash
pip install git+https://github.com/mamun-abdu/itemlint
```

To read Inspect's `.eval` files on Python 3.13 or older, add zstd support:

```bash
pip install "itemlint[inspect] @ git+https://github.com/mamun-abdu/itemlint"
```

## Usage

Try it on generated data:

```bash
itemlint demo
itemlint check synthetic.csv
```

Then point it at your own results:

```bash
itemlint check results.csv --report report.html --csv items.csv
itemlint check logs/ --metric exact_match --filter flexible-extract
itemlint check results.csv --strict    # exit 1 if anything needs review, for CI
```

### Shrink an eval

`trim` keeps informative questions spread across the difficulty range. It then repeats the selection on part of the models and checks the ranking on the ones it held out, next to a random subset of the same size.

```console
$ itemlint trim examples/synthetic.csv -n 40
Items kept               40 of 120
Reliability, full set    0.953
Reliability, subset      0.957
Held-out rank agreement  0.957
Same-size random subset  0.936
Held-out score shift     -0.050
```

Add `-o keep.txt` to save the IDs. The subset's average score drifts from the full set's, so use it to rank models, not to quote absolute scores. If it barely beats the random subset, a random subset is fine too.

### Size an eval

```console
$ itemlint plan --reliability 0.75 --items 50 --target 0.9
Now:     50 items, reliability 0.750
Target:  150 items for reliability 0.9
This assumes new items behave like the current ones (Spearman-Brown).
```

Pass result files instead of `--reliability` and `--items` to measure the current value.

### From Python

```python
import itemlint

report = itemlint.check(itemlint.load("examples/synthetic.csv"))
print(report.verdict)
for item in report.queue:
    print(item.id, item.flags, item.detail)
```

## Supported formats

The format is detected from the file. You can pass files, globs or a directory.

| Source | What to pass | Notes |
| --- | --- | --- |
| CSV, TSV, JSONL, JSON | Rows with `model`, `item`, `score` | Optional `answer`, `key`, `question`. Without `model`, each file is one model. |
| Wide CSV | One row per model, one column per item | Used when there is no score column. |
| lm-evaluation-harness | `samples_<task>_<date>.jsonl` from `--log_samples` | Model name comes from the parent folder. Pick with `--metric` and `--filter`. |
| Inspect | `.eval` or `.json` logs | `--metric scorer` or `--metric scorer.key`. Epochs use the log's reduced scores. |
| promptfoo | JSON from `--output results.json` | Each provider and prompt is one model. Provider errors count as missing. |

Repeated scores for the same model and item are averaged. Items that some models lack are skipped and counted in the output.

## Methods

People who write exams have checked questions this way for decades. Truong et al. (2025) showed the same idea finds invalid questions in AI benchmarks. itemlint is an independent, lighter implementation of that idea, not a reproduction of their pipeline.

- **Reliability.** Cronbach's alpha (KR-20 for pass/fail scores), with a bootstrap interval that resamples models.
- **inverted.** The correlation between an item and the total on all other items is negative, with a one-sided t-test p-value of at most 0.05. `--fdr` applies Benjamini-Hochberg instead, which is much stricter. With a small panel that often leaves nothing.
- **consensus.** At least 60% of models, including most of the strongest third, gave the same answer marked wrong. Needs answers in the input.
- **all-fail, all-pass, duplicate.** Constant scores, or identical question text.
- **Odd runs.** A model whose results don't track which items the others find easy is called out. This usually means shuffled IDs or a failed run.
- **Planning.** The Spearman-Brown formula.

### Limits

- A flag is a reason to look, not proof. Hard questions that strong models overthink get flagged too.
- You need at least 5 models, and 15 or more with a real spread in ability works better. Near-copies of one model add little.
- The checks assume the eval measures roughly one skill. Split mixed suites by subject.
- The score-only test misses many wrong keys on multiple-choice data, because guessing blurs the signal. Include the `answer` column when you can.

## References

- Truong, S. et al. (2025). [Fantastic Bugs and Where to Find Them in AI Benchmarks](https://arxiv.org/abs/2511.16842). NeurIPS 2025.
- Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika*, 16, 297–334.
- Kuder, G. F. & Richardson, M. W. (1937). The theory of the estimation of test reliability. *Psychometrika*, 2, 151–160.
- Spearman, C. (1910). Correlation calculated from faulty data. *British Journal of Psychology*, 3, 271–295.
- Brown, W. (1910). Some experimental results in the correlation of mental abilities. *British Journal of Psychology*, 3, 296–322.
- Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B*, 57, 289–300.

## Roadmap

- Publish to PyPI
- A worked example on a public benchmark with known errors
- Group near-duplicate models so one model family can't dominate
- Looser matching for free-text answers and near-duplicate questions
- Readers for lighteval and HELM output

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

MIT
