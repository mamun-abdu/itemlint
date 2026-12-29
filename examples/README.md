# Examples

`synthetic.csv` is made up. It holds simulated answers from 24 models to 120 multiple-choice questions, with faults planted on purpose: 6 wrong answer keys, 24 questions everyone passes, 3 questions nobody passes and 2 duplicates.

Regenerate it with `itemlint demo -o examples/synthetic.csv`. The planted faults are in the second value returned by `itemlint.synth.simulate()`.

`make_chart.py` draws the chart in the main README.
