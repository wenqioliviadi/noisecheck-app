# NoiseCheck

A stochastic (Gillespie) simulator for biochemical reaction models.
Andy Liu and Wenqi Olivia Di, BIOE 437/537.

## Install

```
pip install -e .            # or: pip install -e ".[dev]" for the tests
```

## Use from the command line (the web page comes next)

```
python -m noisecheck check    examples/assignment_example.txt
python -m noisecheck run      examples/assignment_example.txt --end 100 --seed 1 --csv run.csv --plot run.html
python -m noisecheck ensemble examples/birth_death.txt --end 100 --runs 500 --dt 1 --seed 1 --csv ens.csv --plot ens.html --overlay 10
python -m noisecheck antimony examples/assignment_example.txt
```

## Model language

```
# comment
J1: A + B -> C; k1        # optional name, reactants -> products; rate constant
2 A -> D; k3              # whole-number stoichiometry
-> A; k4                  # made from nothing
D -> ; k5                 # degraded to nothing
$X -> A; k6               # $ = boundary species, count never changes
A = 100                   # initial molecule count (whole number)
k1 = 0.001                # rate constant
```

At most two reactant molecules per reaction. Propensities are mass action:
`k`, `k·A`, `k·A·B`, `k·A·(A−1)/2`.

## Code map

| File | What it does |
|---|---|
| `noisecheck/parser.py` | Reads model text, reports errors with line numbers |
| `noisecheck/model.py` | The model: species, reactions, stoichiometry matrix, propensities |
| `noisecheck/gillespie.py` | Gillespie direct method, one run |
| `noisecheck/ensemble.py` | Many runs, regular time grid, mean and SD |
| `noisecheck/output.py` | CSV files |
| `noisecheck/export_antimony.py` | Antimony export with rate laws written out |
| `noisecheck/plotting.py` | Step plots and mean ± SD plots (Plotly) |
| `noisecheck/validation.py` | Validation tests V1 and V3 |

## Tests and validation

```
python -m pytest                    # unit tests
python validation/run_day1.py       # V1, V3 and figures -> validation/results/
```
