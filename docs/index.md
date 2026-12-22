# improvement-gate

[![CI](https://github.com/The-Science-of-Insight/improvement-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/improvement-gate/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-improvement-gate.svg)](https://pypi.org/project/soi-improvement-gate/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/improvement-gate/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, valid accept gates limited noise but missed most small gains.**

accept_gate is a Python tool: given an agent's and a candidate's scores on the same tasks, it returns keep or do not keep, the gain, a one-sided p-value from a task-level paired test judged against an alpha divided by the number of candidates compared, and warnings. Use it as a self-improving loop's keep decision. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `accept_gate`. Import it as `improvement_gate`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Agent systems case study (2026-12-15): [overview](https://insight.agenticstandardmodel.ai/agents/2026-12-15/case/) · [paper](https://insight.agenticstandardmodel.ai/agents/2026-12-15/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/agents/2026-12-15/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/agents/2026-12-15/case/graph/).

## Install

```bash
pip install soi-improvement-gate
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import improvement_gate
```

```bash
improvement-gate --help          # or: python -m improvement_gate --help
```

| Function |
|---|
| `t_sf(t, df)` |
| `task_diffs(inc, cand)` |
| `pair_diffs(inc, cand)` |
| `paired_t_p(d)` |
| `signflip_p(d, n_flips, rng)` |
| `welch_p(inc, cand)` |
| `decide(rule, inc, cand, alpha=ALPHA, n_flips=500, rng=None)` |
| `wilson(k, n, z=1.959964)` |
| `gate(inc, cand, k=1, alpha=ALPHA, test="t", n_flips=10000, seed=0)` |
| `read_csv(path)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
accept_gate 0.1.0: decide whether a self-improving agent loop should keep a change.

A loop proposes a change to an agent's harness (prompt, tool, workflow), runs the candidate and the current
incumbent on the same tasks, and keeps the change if it looks better. This module replaces "keep if the score
went up" with a paired test that has a stated false-accept rate, and says when the test cannot decide.

Input: two arrays of shape (tasks, repeats), one for the incumbent and one for the candidate, holding scores
(0/1 pass or any number) of runs on the SAME tasks in the same order. Run them fresh and interleaved.

    from accept_gate import gate
    res = gate(inc, cand, k=4)          # k = candidates the loop compared before picking this one
    res.accept, res.p, res.warnings     # keep only if res.accept

    python accept_gate.py runs.csv      # columns: task, arm (incumbent|candidate), run, score
                                        # exit code 0 = keep, 1 = do not keep, 2 = bad input

When to trust it (all from our simulations, scripted in investigate.py; none on real agent runs):
- The unit of the test is the task: per-task mean differences, one-sided paired t test (default) or
  sign-flip test. With a change that helped some tasks and hurt others, task-level tests stayed near their
  nominal 5% while a sign-flip test that counts every (task, repeat) pair as a unit rose to about 7% at 5
  repeats. Use the task as the unit unless you only care about these exact tasks.
- Best-of-k: if the loop tried k candidates and tests the best-looking one on the same runs, the false-accept
  rate grows with k (about 15% at k = 4 on 50 tasks). The gate divides alpha by k (Bonferroni), which held 5%
  in our runs. Screening on one run and confirming the pick on fresh runs (confirm_runs) held 5% too and kept
  more real gains at a slightly smaller budget; prefer it when you can rerun.
- Power is low on small task sets. On 50 tasks with one to five repeats a real 3-point gain was accepted
  10 to 19% of the time; a 6-point gain about a third of the time with 3 repeats. "Not accepted" is therefore NOT evidence that a change is
  useless, and a strict gate in a loop keeps few changes (see the case study). More tasks help most when the
  effect varies by task; in our uniform-effect simulation 200 tasks x 1 run and 50 tasks x 4 runs tied.

When not to trust it: tasks that share structure (repository, template) so they are not independent units;
runs that are not independent (shared cache, shared seed); a candidate that was tuned on the same runs it is
tested on; sequential peeking (testing after every run and stopping when it passes) which this fixed-sample
test does not allow; and scores far from the 0/1 or bounded kind we simulated. The t test uses a normal-theory
reference that can be off with very skewed scores or few tasks; the sign-flip test is exact for up to 12
differing tasks and Monte Carlo above. If every task differs by the same nonzero amount the t statistic is
undefined; the gate then uses the exact sign-flip p-value and warns (the simulation's t rule simply rejected).

Few differing tasks: if only n tasks differ between arms and 2**-n >= alpha / k, even an exact sign-flip test
could not reach alpha whatever the data. The gate then never keeps, for either test: the t test can return a
small p-value on so few differing tasks only because its normal-theory reference is wrong there.
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/improvement-gate/](https://the-science-of-insight.github.io/improvement-gate/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
