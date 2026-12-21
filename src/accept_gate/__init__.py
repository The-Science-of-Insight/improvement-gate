"""accept_gate 0.1.0: decide whether a self-improving agent loop should keep a change.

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
"""
import argparse
import csv
import math
import sys
from dataclasses import dataclass, field

import numpy as np

__version__ = "0.1.0"
ALPHA = 0.05


# ---------- statistics (identical to the functions in investigate.py; the tests check this) ----------
def _betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_sf(t, df):
    """Upper tail P(T > t) of Student's t with df degrees of freedom."""
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return tail if t > 0 else 1.0 - tail


def task_diffs(inc, cand):
    """Per-task difference of mean scores, candidate minus incumbent."""
    return np.asarray(cand, float).mean(axis=1) - np.asarray(inc, float).mean(axis=1)


def pair_diffs(inc, cand):
    """Per-(task, repeat) differences, flattened (repeats treated as independent units)."""
    return (np.asarray(cand, float) - np.asarray(inc, float)).ravel()


def paired_t_p(d):
    """One-sided paired t p-value that the mean difference is above zero; 1.0 when there is no spread."""
    d = np.asarray(d, float)
    n = len(d)
    sd = d.std(ddof=1) if n > 1 else 0.0
    if n < 2 or sd == 0.0:
        return 1.0
    return t_sf(float(d.mean() / (sd / math.sqrt(n))), n - 1)


def signflip_p(d, n_flips, rng):
    """One-sided sign-flip p-value for sum(d) > 0; zeros carry no sign. Exact for at most 12 non-zero
    differences, otherwise n_flips Monte Carlo flips with the +1 rule."""
    d = np.asarray(d, float)
    nz = d[d != 0]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = nz.sum()
    if k <= 12:
        signs = 1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)
        stats = signs @ nz
        return float(np.mean(stats >= obs - 1e-12))
    signs = rng.choice((-1.0, 1.0), size=(n_flips, k))
    stats = signs @ nz
    return float((1 + np.sum(stats >= obs - 1e-12)) / (n_flips + 1))


def welch_p(inc, cand):
    """One-sided Welch test on per-run benchmark scores (runs as the unit, pairing ignored)."""
    x = np.asarray(cand, float).mean(axis=0)
    y = np.asarray(inc, float).mean(axis=0)
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    if vx + vy == 0:
        return 1.0 if x.mean() <= y.mean() else 0.0
    t = (x.mean() - y.mean()) / math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / ((vx ** 2 / (len(x) - 1) if vx > 0 else 0) + (vy ** 2 / (len(y) - 1) if vy > 0 else 0))
    return t_sf(t, df)


def decide(rule, inc, cand, alpha=ALPHA, n_flips=500, rng=None):
    """Accept (True) or reject under one of the rules compared in the case study. Use gate() in practice."""
    inc, cand = np.asarray(inc, float), np.asarray(cand, float)
    gain = cand.mean() - inc.mean()
    if rule == "keep_if_better":
        return bool(gain > 0)
    if rule == "keep_if_not_worse":
        return bool(gain >= 0)
    if rule == "noise_band":
        runs = inc.mean(axis=0)
        if len(runs) < 2:
            raise ValueError("noise_band needs at least two incumbent runs per task")
        return bool(gain > runs.max() - runs.min())
    if rule == "welch_runs":
        return bool(welch_p(inc, cand) < alpha)
    d = task_diffs(inc, cand)
    if rule == "paired_t":
        return bool(d.mean() > 0 and paired_t_p(d) < alpha)
    if rule == "signflip":
        if rng is None:
            rng = np.random.default_rng(0)
        return bool(d.sum() > 0 and signflip_p(d, n_flips, rng) < alpha)
    raise ValueError(f"unknown rule {rule!r}")


def wilson(k, n, z=1.959964):
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ---------- the gate ----------
@dataclass
class GateResult:
    accept: bool
    gain: float               # candidate mean minus incumbent mean, in score units
    p: float                  # one-sided p-value of the chosen test
    alpha_used: float         # alpha / k
    test: str
    tasks: int
    repeats: int
    differing_tasks: int      # tasks whose mean score differs between arms
    warnings: list = field(default_factory=list)

    def summary(self):
        verdict = "KEEP" if self.accept else "DO NOT KEEP (not shown better; not shown useless)"
        lines = [f"{verdict}: gain {self.gain:+.4f}, one-sided p {self.p:.4f} vs alpha {self.alpha_used:.4f} "
                 f"({self.test}, {self.tasks} tasks x {self.repeats} repeats, {self.differing_tasks} tasks differ)"]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def _check(inc, cand):
    inc, cand = np.asarray(inc, dtype=float), np.asarray(cand, dtype=float)
    if inc.ndim == 1:
        inc = inc[:, None]
    if cand.ndim == 1:
        cand = cand[:, None]
    if inc.ndim != 2 or cand.ndim != 2:
        raise ValueError("scores must be arrays of shape (tasks, repeats)")
    if inc.shape[0] != cand.shape[0]:
        raise ValueError("incumbent and candidate must be run on the same tasks (same number of rows)")
    if inc.shape[0] < 2:
        raise ValueError("need at least two tasks")
    if inc.shape[1] < 1 or cand.shape[1] < 1:
        raise ValueError("need at least one run per task in each arm")
    if not (np.all(np.isfinite(inc)) and np.all(np.isfinite(cand))):
        raise ValueError("scores must be finite numbers (no NaN or inf); drop or rerun failed runs")
    return inc, cand


def gate(inc, cand, k=1, alpha=ALPHA, test="t", n_flips=10000, seed=0):
    """Keep the candidate only if a one-sided task-level paired test rejects 'no improvement' at alpha / k.

    inc, cand: (tasks, repeats) scores on the same tasks; repeats may differ between arms.
    k: how many candidates the loop compared on these same runs before picking this one (Bonferroni).
       If the pick was made on other runs and these runs are fresh, pass k=1 (screen then confirm).
    test: "t" (paired t on per-task means) or "signflip" (task-level sign-flip permutation test).
    If so few tasks differ that an exact sign-flip test could not reach alpha / k (2**-n >= alpha / k for n
    differing tasks), the gate does not keep, whatever the t test's p-value, and says why in a warning.
    With test="t", if every task difference is the same nonzero value (no spread, so no t statistic), the
    p-value is the exact sign-flip one (2**-n for n positive differences, 1 for negative) and a warning says so.
    """
    inc, cand = _check(inc, cand)
    if isinstance(k, (bool, np.bool_)) or not (isinstance(k, (int, np.integer)) and k >= 1):
        raise ValueError("k must be a whole number of candidates, at least 1")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be between 0 and 0.5")
    if test not in ("t", "signflip"):
        raise ValueError("test must be 't' or 'signflip'")
    a = alpha / k
    d = task_diffs(inc, cand)
    gain = float(cand.mean() - inc.mean())
    nz = int(np.sum(d != 0))
    zero_spread = test == "t" and nz > 0 and len(d) > 1 and float(d.std(ddof=1)) == 0.0
    if zero_spread:
        # every task differs by the same nonzero amount: the t statistic is undefined, so use the exact
        # sign-flip p-value, which for n equal differences is 2**-n if they are positive and 1 otherwise
        p = 2.0 ** -nz if d[0] > 0 else 1.0
    elif test == "t":
        p = paired_t_p(d)
    else:
        p = signflip_p(d, n_flips, np.random.default_rng(seed))
    too_few = nz > 0 and 2.0 ** -nz >= a
    accept = bool(d.mean() > 0 and p < a and not too_few)
    w = []
    if nz == 0:
        w.append("no task differs between arms; nothing to test")
    elif too_few and test == "signflip":
        w.append(f"only {nz} tasks differ: the exact sign-flip test cannot reach alpha {a:.4f} on so few; add tasks")
    elif too_few:
        w.append(f"only {nz} tasks differ: an exact sign-flip test could not reach alpha {a:.4f} on so few, and "
                 f"the t p-value ({p:.4f}) would rest on very few differing tasks, so the gate does not keep; "
                 "add tasks")
    if zero_spread:
        w.append(f"every task differs by the same amount ({float(d[0]):+.4f}), so the t test is undefined; "
                 "used the exact sign-flip p-value instead")
    if inc.shape[0] < 100:
        w.append(f"{inc.shape[0]} tasks: in our simulations a real 3-point gain was accepted under 20% of the time "
                 "on 50 tasks; a rejection is weak evidence of no effect")
    if k > 1:
        w.append(f"alpha divided by k={k} for picking the best of {k} on the same runs; screening on one run "
                 "and confirming on fresh runs kept more real gains in our simulations")
    if inc.shape[1] == 1 and cand.shape[1] == 1:
        w.append("one run per task per arm: fine for the task-level test, but the task count sets the power")
    return GateResult(accept, gain, float(p), a, test, int(inc.shape[0]), int(min(inc.shape[1], cand.shape[1])),
                      nz, w)


def read_csv(path):
    """Read rows task, arm, run, score into (incumbent, candidate) arrays with tasks in first-seen order."""
    rows = {}
    order = []
    seen = set()
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        need = {"task", "arm", "run", "score"}
        if not rd.fieldnames or not need <= set(rd.fieldnames):
            raise ValueError(f"CSV needs columns {sorted(need)}")
        for r in rd:
            arm = r["arm"].strip().lower()
            if arm not in ("incumbent", "candidate"):
                raise ValueError(f"arm must be incumbent or candidate, got {r['arm']!r}")
            t = r["task"]
            key = (t, arm, r["run"].strip())
            if key in seen:
                raise ValueError(f"duplicate row for task {t!r}, arm {arm}, run {r['run']!r}")
            seen.add(key)
            if t not in rows:
                rows[t] = {"incumbent": [], "candidate": []}
                order.append(t)
            rows[t][arm].append(float(r["score"]))
    ni = {len(rows[t]["incumbent"]) for t in order}
    nc = {len(rows[t]["candidate"]) for t in order}
    if len(ni) != 1 or len(nc) != 1 or 0 in ni or 0 in nc:
        raise ValueError("every task needs the same number of runs in each arm, and at least one")
    return (np.array([rows[t]["incumbent"] for t in order]), np.array([rows[t]["candidate"] for t in order]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired accept gate for self-improving agent loops")
    ap.add_argument("csv", help="rows: task, arm (incumbent|candidate), run, score")
    ap.add_argument("--k", type=int, default=1, help="candidates compared on these runs (Bonferroni)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--test", choices=("t", "signflip"), default="t")
    args = ap.parse_args(argv)
    try:
        inc, cand = read_csv(args.csv)
        res = gate(inc, cand, k=args.k, alpha=args.alpha, test=args.test)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(res.summary())
    return 0 if res.accept else 1  # 2 = input error (argparse also exits 2 on bad arguments)


if __name__ == "__main__":
    sys.exit(main())
