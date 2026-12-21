"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

Agent Systems, issue of 2026-12-15, theme "noisy-accept-rules" (keep-if-better accept rules in
self-improving loops keep pure noise; paired, repeated tests cut it at a cost in power). Our own
simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: when a self-improving agent loop decides whether to keep a change from paired runs on a
fixed task set, which accept rule, with how many tasks and repeats, keeps changes with no true effect out
at a known rate while still keeping real gains, and what does that choice do to the loop's true quality
over many rounds? We set no expected answer. Each round's question was chosen after reading the previous
round's result, and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting: a benchmark of T tasks; task i has a latent difficulty a_i (logit scale, Normal(0, 1.5)), and a
harness with quality theta passes task i on one run with probability sigmoid(a_i + theta). Runs are
independent Bernoulli draws. A change shifts theta by delta; its true effect is the change in the mean
pass probability over the benchmark's tasks, in points. Incumbent and candidate are both run r times on
the same T tasks. The functions task_diffs(), paired_t_p(), signflip_p(), welch_p() and decide() are the
ones the tool accept_gate.py packages; the tests check that the tool reproduces them exactly.
"""
import json, math, sys, time
import numpy as np

SEED, SCALE = 20261215, 1.0
SD_A = 1.5            # spread of task difficulty on the logit scale
T_DEFAULT = 50        # tasks in the evaluation set
ALPHA = 0.05          # one-sided level of the paired tests
N_FLIPS = 500         # sign-flip resamples inside the simulation (the tool defaults to more)
RULES = ("keep_if_better", "keep_if_not_worse", "noise_band", "welch_runs", "paired_t", "signflip")


def reps(n):
    return max(20, int(n * SCALE))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------- simulated world ----------
def draw_tasks(rng, T):
    return rng.normal(0.0, SD_A, T)


def delta_for_gain(a, theta, gain):
    """Logit shift that raises the mean pass probability over tasks a by `gain` (a share, e.g. 0.03)."""
    base = sigmoid(a + theta).mean()
    lo, hi = -6.0, 6.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if sigmoid(a + theta + mid).mean() - base < gain:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_arm(rng, a, theta, r):
    """0/1 outcomes of r runs on each task: shape (T, r)."""
    p = sigmoid(a + theta)
    return (rng.random((len(a), r)) < p[:, None]).astype(float)


# ---------- the method packaged in the tool ----------
def _betacf(a, b, x):
    """Continued fraction for the regularized incomplete beta (Numerical Recipes, Lentz's method)."""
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
    """Per-task difference of mean scores, candidate minus incumbent; inputs (T, r) arrays on the same tasks."""
    return np.asarray(cand, float).mean(axis=1) - np.asarray(inc, float).mean(axis=1)


def paired_t_p(d):
    """One-sided p-value of a paired t test (tasks as the unit) that the mean difference is above zero.
    Returns 1.0 when every difference is equal (no spread to test against)."""
    d = np.asarray(d, float)
    n = len(d)
    sd = d.std(ddof=1) if n > 1 else 0.0
    if n < 2 or sd == 0.0:
        return 1.0
    return t_sf(float(d.mean() / (sd / math.sqrt(n))), n - 1)


def signflip_p(d, n_flips, rng):
    """One-sided sign-flip permutation p-value for sum(d) > 0, tasks as the unit; zeros carry no signs.
    Exact enumeration when at most 12 tasks differ, otherwise n_flips Monte Carlo flips with the +1 rule."""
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


def decide(rule, inc, cand, alpha=ALPHA, n_flips=N_FLIPS, rng=None):
    """Accept (True) or reject a candidate under one rule. inc, cand: (T, r) score arrays on the same tasks."""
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
        p = welch_p(inc, cand)
        return bool(p < alpha)
    d = task_diffs(inc, cand)
    if rule == "paired_t":
        return bool(d.mean() > 0 and paired_t_p(d) < alpha)
    if rule == "signflip":
        if rng is None:
            rng = np.random.default_rng(0)
        return bool(d.sum() > 0 and signflip_p(d, n_flips, rng) < alpha)
    raise ValueError(f"unknown rule {rule!r}")


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ---------- rounds ----------
def best_of_k(rng, a, theta, deltas, r):
    """Run the incumbent and k candidates (logit shifts `deltas`) on the same tasks; return the incumbent's
    runs, the runs of the candidate with the highest mean, and that candidate's index."""
    inc = run_arm(rng, a, theta, r)
    cands = [run_arm(rng, a, theta + dl, r) for dl in deltas]
    j = int(np.argmax([c.mean() for c in cands]))
    return inc, cands[j], j


def round1(rng):
    """False accepts under no effect, and acceptance of true gains, for six rules."""
    n = reps(2000)
    T = T_DEFAULT
    out = {"tasks": T, "replays": n, "alpha": ALPHA, "null": {}, "null_ci95": {}, "power": {}}
    for r in (1, 3):
        for k in (1, 4, 8):
            acc = {m: 0 for m in RULES}
            for _ in range(n):
                a = draw_tasks(rng, T)
                inc, cand, _ = best_of_k(rng, a, 0.0, [0.0] * k, r)
                for m in RULES:
                    if r == 1 and m in ("noise_band", "welch_runs"):
                        continue
                    acc[m] += decide(m, inc, cand, rng=rng)
            key = f"r{r}_k{k}"
            rules = [m for m in RULES if not (r == 1 and m in ("noise_band", "welch_runs"))]
            out["null"][key] = {m: acc[m] / n for m in rules}
            out["null_ci95"][key] = {m: dict(zip(("lo", "hi"), wilson(acc[m], n))) for m in rules}
        for g in (0.03, 0.06):
            acc = {m: 0 for m in RULES}
            for _ in range(n):
                a = draw_tasks(rng, T)
                dl = delta_for_gain(a, 0.0, g)
                inc, cand, _ = best_of_k(rng, a, 0.0, [dl], r)
                for m in RULES:
                    if r == 1 and m in ("noise_band", "welch_runs"):
                        continue
                    acc[m] += decide(m, inc, cand, rng=rng)
            rules = [m for m in RULES if not (r == 1 and m in ("noise_band", "welch_runs"))]
            out["power"][f"r{r}_gain{int(round(g * 100))}"] = {m: acc[m] / n for m in rules}
    # run-to-run spread of the benchmark score for one harness (one run per task), for context
    sds = []
    for _ in range(reps(400)):
        a = draw_tasks(rng, T)
        sds.append(run_arm(rng, a, 0.0, 10).mean(axis=0).std(ddof=1))
    out["run_sd_pts_median"] = float(np.median(sds))
    return out


SCENARIOS = {
    # (true effect in points, probability) of one proposed change; reported separately, never pooled
    "mostly_neutral": ((0.0, 0.6), (-0.03, 0.3), (0.03, 0.1)),
    "many_small_gains": ((0.02, 0.5), (0.0, 0.3), (-0.02, 0.2)),
    "rare_large_gains": ((0.08, 0.05), (0.0, 0.65), (-0.03, 0.3)),
    "mostly_harmful": ((-0.02, 0.6), (0.0, 0.3), (0.02, 0.1)),
}
LOOP_RULES = (("keep_if_better", 1, False), ("keep_if_not_worse", 1, False), ("keep_if_better", 3, False),
              ("noise_band", 3, False), ("paired_t", 1, True), ("paired_t", 3, True), ("signflip", 3, True))


def rule_key(rule, r, bonf):
    return f"{rule}{'_bonf' if bonf else ''}_r{r}"


def run_loop(rng, a, rule, r, bonf, scenario, rounds, k):
    """One self-improvement loop on a fixed task set: each round k changes are proposed, the best-scoring is
    tested against fresh incumbent runs, and kept if the rule accepts. Returns the true change in mean pass
    probability, the counts of kept helpful, neutral and harmful changes, and the runs spent."""
    effects = np.array([e for e, _ in SCENARIOS[scenario]])
    probs = np.array([p for _, p in SCENARIOS[scenario]])
    theta, start = 0.0, sigmoid(a).mean()
    kept = {"helpful": 0, "neutral": 0, "harmful": 0}
    runs = 0
    alpha = ALPHA / k if bonf else ALPHA
    for _ in range(rounds):
        gains = effects[rng.choice(len(effects), size=k, p=probs)]
        deltas = [delta_for_gain(a, theta, g) if g != 0 else 0.0 for g in gains]
        inc, cand, j = best_of_k(rng, a, theta, deltas, r)
        runs += (k + 1) * len(a) * r
        if decide(rule, inc, cand, alpha=alpha, rng=rng):
            theta += deltas[j]
            kept["helpful" if gains[j] > 0 else "harmful" if gains[j] < 0 else "neutral"] += 1
    return sigmoid(a + theta).mean() - start, kept, runs


def round2(rng):
    """Twenty-round loops under four mixes of proposed changes, one rule at a time."""
    n = reps(100)
    T, rounds, k = T_DEFAULT, 20, 4
    out = {"loops": n, "rounds": rounds, "k": k, "tasks": T, "scenarios": {}}
    for sc in SCENARIOS:
        res = {}
        for rule, r, bonf in LOOP_RULES:
            fin, kh, kn, kb, below = [], [], [], [], 0
            for _ in range(n):
                a = draw_tasks(rng, T)
                g, kept, runs = run_loop(rng, a, rule, r, bonf, sc, rounds, k)
                fin.append(g)
                kh.append(kept["helpful"]); kn.append(kept["neutral"]); kb.append(kept["harmful"])
                below += g < 0
            fin = np.array(fin)
            res[rule_key(rule, r, bonf)] = {
                "gain_mean": float(fin.mean()), "gain_se": float(fin.std(ddof=1) / math.sqrt(n)),
                "gain_p10": float(np.percentile(fin, 10)), "share_below_start": below / n,
                "kept_helpful": float(np.mean(kh)), "kept_neutral": float(np.mean(kn)),
                "kept_harmful": float(np.mean(kb)), "runs": runs}
        # what a perfect judge would reach: keep the best proposal whenever its true effect is positive
        exp_best = []
        for _ in range(n):
            effects = np.array([e for e, _ in SCENARIOS[sc]])
            probs = np.array([p for _, p in SCENARIOS[sc]])
            a = draw_tasks(rng, T)
            theta, start = 0.0, sigmoid(a).mean()
            for _ in range(rounds):
                g = effects[rng.choice(len(effects), size=k, p=probs)].max()
                if g > 0:
                    theta += delta_for_gain(a, theta, g)
            exp_best.append(sigmoid(a + theta).mean() - start)
        res["oracle"] = {"gain_mean": float(np.mean(exp_best))}
        out["scenarios"][sc] = res
    return out


def pair_diffs(inc, cand):
    """Per-(task, repetition) differences, run j of the candidate against run j of the incumbent on the same
    task, flattened. This is the unit of a pair-level sign-flip test; it treats repeats as independent units."""
    return (np.asarray(cand, float) - np.asarray(inc, float)).ravel()


def round3(rng):
    """Unit of analysis: task-level against pair-level tests when a change helps some tasks and hurts others
    so that its average effect over the population of tasks is exactly zero."""
    n = reps(2000)
    T = T_DEFAULT
    out = {"tasks": T, "replays": n, "alpha": ALPHA, "null": {}, "null_ci95": {}, "accepted_in_sample_positive": {},
           "in_sample_positive": {}, "power_gain3": {}}
    tests = ("keep_if_better", "paired_t", "signflip", "signflip_pairs")
    for tau in (0.0, 0.5, 1.0):
        for r in (1, 3, 5):
            acc = {m: 0 for m in tests}
            pos_acc = {m: 0 for m in tests}
            pos = 0
            for _ in range(n):
                a = draw_tasks(rng, T)
                d_i = rng.normal(0.0, tau, T) if tau > 0 else np.zeros(T)
                inc = run_arm(rng, a, 0.0, r)
                p_c = sigmoid(a + d_i)
                cand = (rng.random((T, r)) < p_c[:, None]).astype(float)
                in_sample = float((p_c - sigmoid(a)).mean())
                pos += in_sample > 0
                dt = task_diffs(inc, cand)
                dp = pair_diffs(inc, cand)
                res = {"keep_if_better": decide("keep_if_better", inc, cand),
                       "paired_t": bool(dt.mean() > 0 and paired_t_p(dt) < ALPHA),
                       "signflip": bool(dt.sum() > 0 and signflip_p(dt, N_FLIPS, rng) < ALPHA),
                       "signflip_pairs": bool(dp.sum() > 0 and signflip_p(dp, N_FLIPS, rng) < ALPHA)}
                for m in tests:
                    acc[m] += res[m]
                    pos_acc[m] += res[m] and in_sample > 0
            key = f"tau{int(round(tau * 10)):02d}_r{r}"
            out["null"][key] = {m: acc[m] / n for m in tests}
            out["null_ci95"][key] = {m: dict(zip(("lo", "hi"), wilson(acc[m], n))) for m in tests}
            out["accepted_in_sample_positive"][key] = {m: (pos_acc[m] / acc[m] if acc[m] else None) for m in tests}
            out["in_sample_positive"][key] = pos / n
    # power for a uniform 3-point gain (no heterogeneity), same tests
    for r in (1, 3, 5):
        acc = {m: 0 for m in tests}
        for _ in range(n):
            a = draw_tasks(rng, T)
            dl = delta_for_gain(a, 0.0, 0.03)
            inc = run_arm(rng, a, 0.0, r)
            cand = run_arm(rng, a, dl, r)
            dt, dp = task_diffs(inc, cand), pair_diffs(inc, cand)
            acc["keep_if_better"] += decide("keep_if_better", inc, cand)
            acc["paired_t"] += bool(dt.mean() > 0 and paired_t_p(dt) < ALPHA)
            acc["signflip"] += bool(dt.sum() > 0 and signflip_p(dt, N_FLIPS, rng) < ALPHA)
            acc["signflip_pairs"] += bool(dp.sum() > 0 and signflip_p(dp, N_FLIPS, rng) < ALPHA)
        out["power_gain3"][f"r{r}"] = {m: acc[m] / n for m in tests}
    return out


def screen_confirm(rng, a, theta, deltas, r_screen, r_confirm, alpha):
    """Screen k candidates and the incumbent with r_screen runs per task, pick the best-scoring candidate, then
    run that candidate and the incumbent again (r_confirm fresh runs each) and test only the fresh runs with a
    task-level paired t test at alpha. Returns (accepted, index of the picked candidate)."""
    _, _, j = best_of_k(rng, a, theta, deltas, r_screen)
    inc = run_arm(rng, a, theta, r_confirm)
    cand = run_arm(rng, a, theta + deltas[j], r_confirm)
    return decide("paired_t", inc, cand, alpha=alpha), j


def round4(rng):
    """Matched budgets: correcting for best-of-k on the same runs against screening then confirming on fresh
    runs, at 50 and 200 tasks; and, for one candidate, more tasks against more repeats."""
    n = reps(2000)
    k = 4
    out = {"replays": n, "k": k, "alpha": ALPHA, "selection": {}, "selection_ci95": {}, "budget_runs_per_task": {
        "same_r2": (k + 1) * 2, "screen_confirm": (k + 1) * 1 + 2 * 2}, "tasks_vs_repeats": {}}
    for T in (50, 200):
        for gain in (0.0, 0.03, 0.06):
            cnt = {"same_uncorrected": 0, "same_bonferroni": 0, "screen_confirm": 0}
            for _ in range(n):
                a = draw_tasks(rng, T)
                deltas = [0.0] * k
                if gain > 0:
                    deltas[0] = delta_for_gain(a, 0.0, gain)
                inc, cand, j = best_of_k(rng, a, 0.0, deltas, 2)
                ok = (j == 0) if gain > 0 else True
                cnt["same_uncorrected"] += ok and decide("paired_t", inc, cand, alpha=ALPHA)
                cnt["same_bonferroni"] += ok and decide("paired_t", inc, cand, alpha=ALPHA / k)
                acc, j2 = screen_confirm(rng, a, 0.0, deltas, 1, 2, ALPHA)
                cnt["screen_confirm"] += acc and ((j2 == 0) if gain > 0 else True)
            key = f"T{T}_gain{int(round(gain * 100))}"
            out["selection"][key] = {m: c / n for m, c in cnt.items()}
            if gain == 0:
                out["selection_ci95"][key] = {m: dict(zip(("lo", "hi"), wilson(c, n))) for m, c in cnt.items()}
    # one candidate, 200 runs per arm: 50 tasks x 4 repeats against 200 tasks x 1 run
    for gain in (0.0, 0.03, 0.06):
        res = {}
        for T, r in ((50, 4), (200, 1)):
            c = 0
            for _ in range(n):
                a = draw_tasks(rng, T)
                dl = delta_for_gain(a, 0.0, gain) if gain > 0 else 0.0
                inc, cand = run_arm(rng, a, 0.0, r), run_arm(rng, a, dl, r)
                c += decide("paired_t", inc, cand)
            res[f"T{T}_r{r}"] = c / n
        out["tasks_vs_repeats"][f"gain{int(round(gain * 100))}"] = res
    return out


def design():
    """Design constants quoted in the article (no random draws)."""
    sc = {}
    for name, mix in SCENARIOS.items():
        e = {}
        for eff, pr in mix:
            tag = "help" if eff > 0 else "harm" if eff < 0 else "neutral"
            e[tag] = abs(eff)
            e["p_" + tag] = pr
        sc[name] = e
    return {"sd_a": SD_A, "alpha": ALPHA, "n_flips": N_FLIPS, "tasks": T_DEFAULT, "tasks_large": 200,
            "gain_small": 0.03, "gain_large": 0.06, "tau_mid": 0.5, "tau_high": 1.0, "k_mid": 4, "k_high": 8,
            "r_max": 5, "loop_rounds": 20, "same_runs": 2, "screen_runs": 1, "confirm_runs": 2,
            "browser_scale": 0.25, "scenarios": sc}


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {"design": design()}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = _clean(r)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
