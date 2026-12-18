"""Count signal uses, not powered rotations, in the stronger access model."""

from math import sin, tau

import numpy as np
from scipy.stats import binom, binomtest

from bloch_sat.circuits import midpoint
from bloch_sat.coherence import SCHEMES, Interrogation, schedule
from bloch_sat.statistics import SHOTS, SOURCES
from scripts.study import save_table

SEED = 120971
TRIALS = 1_000_000
ETAS = (1.0, 0.9999, 0.999, 0.99)


def exact_miss(delta, bit, interrogation, eta):
    """Evaluate the target-path conditional error, including the tie convention."""
    ps = [(1 + eta**k * sin(k * delta)) / 2 for k in interrogation.powers]
    s = interrogation.shots_per_circuit
    tail = binom.cdf if bit == "1" else binom.sf
    if len(ps) == 1:
        return float(tail(s // 2, s, ps[0]))
    x = np.arange(s + 1)
    return float(binom.pmf(x, s, ps[0]) @ tail(s - x, s, ps[1]))


def fixed_path(word, rounds, eta):
    survival = 1.0
    profile = []
    for i, (b, experiment) in enumerate(zip(word, rounds, strict=True)):
        delta = midpoint(word) - midpoint(word[:i])
        miss = exact_miss(delta, b, experiment, eta)
        profile.append(
            {
                "round": i + 1,
                "powers": "+".join(map(str, experiment.powers)),
                "shots_per_circuit": experiment.shots_per_circuit,
                "calls": experiment.calls,
                "conditional_miss": miss,
                "first_miss": survival * miss,
            }
        )
        survival *= 1 - miss
    return survival, profile


def uniform_evaluation(words, rounds, eta, rng):
    """A vectorized binomial simulator of the gates' analytic response."""
    n = len(rounds)
    phase = (words + 0.5) * tau / 2**n
    vote = np.zeros_like(words)
    for i, r in enumerate(rounds):
        delta = phase - (vote + 0.5) * tau / 2**i
        count = sum(
            rng.binomial(r.shots_per_circuit, (1 + eta**k * np.sin(k * delta)) / 2)
            for k in r.powers
        )
        vote = 2 * vote + (2 * count > r.samples)
    hits = int((words == vote).sum())
    d = np.abs(words - vote)
    ci = binomtest(hits, len(words)).proportion_ci(0.95, method="wilson")
    return {
        "uniform_trials": len(words),
        "exact_count": hits,
        "uniform_success": hits / len(words),
        "wilson_low": ci.low,
        "wilson_high": ci.high,
        "mean_abs_circular_deg": 360 * np.minimum(d, 2**n - d).mean() / 2**n,
    }


def study():
    target = SOURCES[17]
    words = np.random.default_rng(SEED).integers(0, 2 ** len(target), size=TRIALS)
    results = []
    profiles = []
    for j, name in enumerate(("single", *SCHEMES)):
        plan = (
            [Interrogation((1,), SHOTS)] * len(target)
            if name == "single"
            else schedule(len(target), SHOTS, name)
        )
        for index, eta in enumerate(ETAS):
            rng = np.random.default_rng([SEED, j, index, 1])
            exact, profile = fixed_path(target, plan, eta)
            if index == 0:
                profiles.extend({"scheme": name, **r} for r in profile)
            row = {
                "scheme": name,
                "visibility_per_call": eta,
                "calls": sum(r.calls for r in plan),
                "inverse_calls": (
                    sum((r.calls - r.samples) // 2 for r in plan) if name == "reflections" else 0
                ),
                "shots": sum(r.samples for r in plan),
                "jobs": len(plan),
                "circuits": sum(len(r.powers) for r in plan),
                "peak_calls_per_shot": max(max(r.powers) for r in plan),
                "fixed_success": exact,
                "miss_6_given_first_5_correct": profile[5]["conditional_miss"],
                **uniform_evaluation(words, plan, eta, rng),
            }
            print(name, eta, "fixed", exact, "uniform", row["uniform_success"], flush=True)
            results.append(row)
    save_table("coherent.csv", results)
    save_table("coherent-cuts.csv", profiles)


if __name__ == "__main__":
    study()
