"""Reproduce tables without IBM credentials, jobs, or enumeration of messages."""

import csv
import json
from dataclasses import asdict
from math import degrees, prod, sin, tau

import numpy as np
from scipy.stats import binom, binomtest

from bloch_sat.circuits import midpoint
from bloch_sat.cnf import load_cnf
from bloch_sat.execution import local_runner
from bloch_sat.experiments import fit_quadrant, fit_readings, search
from bloch_sat.statistics import (
    ROOT,
    SHOTS,
    SOURCES,
    audit,
    ideal_success,
    load_record,
    mean_success_bound,
    pair_success,
    required_copies,
)

OUTPUT = ROOT / "results"
SEED = 20261218
BATCH = 10_000


def save_table(filename, records):
    with (OUTPUT / filename).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def record_analysis():
    summary = {}
    for width, word in SOURCES.items():
        copies = width * SHOTS
        info = {
            "source": word,
            "phi_deg": degrees(midpoint(word)),
            "copies": copies,
            "majority_ideal_exact": ideal_success(word),
            "uniform_mean_bound": mean_success_bound(width, copies),
            "adjacent_pair_success": pair_success(width, copies),
            "required_for_95_percent_worst_case": required_copies(width, 0.05),
        }
        if width != 4:
            rows = load_record(width)
            details = audit(word, rows)
            save_table(f"rounds-{width}.csv", [asdict(r) for r in details])
            voted = "".join(r.vote for r in rows)
            angle, fitted = fit_readings(rows)
            late_angle, late = fit_readings(rows, late_only=True)
            ci = binomtest(rows[5].ones, SHOTS).proportion_ci(confidence_level=0.95)
            info.update(
                {
                    "majority": voted,
                    "fitted": fitted,
                    "fit_deg": degrees(angle),
                    "late": late,
                    "late_deg": degrees(late_angle),
                    "late_center_error_deg": degrees(midpoint(late) - midpoint(word)),
                    "late_correct_bits": sum(a == b for a, b in zip(word, late, strict=True)),
                    "majority_center_error_deg": degrees(midpoint(voted) - midpoint(word)),
                    "fit_center_error_deg": degrees(midpoint(fitted) - midpoint(word)),
                    "majority_correct_bits": sum(
                        a == b for a, b in zip(word, voted, strict=True)
                    ),
                    "fit_correct_bits": sum(a == b for a, b in zip(word, fitted, strict=True)),
                    "sixth_p1_clopper_pearson_95": list(ci),
                    "min_p_bonferroni_within_run": min(
                        1.0, width * min(r.p_two_sided for r in details)
                    ),
                }
            )
        summary[width] = info
    (OUTPUT / "records.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


def responses():
    """P(logical 1) = offset + scale sin(phi - m), one or two arms."""
    frozen = json.loads((OUTPUT / "kingston-model.json").read_text())["variants"]
    d = {k: (v["offset"], v["scale"]) for k, v in frozen.items()}
    return {
        "ideal": ((0.5, 0.5),),
        "notebook": (d["notebook"],),
        "direct": (d["direct"],),
        "balanced": (d["direct"], (1 - d["flipped"][0], -d["flipped"][1])),
    }


def vote_error(bit, delta, arms):
    """Exact lower or upper tail, convolving the half-batches if necessary."""
    ps = [a + b * sin(delta) for a, b in arms]
    tail = binom.cdf if bit == "1" else binom.sf
    s = SHOTS // len(arms)
    if len(arms) == 1:
        return float(tail(s // 2, s, ps[0]))
    x = np.arange(s + 1)
    return float(binom.pmf(x, s, ps[0]) @ tail(s - x, s, ps[1]))


def model_analysis(models):
    records = []
    for width, word in SOURCES.items():
        for name, arms in models.items():
            errors = [
                vote_error(bit, midpoint(word) - midpoint(word[:j]), arms)
                for j, bit in enumerate(word)
            ]
            records.append(
                {
                    "bits": width,
                    "model": name,
                    "shots": width * SHOTS,
                    "exact_majority": prod(1 - e for e in errors),
                    "miss_6_given_first_5_correct": errors[5] if width >= 6 else "",
                    "correct_first_6": prod(1 - e for e in errors[:6]) if width >= 6 else "",
                }
            )
    save_table("probabilities.csv", records)
    print((OUTPUT / "probabilities.csv").read_text())


def simulate_batch(width, truth, arms, rng):
    """Generate a new feedback path for every trial, never reuse the observed cuts."""
    size = len(truth)
    phases = tau * (truth + 0.5) / 2**width
    prefix = np.zeros(size, dtype=np.int64)
    ones = np.empty((size, width), dtype=np.int64)
    cuts = np.empty((size, width))
    for j in range(width):
        cuts[:, j] = tau * (prefix + 0.5) / 2**j
        signal = np.sin(phases - cuts[:, j])
        counts = sum(rng.binomial(SHOTS // len(arms), a + b * signal) for a, b in arms)
        ones[:, j] = counts
        prefix = 2 * prefix + (2 * counts > SHOTS)
    fit = fit_quadrant(cuts, ones, SHOTS)
    late = fit_quadrant(cuts, ones, SHOTS, late_only=True)
    return (
        prefix,
        np.floor(2**width * fit / tau).astype(np.int64),
        np.floor(2**width * late / tau).astype(np.int64),
    )


def trial_summary(width, population, truth, estimates, model, estimator):
    size = len(truth)
    exact = int(np.sum(truth == estimates))
    ci = binomtest(exact, size).proportion_ci(0.95, method="wilson")
    d = np.abs(estimates - truth)
    error = np.minimum(d, 2**width - d) * 360 / 2**width
    return {
        "bits": width,
        "population": population,
        "model": model,
        "estimator": estimator,
        "trials": size,
        "exact_count": exact,
        "exact_rate": exact / size,
        "wilson_low": ci.low,
        "wilson_high": ci.high,
        "correct_first_6": np.mean(truth >> (width - 6) == estimates >> (width - 6)),
        "mean_bit_accuracy": 1 - np.bitwise_count(estimates ^ truth).mean() / width,
        "mean_abs_circular_deg": error.mean(),
        "se_mean_abs_deg": error.std(ddof=1) / np.sqrt(size),
        "median_abs_circular_deg": np.median(error),
    }


def monte_carlo(models):
    records = []
    for case, (width, population, trials) in enumerate(
        [
            (8, "fixed", 200_000),
            (8, "uniform", 200_000),
            (17, "fixed", 1_000_000),
            (17, "uniform", 1_000_000),
        ]
    ):
        if population == "uniform":
            truth = np.random.default_rng([SEED, case, 0]).integers(0, 2**width, size=trials)
        else:
            truth = np.full(trials, int(SOURCES[width], 2), dtype=np.int64)
        for j, (model, arms) in enumerate(models.items(), 1):
            rng = np.random.default_rng([SEED, case, j])
            predictions = np.empty((3, trials), dtype=np.int64)
            for start in range(0, trials, BATCH):
                block = slice(start, start + BATCH)
                predictions[:, block] = simulate_batch(width, truth[block], arms, rng)
            for label, estimated in zip(("majority", "fit", "late"), predictions, strict=True):
                row = trial_summary(width, population, truth, estimated, model, label)
                records.append(row)
                print(
                    width,
                    population,
                    model,
                    label,
                    f"exact {row['exact_rate']:.6%}, MAE {row['mean_abs_circular_deg']:.6g} deg",
                    flush=True,
                )
    save_table("monte-carlo.csv", records)


def grover_cases():
    records = []
    for name, r in [
        ("unique-01", 1),
        ("alternating", 1),
        ("alternating", 3),
        ("multiple", 0),
        ("multiple", 1),
        ("unsat", 1),
    ]:
        formula = load_cnf(ROOT / "examples" / f"{name}.cnf")
        result = search(formula, r, local_runner(1024, 42))
        records.append(
            {
                "example": name,
                "variables": formula.n,
                "clause_flags": len(formula.clauses),
                "iterations": r,
                "shots": 1024,
                "seed": 42,
                "verified_shots": result.hits,
                "status": "SAT" if result.witness else "UNKNOWN",
                "witness": result.witness or "",
            }
        )
    save_table("grover.csv", records)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    record_analysis()
    grover_cases()
    models = responses()
    model_analysis(models)
    monte_carlo(models)
