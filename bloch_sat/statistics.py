"""Conditional binomial predictions and limits for identical phase-state copies."""

import csv
from dataclasses import dataclass
from math import ceil, degrees, log, log1p, pi, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom, binomtest

from .circuits import midpoint
from .experiments import Reading

SOURCES = {4: "1010", 8: "10100101", 17: "10100100101010011"}
SHOTS = 4096
ROOT = Path(__file__).resolve().parents[1]


def load_record(width: int) -> list[Reading]:
    """Reconstruct the cuts strictly from the observed votes."""
    with (ROOT / f"data/kingston-{width}.csv").open(encoding="utf8") as stream:
        rows = []
        prefix = ""
        for index, row in enumerate(csv.DictReader(stream), 1):
            step = Reading(prefix, int(row["zeros"]), int(row["ones"]))
            if (
                int(row["round"]) != index
                or min(step.zeros, step.ones) < 0
                or step.zeros + step.ones != SHOTS
            ):
                raise ValueError("Fila de conteos inválida.")
            prefix += step.vote
            rows.append(step)
    if len(rows) != width:
        raise ValueError("Registro incompleto.")
    return rows


def ideal_p1(phase: float, cut: float) -> float:
    return (1 + sin(phase - cut)) / 2


def wrong_vote(bit: str, shots: int, p1: float) -> float:
    """Probability of missing a requested bit. A tie selects zero."""
    if bit == "1":
        return float(binom.cdf(shots // 2, shots, p1))
    return float(binom.sf(shots // 2, shots, p1))


@dataclass(frozen=True)
class Audit:
    round: int
    prefix: str
    mid_deg: float
    zeros: int
    ones: int
    vote: str
    target_bit: str
    on_true_path: bool
    ideal_p1: float
    observed_p1: float
    expected_ones: float
    z: float
    p_two_sided: float
    correct_path_mid_deg: float
    correct_path_p1: float
    miss_given_correct_prefix: float
    first_miss_probability: float


def audit(word: str, rows: list[Reading]) -> list[Audit]:
    """Keep observed-path model checks separate from counterfactual success."""
    if len(word) != len(rows):
        raise ValueError("La longitud del mensaje no coincide con el registro.")
    phi = midpoint(word)
    survival = 1.0
    result = []
    for i, row in enumerate(rows):
        shots = row.ones + row.zeros
        p = ideal_p1(phi, row.cut)
        true_cut = midpoint(word[:i])
        p_true = ideal_p1(phi, true_cut)
        miss = wrong_vote(word[i], shots, p_true)
        result.append(
            Audit(
                i + 1,
                row.prefix,
                degrees(row.cut),
                row.zeros,
                row.ones,
                row.vote,
                word[i],
                row.prefix == word[:i],
                p,
                row.ones / shots,
                shots * p,
                (row.ones - shots * p) / sqrt(shots * p * (1 - p)),
                float(binomtest(row.ones, shots, p).pvalue),
                degrees(true_cut),
                p_true,
                miss,
                survival * miss,
            )
        )
        survival *= 1 - miss
    return result


def ideal_success(word: str, shots: int = SHOTS) -> float:
    """Exact path probability using the chain rule, not independent bit guesses."""
    phi = midpoint(word)
    chance = 1.0
    for i, bit in enumerate(word):
        chance *= 1 - wrong_vote(bit, shots, ideal_p1(phi, midpoint(word[:i])))
    return chance


def required_copies(bits: int, error: float) -> int:
    """Necessary, not sufficient, for every label to have error <= error."""
    if bits < 1 or not 0 < error < 0.5:
        raise ValueError("Longitud o tolerancia inválida.")
    if bits == 1:
        return 1
    return ceil(log(4 * error * (1 - error)) / log1p(-(sin(pi / 2**bits) ** 2)))


def pair_success(bits: int, copies: int) -> float:
    """Helstrom optimum for a pair of neighboring labels, equal priors."""
    if not copies:
        return 0.5
    if bits == 1:
        return 1.0
    return 0.5 + 0.5 * sqrt(-np.expm1(copies * log1p(-(sin(pi / 2**bits) ** 2))))


def mean_success_bound(bits: int, copies: int) -> float:
    """Fourier weight bound for a uniform prior. Sum by Hamming weight, not word."""
    if bits < 1 or copies < 0:
        raise ValueError("Longitud o presupuesto inválido.")
    size = 2**bits
    weights = np.arange(copies + 1)
    mass = np.bincount(weights % size, weights=binom.pmf(weights, copies, 0.5))
    return min(1.0, float(np.sqrt(mass).sum() ** 2 / size))
