"""Classical feedback and post-processing. Decoders never receive the target bits."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import pi, tau

import numpy as np
from qiskit import QuantumCircuit

from .circuits import MAX_WORD_BITS, comparison, grover_circuit, midpoint
from .cnf import CNF

Counts = dict[str, int]
Sample = Callable[[list[QuantumCircuit]], list[Counts]]
METHODS = ("notebook", "direct", "balanced")


@dataclass(frozen=True)
class SearchResult:
    counts: Counts
    hits: int
    witness: str | None


def search(formula: CNF, iterations: int, sample: Sample) -> SearchResult:
    """Check only measured assignments. A miss has no UNSAT semantics."""
    (counts,) = sample([grover_circuit(formula, iterations)])
    valid = {s: c for s, c in counts.items() if c > 0 and formula.accepts(s)}
    best = min(valid, key=lambda s: (-valid[s], s), default=None)
    return SearchResult(counts, sum(valid.values()), best)


@dataclass(frozen=True)
class Reading:
    prefix: str
    zeros: int
    ones: int

    @property
    def cut(self) -> float:
        return midpoint(self.prefix)

    @property
    def vote(self) -> str:
        # The source notebook sends a tie to the lower half.
        return "1" if self.ones > self.zeros else "0"


def read_angles(
    preparation: QuantumCircuit, width: int, method: str, sample: Sample
) -> Iterator[Reading]:
    """Only the source prepares the state. Future cuts depend on previous votes."""
    if method not in METHODS or not 1 <= width <= MAX_WORD_BITS:
        raise ValueError("Método o longitud no válidos.")
    variants = ("direct", "flipped") if method == "balanced" else (method,)
    prefix = ""
    for _ in range(width):
        cut = midpoint(prefix)
        counts = sample([comparison(preparation, cut, v) for v in variants])
        zeros, ones = counts[0].get("0", 0), counts[0].get("1", 0)
        if method == "balanced":
            # Two half-batches are submitted together.
            if sum(counts[1].values()) != zeros + ones:
                raise ValueError("Las dos mitades deben tener igual número de shots.")
            zeros += counts[1].get("1", 0)
            ones += counts[1].get("0", 0)
        step = Reading(prefix, zeros, ones)
        yield step
        prefix += step.vote


def fit_quadrant(
    cuts: np.ndarray, ones: np.ndarray, shots: int, *, late_only: bool = False
) -> np.ndarray:
    """Fit one phase parameter per row of observed cuts, without a label grid.

    Restrict to the quadrant picked by the first two votes. All Bernoulli
    log terms are concave inside this quadrant, so bisect the score.
    With late_only, the first two counts select the quadrant only.
    The same code handles one run (1-D inputs) and batches for the paper.
    """
    cuts = np.asarray(cuts, dtype=float)
    ones = np.asarray(ones)
    if cuts.shape != ones.shape or ones.ndim not in (1, 2) or ones.shape[-1] < 2:
        raise ValueError("El ajuste requiere al menos dos rondas y datos compatibles.")
    if shots <= 0 or np.any((ones < 0) | (ones > shots)):
        raise ValueError("Conteos incompatibles con el número de shots.")
    quadrant = 2 * (2 * ones[..., 0] > shots) + (2 * ones[..., 1] > shots)
    lo = quadrant * (pi / 2)
    hi = lo + pi / 2
    width = ones.shape[-1]
    if late_only:
        if width < 3:
            raise ValueError("El ajuste tardío requiere al menos tres rondas.")
        cuts, ones = cuts[..., 2:], ones[..., 2:]
    for _ in range(width + 14):
        center = (lo + hi) / 2
        # d log L / d phi = sum[x cot(v) - (s-x) tan(v)].
        tangent = np.tan(pi / 4 + (center[..., None] - cuts) / 2)
        score = (ones / tangent - (shots - ones) * tangent).sum(axis=-1)
        lo, hi = np.where(score > 0, center, lo), np.where(score > 0, hi, center)
    return (lo + hi) / 2


def fit_readings(rows: list[Reading], *, late_only: bool = False) -> tuple[float, str]:
    """Continuous phase and the nearest grid center, rounded only after fitting."""
    if not rows:
        raise ValueError("El registro está vacío.")
    shots = rows[0].zeros + rows[0].ones
    if any(row.zeros + row.ones != shots for row in rows):
        raise ValueError("El ajuste requiere el mismo número de shots por ronda.")
    angle = float(
        fit_quadrant(
            np.array([row.cut for row in rows]),
            np.array([row.ones for row in rows]),
            shots,
            late_only=late_only,
        )
    )
    label = int(angle / tau * 2 ** len(rows))
    return angle, format(label, f"0{len(rows)}b")
