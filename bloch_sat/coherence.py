"""One-qubit metrology controls with a reusable phase operation.

This is a stronger source than independent copies. No formula or truth value
is passed into these circuits. Each forward or inverse phase use is counted.
"""

from dataclasses import dataclass
from math import pi

from qiskit import QuantumCircuit
from qiskit.circuit import Gate

from .circuits import MAX_WORD_BITS, _with_output, midpoint
from .experiments import Reading

SCHEMES = ("ramsey", "guarded", "reflections")


@dataclass(frozen=True)
class Interrogation:
    powers: tuple[int, ...]
    shots_per_circuit: int

    @property
    def calls(self) -> int:
        return sum(self.powers) * self.shots_per_circuit

    @property
    def samples(self) -> int:
        return len(self.powers) * self.shots_per_circuit


def schedule(width: int, calls: int, scheme: str) -> list[Interrogation]:
    """Fixed cost per cut. No parameter depends on the unknown phase."""
    if not 1 <= width <= MAX_WORD_BITS or scheme not in SCHEMES:
        raise ValueError("Longitud o esquema no válido.")
    if not 2 <= calls <= 4096 or calls & (calls - 1):
        raise ValueError("Usa una potencia de dos entre 2 y 4096 llamadas por ronda.")
    rounds = []
    for i in range(1, width + 1):
        if scheme == "ramsey":
            k = min(calls, 2 ** (i - 1))
        else:
            k = min(calls, 2 ** max(i - 2, 0))
        if scheme == "reflections":
            # Odd powers bracket an even mean. Each arm gets half the shots.
            k = min(k, calls // 2)
            if k > 1:
                rounds.append(Interrogation((k - 1, k + 1), calls // (2 * k)))
                continue
        rounds.append(Interrogation((k,), calls // k))
    return rounds


def coherent_circuit(signal: Gate, cut: float, passes: int, reflections: bool) -> QuantumCircuit:
    """Signal is U_phi, not a numerical phase for the decoder to multiply."""
    if passes < 1 or signal.num_qubits != 1 or (reflections and passes % 2 == 0):
        raise ValueError("Número de pasos o puerta de fase incompatible.")
    qc = _with_output(1, 1, "reflections" if reflections else "ramsey")
    if not reflections:
        qc.h(0)
        # Keep the phase calls explicit, even for virtual RZ implementations.
        qc.barrier()
        for _ in range(passes):
            qc.append(signal, [0])
            qc.barrier()
        qc.p(pi / 2 - passes * cut, 0)
        qc.h(0)
    else:
        # A = H P(pi/2 - cut) U_phi H. One query to the phase source.
        a = QuantumCircuit(1)
        a.h(0)
        a.barrier()
        a.append(signal, [0])
        a.barrier()
        a.p(pi / 2 - cut, 0)
        a.h(0)
        inverse = a.inverse()
        qc.compose(a, inplace=True)
        r = (passes - 1) // 2
        for _ in range(r):
            # Q = - A S_0 A^dagger S_1, acting from right to left.
            qc.z(0)
            qc.compose(inverse, inplace=True)
            qc.x(0)
            qc.z(0)
            qc.x(0)
            qc.compose(a, inplace=True)
            qc.global_phase += pi
        if r % 2:
            qc.x(0)  # Correct the known (-1)^r sign of the sine.
    qc.measure(0, 0)
    return qc


def coherent_readings(signal: Gate, rounds: list[Interrogation], scheme: str, sample):
    prefix = ""
    for interrogation in rounds:
        circuits = [
            coherent_circuit(signal, midpoint(prefix), k, scheme == "reflections")
            for k in interrogation.powers
        ]
        histograms = sample(circuits, shots_override=interrogation.shots_per_circuit)
        zeros = sum(h.get("0", 0) for h in histograms)
        ones = sum(h.get("1", 0) for h in histograms)
        if zeros + ones != interrogation.samples:
            raise ValueError("Presupuesto de lectura inesperado.")
        step = Reading(prefix, zeros, ones)
        yield step
        prefix += step.vote
