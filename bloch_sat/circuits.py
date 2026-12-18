"""Textbook Grover circuits and the angular readout controls."""

from math import pi, tau

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .cnf import CNF


def _with_output(qubits: int, width: int, name: str) -> QuantumCircuit:
    return QuantumCircuit(
        QuantumRegister(qubits, "q"), ClassicalRegister(width, "out"), name=name
    )


def _phase_on_ones(qc: QuantumCircuit, wires: list[int]) -> None:
    """Apply -1 to the all-ones branch. Empty AND is true."""
    if not wires:
        qc.global_phase += pi
    elif len(wires) == 1:
        qc.z(wires[0])
    else:
        qc.h(wires[-1])
        qc.mcx(wires[:-1], wires[-1])
        qc.h(wires[-1])


def phase_oracle(formula: CNF) -> QuantumCircuit:
    """Return |x,0> -> (-1)^F(x) |x,0> using one flag per clause."""
    n, m = formula.n, len(formula.clauses)
    compute = QuantumCircuit(n + m)
    for flag, clause in enumerate(formula.clauses, n):
        if not clause:  # Empty OR is false. Its flag stays at zero.
            continue
        compute.x(flag)
        if any(-lit in clause for lit in clause):  # Always true.
            continue
        # A clause is false precisely when all of its literals are false.
        unique = dict.fromkeys(clause)
        controls = [abs(lit) - 1 for lit in unique]
        positive = [lit - 1 for lit in unique if lit > 0]
        if positive:
            compute.x(positive)
        compute.mcx(controls, flag)
        if positive:
            compute.x(positive)
    oracle = QuantumCircuit(n + m, name="CNF")
    oracle.compose(compute, inplace=True)
    _phase_on_ones(oracle, list(range(n, n + m)))
    oracle.compose(compute.inverse(), inplace=True)
    return oracle


def grover_circuit(formula: CNF, iterations: int) -> QuantumCircuit:
    """Search without a truth table or a precomputed satisfying assignment."""
    if iterations < 0:
        raise ValueError("El número de iteraciones debe ser no negativo.")
    n = formula.n
    data = list(range(n))
    oracle = phase_oracle(formula)
    qc = _with_output(oracle.num_qubits, n, "grover")
    qc.h(data)
    for _ in range(iterations):
        qc.compose(oracle, inplace=True)
        # I - 2|s><s| differs from the common diffuser by a global sign.
        qc.h(data)
        qc.x(data)
        _phase_on_ones(qc, data)
        qc.x(data)
        qc.h(data)
    # Qiskit prints the high classical bit first. q[0] carries x1.
    qc.measure(data, list(reversed(data)))
    return qc


MAX_WORD_BITS = 24


def midpoint(word: str) -> float:
    """Center of a dyadic arc in radians. The empty prefix covers the circle."""
    if len(word) > MAX_WORD_BITS or set(word) - {"0", "1"}:
        raise ValueError(f"Usa una cadena binaria de hasta {MAX_WORD_BITS} bits.")
    return tau * (int(word or "0", 2) + 0.5) / 2 ** len(word)


def prepare_phase(phi: float) -> QuantumCircuit:
    """Laboratory source for a known message. No CNF is evaluated here."""
    prep = QuantumCircuit(1, name="source")
    prep.h(0)
    prep.p(phi, 0)
    return prep


def comparison(
    preparation: QuantumCircuit, cut: float, variant: str = "direct"
) -> QuantumCircuit:
    """Consume a fresh preparation per shot. Never inspect its phase parameter."""
    if variant not in ("notebook", "direct", "flipped"):
        raise ValueError("Variante de lectura desconocida.")
    wires = 2 if variant == "notebook" else 1
    qc = _with_output(wires, 1, variant)
    qc.compose(preparation, [0], inplace=True)
    qc.barrier()
    qc.p(pi / 2 - cut, 0)
    qc.h(0)
    if variant == "notebook":
        # Exact gate order from the two-qubit experiment.
        qc.h(1)
        qc.barrier()
        qc.cp(pi / 2, 0, 1)
        qc.x([0, 1])
        qc.cp(pi / 2, 0, 1)
        qc.x([0, 1])
        qc.h(1)
        qc.sdg(1)
        qc.h(1)
    elif variant == "flipped":
        # Swap physical outcomes. The caller swaps the two counts back.
        qc.barrier()
        qc.x(0)
    qc.barrier()
    qc.measure(wires - 1, 0)
    return qc
