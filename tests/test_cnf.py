"""Small explicit checks are test fixtures only. The runtime has no truth table."""

from itertools import product
from math import asin, sin, sqrt

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from bloch_sat.circuits import grover_circuit, phase_oracle
from bloch_sat.cnf import CNF, load_cnf, parse_dimacs
from bloch_sat.execution import local_runner
from bloch_sat.experiments import search
from bloch_sat.statistics import ROOT


def example(name):
    return load_cnf(ROOT / "examples" / f"{name}.cnf")


def test_dimacs_format_and_literal_signs():
    formula = parse_dimacs("c comment\n p cnf 3 3\n1 2\n2 0 -2 0\nc split\n-1 3 0\n")
    assert formula == CNF(3, ((1, 2), (-2,), (-1, 3)))
    assert formula.accepts("101")
    assert not formula.accepts("100")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1 0",
        "p sat 1 1\n1 0",
        "p cnf 1 0\np cnf 1 0",
        "p cnf 0 1\n0",
        "p cnf 9 0",
        "p cnf 3 1\n1",
        "p cnf 2 1\n-3 0",
        "p cnf 2 1\n1 0 0",
        "p cnf 1 9\n" + "1 0\n" * 9,
    ],
)
def test_bad_dimacs(text):
    with pytest.raises(ValueError):
        parse_dimacs(text)


@pytest.mark.parametrize(
    "formula",
    [
        example("unique-01"),
        example("alternating"),
        example("multiple"),
        example("unsat"),
        CNF(1, ()),
        CNF(2, ((),)),
        CNF(2, ((1, -1),)),
        CNF(1, ((-1,),)),
        CNF(3, ((1, 2, -3), (-1, -1, -2), (3,))),
        CNF(4, ((1, -2, -3, 4), (-4,))),
    ],
)
def test_exact_phases_and_clean_flags(formula):
    oracle = phase_oracle(formula)
    for assignment in product("01", repeat=formula.n):
        word = "".join(assignment)
        # Qiskit uses a little-endian statevector index.
        idx = int(word[::-1], 2)
        before = Statevector.from_int(idx, 2**oracle.num_qubits)
        after = before.evolve(oracle)
        sign = -1 if formula.accepts(word) else 1
        np.testing.assert_allclose(after.data, sign * before.data, atol=1e-11)


@pytest.mark.parametrize(
    ("name", "known_m"), [("unique-01", 1), ("alternating", 1), ("multiple", 3), ("unsat", 0)]
)
@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_grover_law(name, known_m, rounds):
    f = example(name)
    qc = grover_circuit(f, rounds)
    amps = Statevector.from_instruction(qc.remove_final_measurements(False))
    p = amps.probabilities()
    assert sum(p[2**f.n :]) < 1e-12
    good = sum(p[i] for i in range(2**f.n) if f.accepts(format(i, f"0{f.n}b")[::-1]))
    expected = sin((2 * rounds + 1) * asin(sqrt(known_m / 2**f.n))) ** 2
    assert good == pytest.approx(expected, abs=1e-11)


def test_no_precomputation(monkeypatch):
    seen = []
    original = CNF.accepts

    def spy(self, bits):
        seen.append(bits)
        return original(self, bits)

    monkeypatch.setattr(CNF, "accepts", spy)

    def sample(qcs):
        assert not seen
        assert len(qcs) == 1
        return [{"0000": 7, "0101": 3}]

    result = search(example("alternating"), 3, sample)
    assert result.hits == 3 and result.witness == "0101"
    assert sorted(seen) == ["0000", "0101"]


def test_reversed_bit_order_and_no_false_unsat():
    r = local_runner(100, 1)
    assert search(example("unique-01"), 1, r).counts == {"01": 100}
    assert search(example("multiple"), 1, r).witness is None
    assert search(example("unsat"), 1, r).witness is None
    assert search(example("multiple"), 0, r).witness in {"01", "10", "11"}
