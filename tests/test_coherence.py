from math import pi, sin

import numpy as np
import pytest
from qiskit.circuit.library import PhaseGate
from qiskit.quantum_info import Statevector

from bloch_sat.circuits import midpoint
from bloch_sat.coherence import SCHEMES, coherent_circuit, coherent_readings, schedule
from bloch_sat.execution import local_runner
from bloch_sat.statistics import SOURCES
from scripts.coherence_study import fixed_path


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("calls", [2, 4, 16, 256, 4096])
def test_exact_budget_and_sign(scheme, calls):
    plan = schedule(17, calls, scheme)
    assert len(plan) == 17
    assert all(r.calls == calls for r in plan)
    for i, round_plan in enumerate(plan):
        assert all(1 <= k <= 2**i for k in round_plan.powers)
        if scheme == "reflections":
            assert all(k % 2 == 1 for k in round_plan.powers)


@pytest.mark.parametrize("passes", [1, 2, 3, 5, 8, 13, 17, 31, 32, 63, 128])
def test_multipass_grover_and_query_count(passes):
    phi = 2.7456
    for reflections in [False, True]:
        if reflections and passes % 2 == 0:
            continue
        for cut in [0.21, pi, 2.002, 4.1]:
            c = coherent_circuit(PhaseGate(phi), cut, passes, reflections)
            angles = [op.operation.params[0] for op in c.data if op.operation.name == "p"]
            forwards = angles.count(phi)
            backwards = angles.count(-phi)
            assert forwards + backwards == passes
            assert backwards == ((passes - 1) // 2 if reflections else 0)
            p = Statevector.from_instruction(c.remove_final_measurements(False)).probabilities()[
                1
            ]
            assert p == pytest.approx(0.5 + 0.5 * sin(passes * (phi - cut)), abs=1e-11)


@pytest.mark.parametrize(
    ("scheme", "chance", "shots"),
    [
        ("ramsey", 0.134546074648, 8195),
        ("guarded", 0.063378089635, 12290),
        ("reflections", 0.023628464067, 12294),
    ],
)
def test_exact_hit_rates_and_normalization(scheme, chance, shots):
    plan = schedule(17, 4096, scheme)
    assert sum(s.samples for s in plan) == shots
    success, rows = fixed_path(SOURCES[17], plan, 1.0)
    assert success == pytest.approx(chance, abs=1.0e-10)
    assert sum(r["first_miss"] for r in rows) + success == pytest.approx(1.0)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_small_execution(scheme):
    plan = schedule(4, 128, scheme)
    rows = list(
        coherent_readings(PhaseGate(midpoint("1010")), plan, scheme, local_runner(128, 42))
    )
    np.testing.assert_equal([row.ones + row.zeros for row in rows], [r.samples for r in plan])
    assert "".join(row.vote for row in rows) == "1010"


def test_bad_schedule_and_even_grover():
    with pytest.raises(ValueError):
        schedule(17, 7, "ramsey")
    with pytest.raises(ValueError):
        coherent_circuit(PhaseGate(0.2), 0.3, 2, True)
