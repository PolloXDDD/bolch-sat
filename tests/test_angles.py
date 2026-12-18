from math import degrees, pi, prod, tau

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from bloch_sat.circuits import comparison, midpoint, prepare_phase
from bloch_sat.execution import local_runner
from bloch_sat.experiments import METHODS, fit_quadrant, fit_readings, read_angles
from bloch_sat.statistics import (
    SHOTS,
    SOURCES,
    audit,
    ideal_p1,
    ideal_success,
    load_record,
    mean_success_bound,
    pair_success,
    required_copies,
)
from scripts.study import vote_error


def test_two_qubit_identity_and_direct_equivalence():
    rng = np.random.default_rng(75)
    for phi, cut in [(0, 0), (0, pi / 2), (pi, pi / 2), *rng.random((32, 2)) * tau]:
        probabilities = []
        for mode in ("notebook", "direct", "flipped"):
            qc = comparison(prepare_phase(phi), cut, mode)
            sv = Statevector.from_instruction(qc.remove_final_measurements(False))
            if mode == "notebook":
                # Both wires carry the same basis label. Check phases too.
                direct = comparison(prepare_phase(phi), cut)
                a, b = Statevector.from_instruction(direct.remove_final_measurements(False))
                np.testing.assert_allclose(
                    sv.data, np.exp(1j * pi / 4) * np.array([a, 0, 0, b]), atol=1e-12
                )
            probabilities.append(sv.probabilities([qc.num_qubits - 1])[1])
        p = ideal_p1(phi, cut)
        np.testing.assert_allclose(probabilities, [p, p, 1 - p], atol=1e-12)


@pytest.mark.parametrize("mode", METHODS)
def test_budget_and_feedback(mode):
    seen = []

    def batch(circuits):
        half = mode == "balanced"
        assert len(circuits) == (2 if half else 1)
        assert all(q.num_qubits == (2 if mode == "notebook" else 1) for q in circuits)
        seen.append(len(circuits) * (2048 if half else 4096))
        if half:
            return [{"1": 2048}, {"0": 2048}]
        return [{"1": 4096}]

    rows = list(read_angles(prepare_phase(midpoint("0" * 17)), 17, mode, batch))
    assert rows[-1].prefix == "1" * 16
    assert rows[-1].ones == 4096
    assert sum(seen) == 69632
    assert len(seen) == 17


def test_ties_go_to_zero_and_are_not_corrected():
    rows = list(
        read_angles(prepare_phase(midpoint("111")), 3, "notebook", lambda cs: [{"1": 1, "0": 1}])
    )
    assert [r.prefix for r in rows] == ["", "0", "00"]


@pytest.mark.parametrize("mode", METHODS)
def test_local_recovery_four_bits(mode):
    r = local_runner(2048 if mode == "balanced" else SHOTS, 42)
    rows = list(read_angles(prepare_phase(midpoint("1010")), 4, mode, r))
    assert "".join(x.vote for x in rows) == "1010"
    assert fit_readings(rows)[1] == "1010"
    assert fit_readings(rows, late_only=True)[1] == "1010"


def test_recorded_path_and_actual_conditional_null():
    rows = load_record(17)
    assert "".join(x.vote for x in rows) == "10100011111101101"
    details = audit(SOURCES[17], rows)
    six = details[5]
    assert degrees(midpoint(SOURCES[17])) == pytest.approx(231.55746459960935)
    assert six.prefix == "10100" and six.vote == "0" and six.ones == 2038
    assert six.mid_deg == pytest.approx(230.625)
    assert six.ideal_p1 == pytest.approx(0.5081369295059097)
    assert six.miss_given_correct_prefix == pytest.approx(0.15243766331471664)
    assert six.p_two_sided == pytest.approx(0.1789705244249728)
    assert details[6].mid_deg == pytest.approx(227.8125)
    assert details[6].correct_path_mid_deg == pytest.approx(233.4375)
    assert all(not x.on_true_path for x in details[6:])
    exact = ideal_success(SOURCES[17])
    assert sum(step.first_miss_probability for step in details) + exact == pytest.approx(1.0)
    assert exact == pytest.approx(0.00167845756478)
    assert ideal_success(SOURCES[8]) == pytest.approx(0.60851167429)


@pytest.mark.parametrize(
    ("bits", "all_fit", "late"),
    [(8, "10100100", "10100101"), (17, "10100100001001110", "10100100001110011")],
)
def test_no_target_for_fits(bits, all_fit, late):
    rows = load_record(bits)
    assert fit_readings(rows)[1] == all_fit
    assert fit_readings(rows, late_only=True)[1] == late


@pytest.mark.parametrize("word", ["00000000", "11001000", "01010101", "10000000", "11111111"])
def test_zero_noise_expected_counts_fit_all_quadrants(word):
    cuts = np.array([midpoint(word[:j]) for j in range(len(word))])
    phi = midpoint(word)
    counts = SHOTS * (1 + np.sin(phi - cuts)) / 2
    for only in [False, True]:
        assert float(fit_quadrant(cuts, counts, SHOTS, late_only=only)) == pytest.approx(
            phi, abs=3e-7
        )


def test_pair_and_mean_bounds():
    assert mean_success_bound(3, 0) == pytest.approx(1 / 8)
    assert mean_success_bound(3, 1) == pytest.approx(2 / 8)
    assert mean_success_bound(17, 69632) == pytest.approx(0.00504641407878)
    assert pair_success(17, 69632) == pytest.approx(0.50316235078)
    t = required_copies(17, 0.05)
    assert t == 2890809370
    assert pair_success(17, t - 1) < 0.95 <= pair_success(17, t)
    assert required_copies(1, 0.05) == 1


def test_balanced_convolution_reduces_to_binomial_in_ideal_case():
    word = SOURCES[17]
    ideal_arms = ((0.5, 0.5), (0.5, 0.5))
    prob = prod(
        1 - vote_error(bit, midpoint(word) - midpoint(word[:i]), ideal_arms)
        for i, bit in enumerate(word)
    )
    assert prob == pytest.approx(ideal_success(word), abs=2e-13)
