"""No network, saved account, real key, or billable job is used by these tests."""

import csv
import getpass
import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import qiskit_ibm_runtime as ibm
from qiskit.circuit.library import PhaseGate
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

import run
from bloch_sat.circuits import comparison, grover_circuit, prepare_phase
from bloch_sat.cnf import parse_dimacs
from bloch_sat.coherence import coherent_circuit
from bloch_sat.execution import Budget, ExecutionError, Runner, _login, ibm_runner


def test_no_echo_fallback(monkeypatch):
    def no_tty(_):
        warnings.warn("No TTY", getpass.GetPassWarning, stacklevel=2)
        pytest.fail("Secret input would echo")

    monkeypatch.setattr(getpass, "getpass", no_tty)
    with pytest.raises(ExecutionError, match="entrada oculta"):
        _login(None)


def test_retries_without_saving_or_echoing(monkeypatch, capsys):
    secret = "sensitive-test-value"
    key_reader = Mock(side_effect=["", secret, secret])
    service = Mock(side_effect=[ValueError(secret), "connected"])
    monkeypatch.setattr(getpass, "getpass", key_reader)
    monkeypatch.setattr(ibm, "QiskitRuntimeService", service)
    assert _login(None) == "connected"
    assert key_reader.call_count == 3
    assert service.call_count == 2
    service.assert_called_with(channel="ibm_quantum_platform", token=secret, instance="auto")
    service.save_account.assert_not_called()
    assert secret not in str(capsys.readouterr())


@pytest.mark.parametrize("answer", ["salir", ""])
def test_no_account_used_on_empty_input(monkeypatch, answer):
    monkeypatch.setattr(getpass, "getpass", lambda _: answer)
    client = Mock()
    monkeypatch.setattr(ibm, "QiskitRuntimeService", client)
    with pytest.raises(ExecutionError):
        _login(None)
    client.assert_not_called()


def test_no_job_before_confirmation(monkeypatch):
    provider = Mock()
    backend = FakeManilaV2()
    monkeypatch.setattr(backend.configuration(), "simulator", False)
    provider.least_busy.return_value = backend
    monkeypatch.setattr("bloch_sat.execution._login", lambda instance: provider)
    sampler = Mock()
    monkeypatch.setattr(ibm, "SamplerV2", sampler)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    with pytest.raises(ExecutionError, match="Cancelado"):
        ibm_runner(Budget(1, 4, 2), 64, 42, None, None, [0])
    sampler.return_value.run.assert_not_called()
    provider.least_busy.assert_called_once_with(
        min_num_qubits=1, simulator=False, operational=True
    )


def test_named_device_selection_and_shot_override(monkeypatch):
    backend = FakeManilaV2()
    monkeypatch.setattr(backend.configuration(), "simulator", False)
    provider = Mock()
    provider.backends.return_value = [backend]
    monkeypatch.setattr("bloch_sat.execution._login", lambda instance: provider)
    monkeypatch.setattr("builtins.input", lambda _: "ENVIAR")
    sampler = Mock()
    mock_counts = Mock()
    mock_counts.get_counts.return_value = {"1": 3}
    pub = SimpleNamespace(data=SimpleNamespace(out=mock_counts))
    sampler.return_value.run.return_value.result.return_value = [pub]
    monkeypatch.setattr(ibm, "SamplerV2", sampler)
    caller = ibm_runner(Budget(1, 1, 1), 128, 42, "physical", None, [0])
    assert caller([comparison(prepare_phase(0.1), 0.2)], shots_override=3) == [{"1": 3}]
    assert sampler.return_value.run.call_args.kwargs["shots"] == 3
    assert provider.backends.call_args.kwargs["include_mocks"] is False
    assert provider.backends.call_args.kwargs["simulator"] is False


def test_submission_failure_does_not_resubmit_or_print_secrets():
    sampler = Mock()
    sampler.run.side_effect = RuntimeError("private-data")
    manager = Mock()
    manager.run.return_value = [comparison(prepare_phase(0.1), 0.2)]
    with pytest.raises(ExecutionError) as err:
        Runner(sampler, 32, manager)([comparison(prepare_phase(0.1), 0.2)])
    assert "private-data" not in str(err.value)
    sampler.run.assert_called_once()


def test_local_runtime_v2_all_families():
    # Actual SamplerV2 local execution includes IBM ISA conversion and BitArray parsing.
    backend = FakeManilaV2()
    sampler = ibm.SamplerV2(mode=backend)
    src = prepare_phase(3.2)
    groups = [
        [comparison(src, 1.7, "direct"), comparison(src, 1.7, "flipped")],
        [comparison(src, 1.7, "notebook")],
        [
            coherent_circuit(PhaseGate(0.6), 0.2, 4, False),
            coherent_circuit(PhaseGate(0.6), 0.2, 3, True),
        ],
        [grover_circuit(parse_dimacs("p cnf 2 2\n-1 0 1 2 0"), 1)],
    ]
    for circuits in groups:
        manager = generate_preset_pass_manager(
            backend=backend,
            optimization_level=1,
            seed_transpiler=42,
            initial_layout=list(range(circuits[0].num_qubits)),
        )
        results = Runner(sampler, 64, manager)(circuits)
        assert len(results) == len(circuits)
        for raw, q in zip(results, circuits, strict=True):
            assert sum(raw.values()) == 64
            assert all(len(bits) == q.num_clbits for bits in raw)


def test_cli_local_never_contacts_ibm(monkeypatch, tmp_path, capsys):
    def no_access(*args):
        pytest.fail("Called IBM from offline command")

    monkeypatch.setattr(run, "ibm_runner", no_access)
    assert run.main(["replay"]) == 0
    assert "15/17" in capsys.readouterr().out
    assert run.main(["grover", "--local"]) == 0
    assert "verificado 01" in capsys.readouterr().out
    assert run.main(["grover", "--local", "--cnf", str(run.ROOT / "examples/unsat.cnf")]) == 0
    assert "UNKNOWN" in capsys.readouterr().out
    path = tmp_path / "measure.csv"
    args = ["angle", "--word", "1010", "--local", "--record", str(path)]
    assert run.main(args) == 0
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(int(r["zeros"]) + int(r["ones"]) == 4096 for r in rows)
    with pytest.raises(SystemExit):
        run.main(args)
    assert run.main(["coherent", "--local", "--calls", "128", "--word", "1010"]) == 0
    assert "512 usos de fase" in capsys.readouterr().out
    assert run.main(["angle", "--phase-deg", "236.25", "--bits", "4", "--local"]) == 0


@pytest.mark.parametrize(
    "opts",
    [
        ["angle", "--local", "--backend", "qpu"],
        ["angle", "--phase-deg", "90"],
        ["angle", "--shots", "3"],
        ["angle", "--local", "--layout", "1"],
        ["grover", "--shots", "0"],
        ["grover", "--iterations", "-1"],
    ],
)
def test_bad_cli(opts):
    with pytest.raises(SystemExit):
        run.main(opts)
