"""Seeded ideal execution or visible, opt-in submission to IBM Quantum."""

import getpass
import warnings
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.primitives import StatevectorSampler
from qiskit.transpiler import generate_preset_pass_manager

from .coherence import Interrogation
from .experiments import Counts


class ExecutionError(RuntimeError):
    """A message suitable for displaying without SDK credentials or headers."""


@dataclass(frozen=True)
class Budget:
    qubits: int
    jobs: int
    circuits_per_job: int
    coherent: tuple[Interrogation, ...] = ()

    def describe(self, shots: int) -> str:
        if self.coherent:
            uses = sum(r.calls for r in self.coherent)
            samples = sum(r.samples for r in self.coherent)
            circuits = sum(len(r.powers) for r in self.coherent)
            longest = max(max(r.powers) for r in self.coherent)
            return (
                f"1 qubit lógico · {self.jobs} trabajos · {circuits} circuitos · "
                f"{samples} shots · {uses} usos de fase · máximo {longest} usos por shot."
            )
        total = self.jobs * self.circuits_per_job * shots
        return (
            f"{self.qubits} qubit(s) lógicos. Máximo de {self.jobs} trabajo(s), "
            f"{self.circuits_per_job} circuito(s) por trabajo y {shots} shots por circuito "
            f"({total} preparaciones en total)."
        )


class Runner:
    def __init__(self, sampler, shots: int, pass_manager=None):
        self.sampler = sampler
        self.shots = shots
        self.pass_manager = pass_manager

    def __call__(
        self, circuits: list[QuantumCircuit], *, shots_override: int | None = None
    ) -> list[Counts]:
        shots = self.shots if shots_override is None else shots_override
        if self.pass_manager is not None:
            try:
                circuits = self.pass_manager.run(circuits, num_processes=1)
            except (QiskitError, ValueError, RuntimeError):
                raise ExecutionError("Falló la compilación para la QPU.") from None
            measurements = [
                tuple(
                    c.find_bit(g.qubits[0]).index for g in c.data if g.operation.name == "measure"
                )
                for c in circuits
            ]
            if len(set(measurements)) > 1:
                raise ExecutionError(
                    "Las dos lecturas usan qubits físicos distintos. Selecciona uno con --layout."
                )
            for circuit, wires in zip(circuits, measurements, strict=True):
                two_q = circuit.size(
                    lambda inst: len(inst.qubits) == 2 and inst.operation.name != "barrier"
                )
                print(
                    f"  ISA {circuit.name} · profundidad {circuit.depth()} · 2Q {two_q} · lectura {wires}"
                )
        try:
            job = self.sampler.run(circuits, shots=shots)
            if self.pass_manager is not None:
                print(f"  Job ID {job.job_id()}", flush=True)
            result = job.result()
            histograms = [pub.data.out.get_counts() for pub in result]
        except Exception:
            if self.pass_manager is None:
                raise
            raise ExecutionError(
                "Falló el envío o la lectura de IBM. Revisa los trabajos en la plataforma "
                "antes de repetir para evitar envíos duplicados."
            ) from None
        if len(histograms) != len(circuits) or any(sum(h.values()) != shots for h in histograms):
            raise ExecutionError("El número de resultados o shots es inesperado.")
        return histograms


def local_runner(shots: int, seed: int) -> Runner:
    # Reuse a generator so successive adaptive steps get fresh samples.
    return Runner(StatevectorSampler(seed=np.random.default_rng(seed)), shots)


def _login(instance: str | None):
    from qiskit_ibm_runtime import QiskitRuntimeService

    for _ in range(3):
        try:
            # getpass normally falls back to echoing stdin on some consoles.
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                key = getpass.getpass(
                    "Clave API de IBM Quantum (oculta, 'salir' cancela) "
                ).strip()
        except getpass.GetPassWarning:
            raise ExecutionError("Usa una terminal con entrada oculta para la clave.") from None
        if key.lower() == "salir":
            raise ExecutionError("Acceso cancelado.")
        if not key:
            print("La clave está vacía.")
            continue
        try:
            return QiskitRuntimeService(
                channel="ibm_quantum_platform",
                token=key,
                instance=instance or "auto",
            )
        except Exception:
            # Network, IAM and instance errors can include sensitive details.
            print("No se pudo conectar. Revisa la clave, la instancia y la red.")
        finally:
            del key
    raise ExecutionError("Se agotaron los tres intentos de acceso.")


def ibm_runner(
    budget: Budget,
    shots: int,
    seed: int,
    backend_name: str | None,
    instance: str | None,
    layout: list[int] | None = None,
) -> Runner:
    from qiskit_ibm_runtime import SamplerV2

    if layout is not None and (
        len(set(layout)) != budget.qubits or len(layout) != budget.qubits or min(layout) < 0
    ):
        raise ExecutionError("Indica un índice físico distinto por cada qubit lógico.")
    service = _login(instance)
    required = max(layout) + 1 if layout else budget.qubits
    filters = {"min_num_qubits": required, "simulator": False, "operational": True}
    try:
        if backend_name:
            # backends() excludes mock devices by default, unlike backend().
            devices = service.backends(name=backend_name, include_mocks=False, **filters)
            if not devices:
                raise ExecutionError("La QPU solicitada no está disponible para esta cuenta.")
            backend = devices[0]
        else:
            backend = service.least_busy(**filters)
        if backend.configuration().simulator or backend.num_qubits < required:
            raise ExecutionError("Se requiere una QPU física con suficientes qubits.")
        if layout and len(layout) == 2 and backend.coupling_map.distance(*layout) != 1:
            raise ExecutionError("Usa dos qubits físicos adyacentes.")
        manager = generate_preset_pass_manager(
            backend=backend, optimization_level=1, seed_transpiler=seed, initial_layout=layout
        )
        sampler = SamplerV2(mode=backend)
    except ExecutionError:
        raise
    except Exception:
        raise ExecutionError(
            "No se pudo seleccionar o preparar la QPU. Revisa la instancia y el acceso."
        ) from None
    print(f"IBM Quantum · {backend.name} · {budget.describe(shots)}")
    print("Los trabajos pueden consumir cuota o generar cargos en la instancia seleccionada.")
    if input("Escribe ENVIAR para autorizar esta ejecución ").strip() != "ENVIAR":
        raise ExecutionError("Cancelado antes de enviar trabajos.")
    return Runner(sampler, shots, manager)
