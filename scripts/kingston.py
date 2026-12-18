"""Freeze a *simulated* device response using IBM's local FakeKingston snapshot.

Only the gates use Aer noise. Readout is applied explicitly with the two
directional probabilities in the snapshot, instead of Aer's averaged rate.
"""

import json
from math import pi, sin, tau

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeKingston

from bloch_sat.circuits import comparison, midpoint, prepare_phase
from bloch_sat.statistics import ROOT, SOURCES, load_record

MODEL_FILE = ROOT / "results" / "kingston-model.json"


def _active_circuit(compiled, layout):
    """Drop untouched high-index idle wires. Preserve actual physical indices."""
    if compiled.layout.final_index_layout() != layout:
        raise ValueError("Unexpected routing for the fixed small layout.")
    c = QuantumCircuit(len(layout))
    for instruction in compiled.data:
        if instruction.operation.name in {"measure", "barrier"}:
            continue
        c.append(instruction.operation, [compiled.find_bit(q).index for q in instruction.qubits])
    c.save_probabilities([0])
    return c


def build_model():
    backend = FakeKingston()
    properties = backend.properties()
    a = properties.qubit_property(0, "prob_meas1_prep0")[0]
    b = properties.qubit_property(0, "prob_meas0_prep1")[0]
    simulation = AerSimulator(
        method="density_matrix",
        noise_model=NoiseModel.from_backend(backend),
        max_parallel_threads=1,
    )
    result = {
        "source": "FakeKingston + Aer gate noise + directional assignment errors, offline",
        "snapshot": properties.last_update_date.isoformat(),
        "measured_physical_qubit": 0,
        "prob_meas1_prep0": a,
        "prob_meas0_prep1": b,
        "transpiler_seed": 42,
        "optimization_level": 1,
        "variants": {},
    }
    # Compute endpoints at two analytical probes, then check held-out points.
    probes = [(1.23, (1.23 - d) % tau) for d in (pi / 2, -pi / 2)]
    for width in (8, 17):
        probes.extend((midpoint(SOURCES[width]), step.cut) for step in load_record(width))
    rng = np.random.default_rng(907)
    probes.extend(rng.uniform(0, tau, (12, 2)))
    for name in ("notebook", "direct", "flipped"):
        layout = [1, 0] if name == "notebook" else [0]
        manager = generate_preset_pass_manager(
            backend=backend, initial_layout=layout, optimization_level=1, seed_transpiler=42
        )
        circuits = [comparison(prepare_phase(phi), m, name) for phi, m in probes]
        compiled = manager.run(circuits, num_processes=1)
        small = [_active_circuit(circ, layout) for circ in compiled]
        out = simulation.run(small, shots=1, seed_simulator=42).result()
        # save_probabilities returns the diagonal of the density matrix, no sampling.
        p = np.array([out.data(j)["probabilities"][1] for j in range(len(small))])
        reported = a + (1 - a - b) * p
        offset = (reported[0] + reported[1]) / 2
        scale = (reported[0] - reported[1]) / 2
        errors = [
            abs(y - (offset + scale * sin(phi - m)))
            for y, (phi, m) in zip(reported[2:], probes[2:], strict=True)
        ]
        if max(errors) > 1e-10:
            raise ValueError("Response model did not match density-matrix probes.")
        depth = [q.depth() for q in compiled]
        result["variants"][name] = {
            "layout": layout,
            "offset": round(float(offset), 14),
            "scale": round(float(scale), 14),
            "depth_range": [min(depth), max(depth)],
            "cz_per_shot": sorted({d.count_ops().get("cz", 0) for d in compiled}),
            "number_of_checks": len(errors),
            "max_allowed_absolute_error": 1e-10,
        }
    return result


if __name__ == "__main__":
    MODEL_FILE.parent.mkdir(exist_ok=True)
    MODEL_FILE.write_text(json.dumps(build_model(), indent=2) + "\n", encoding="utf8")
    print(MODEL_FILE.read_text())
