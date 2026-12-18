#!/usr/bin/env python3
"""Run in a terminal. Only live IBM modes prompt for a secret."""

import argparse
import csv
import sys
from contextlib import nullcontext
from math import degrees, isfinite, radians
from pathlib import Path

from qiskit.circuit.library import PhaseGate

from bloch_sat.circuits import MAX_WORD_BITS, midpoint, prepare_phase
from bloch_sat.cnf import load_cnf
from bloch_sat.coherence import SCHEMES, coherent_readings, schedule
from bloch_sat.execution import Budget, ExecutionError, ibm_runner, local_runner
from bloch_sat.experiments import METHODS, fit_readings, read_angles, search
from bloch_sat.statistics import (
    ROOT,
    SHOTS,
    SOURCES,
    audit,
    ideal_success,
    load_record,
    mean_success_bound,
    required_copies,
)


def cli(argv):
    parser = argparse.ArgumentParser(description="Experimentos de Grover y lectura angular")
    sub = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--local", action="store_true", help="simular sin cuenta de IBM")
    common.add_argument("--seed", type=int, default=42, help="semilla local y de compilación")
    common.add_argument("--backend", help="nombre de la QPU física, por defecto la menos ocupada")
    common.add_argument("--instance", help="instancia IBM, por defecto selección automática")
    grover = sub.add_parser("grover", parents=[common], help="búsqueda en una CNF DIMACS pequeña")
    grover.add_argument("--cnf", type=Path, default=ROOT / "examples/unique-01.cnf")
    grover.add_argument("--iterations", type=int, default=1, help="0 da el control uniforme")
    angle = sub.add_parser(
        "angle", parents=[common], help="comparar fases en el ecuador de Bloch"
    )
    coherent = sub.add_parser(
        "coherent", parents=[common], help="control con acceso repetido a una puerta de fase"
    )
    for mode in (grover, angle):
        mode.add_argument("--shots", type=int, default=SHOTS, help="shots totales por ronda")
    for mode in (angle, coherent):
        source = mode.add_mutually_exclusive_group()
        source.add_argument("--word", help="mensaje binario de prueba")
        source.add_argument("--phase-deg", type=float, help="azimut de preparación en grados")
        mode.add_argument("--bits", type=int, help="longitud de salida al usar --phase-deg")
        mode.add_argument(
            "--layout", type=int, nargs="+", help="índices físicos, el último se mide"
        )
        mode.add_argument("--record", type=Path, help="guardar conteos en un CSV nuevo")
    angle.add_argument("--method", choices=METHODS, default="balanced")
    coherent.add_argument("--scheme", choices=SCHEMES, default="guarded")
    coherent.add_argument(
        "--calls", type=int, default=4096, help="usos de la puerta de fase por ronda"
    )
    replay = sub.add_parser("replay", help="analizar los conteos aportados, sin conexión")
    replay.add_argument("--bits", choices=(8, 17), type=int, default=17)
    opts = parser.parse_args(argv or ["grover"])
    if opts.mode == "coherent":
        opts.shots = opts.calls
    if opts.mode != "replay":
        if not 1 <= opts.shots <= 100_000 or not 0 <= opts.seed < 2**32:
            parser.error("Usa de 1 a 100000 shots por ronda y una semilla de 32 bits sin signo.")
        if opts.local and (opts.backend or opts.instance):
            parser.error("--local es incompatible con --backend y --instance.")
    if opts.mode == "grover" and not 0 <= opts.iterations <= 16:
        parser.error("Usa de 0 a 16 iteraciones en estos experimentos pequeños.")
    if opts.mode in {"angle", "coherent"}:
        if opts.local and opts.layout:
            parser.error("--layout requiere una QPU física.")
        if opts.mode == "angle" and opts.method == "balanced" and opts.shots % 2:
            parser.error("balanced requiere un número par de shots.")
        if opts.phase_deg is not None:
            if (
                not isfinite(opts.phase_deg)
                or not opts.bits
                or not 1 <= opts.bits <= MAX_WORD_BITS
            ):
                parser.error(f"Indica un ángulo finito y --bits de 1 a {MAX_WORD_BITS}.")
        elif opts.bits is not None or opts.word == "":
            parser.error("Usa --word con bits o bien --phase-deg junto con --bits.")
        if opts.record and (opts.record.exists() or not opts.record.parent.is_dir()):
            parser.error("Elige un archivo nuevo dentro de un directorio existente.")
    return opts


def runner(args, budget):
    shots = args.shots // budget.circuits_per_job
    if args.local:
        print(f"Simulación ideal · semilla {args.seed} · {budget.describe(shots)}")
        return local_runner(shots, args.seed)
    return ibm_runner(
        budget, shots, args.seed, args.backend, args.instance, getattr(args, "layout", None)
    )


def grover(args):
    formula = load_cnf(args.cnf)
    budget = Budget(formula.n + len(formula.clauses), 1, 1)
    print(
        f"CNF · {formula.n} variables · {len(formula.clauses)} cláusulas · "
        f"{args.iterations} iteración(es) por shot"
    )
    result = search(formula, args.iterations, runner(args, budget))
    print(f"Más frecuentes (x1…xn) {sorted(result.counts.items(), key=lambda x: -x[1])[:8]}")
    print(f"Shots que satisfacen la CNF {result.hits}/{args.shots}")
    if result.witness:
        print(f"SAT · testigo verificado {result.witness}")
    else:
        print("UNKNOWN · ninguna muestra válida. Esto no demuestra UNSAT.")


def report(rows, word=None, *, fit=True):
    voted = "".join(row.vote for row in rows)
    print(f"Mayoría por ronda  {voted}")
    if fit and len(rows) >= 2:
        phase, fitted = fit_readings(rows)
        print(f"Ajuste por fase    {fitted}  ({degrees(phase):.7f}°, modelo ideal)")
    if fit and len(rows) >= 3:
        late_phase, late_word = fit_readings(rows, late_only=True)
        print(f"Ajuste desde i=3   {late_word}  ({degrees(late_phase):.7f}°, modelo ideal)")
    if word:
        print(f"Fuente de prueba   {word}")
        outputs = [("mayoría", voted)]
        if fit and len(rows) >= 2:
            outputs.append(("ajuste completo", fitted))
        if fit and len(rows) >= 3:
            outputs.append(("ajuste desde i=3", late_word))
        for name, out in outputs:
            matches = sum(a == b for a, b in zip(word, out, strict=True))
            print(
                f"{name} · {matches}/{len(word)} bits · {'exacto' if out == word else 'inexacto'}"
            )


def angle(args):
    if args.phase_deg is None:
        word = args.word or SOURCES[8]
        phase, width = midpoint(word), len(word)
    else:
        word = None
        phase, width = radians(args.phase_deg % 360), args.bits
    coherent = args.mode == "coherent"
    if coherent:
        rounds = schedule(width, args.calls, args.scheme)
        budget = Budget(1, width, 1, tuple(rounds))
        print(
            f"Control coherente · {args.scheme} · acceso a U y, para las reflexiones, a su inversa."
        )
        sample = runner(args, budget)
        steps = coherent_readings(PhaseGate(phase), rounds, args.scheme, sample)
    else:
        budget = Budget(
            2 if args.method == "notebook" else 1, width, 2 if args.method == "balanced" else 1
        )
        print(f"Lectura angular · {args.method} · {width} bits")
        sample = runner(args, budget)
        steps = read_angles(prepare_phase(phase), width, args.method, sample)
    rows = []
    output = args.record.open("x", encoding="utf8", newline="") if args.record else nullcontext()
    with output as stream:
        if stream:
            writer = csv.writer(stream)
            writer.writerow(["round", "zeros", "ones"])
        for r in steps:
            rows.append(r)
            if stream:
                writer.writerow([len(rows), r.zeros, r.ones])
                stream.flush()
            print(
                f"{len(rows):2d}  corte {degrees(r.cut):11.6f}°  "
                f"0 × {r.zeros:5d}  1 × {r.ones:5d}  → {r.prefix + r.vote}",
                flush=True,
            )
    report(rows, word, fit=not coherent)


def replay(bits):
    word, rows = SOURCES[bits], load_record(bits)
    print(
        f"Registro aportado · ibm_kingston · {bits * SHOTS} shots · {degrees(midpoint(word)):.9f}°"
    )
    print(" i   corte (°)    unos   E[unos]    P1 ideal    P1 obs.     z    voto")
    for row in audit(word, rows):
        print(
            f"{row.round:2d} {row.mid_deg:11.6f}   {row.ones:4d}  {row.expected_ones:8.2f}   "
            f"{row.ideal_p1:9.6f}  {row.observed_p1:9.6f}  {row.z:6.2f}    {row.vote}"
        )
    report(rows, word)
    print(f"Éxito exacto ideal por mayoría para esta palabra {ideal_success(word):.6%}")
    print(f"Cota media para mensajes uniformes {mean_success_bound(bits, bits * SHOTS):.6%}")
    print(f"Copias necesarias para al menos 95 % en cada mensaje ≥ {required_copies(bits, 0.05)}")


def main(argv=None):
    try:
        args = cli(sys.argv[1:] if argv is None else argv)
        if args.mode == "replay":
            replay(args.bits)
        elif args.mode == "grover":
            grover(args)
        else:
            angle(args)
        return 0
    except (ValueError, OSError, ExecutionError) as exc:
        print(f"Error · {exc}")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nEjecución interrumpida. Revisa los trabajos ya enviados antes de repetir.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
