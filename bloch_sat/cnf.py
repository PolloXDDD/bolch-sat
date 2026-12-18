"""DIMACS input and explicit, classical checks for the small experiments."""

from dataclasses import dataclass
from pathlib import Path

MAX_VARIABLES = 8
MAX_CLAUSES = 8


@dataclass(frozen=True)
class CNF:
    n: int
    clauses: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not 1 <= self.n <= MAX_VARIABLES or len(self.clauses) > MAX_CLAUSES:
            raise ValueError(
                f"Estos ejemplos admiten de 1 a {MAX_VARIABLES} variables "
                f"y hasta {MAX_CLAUSES} cláusulas."
            )
        if any(not 1 <= abs(lit) <= self.n for c in self.clauses for lit in c):
            raise ValueError("Literal fuera del intervalo declarado en la cabecera.")

    def accepts(self, bits: str) -> bool:
        """The printed string is x1 x2 ... xn, with 1 meaning true."""
        if len(bits) != self.n or set(bits) - {"0", "1"}:
            raise ValueError("Asignación binaria de longitud incorrecta.")
        return all(
            any((bits[abs(lit) - 1] == "1") == (lit > 0) for lit in clause)
            for clause in self.clauses
        )


def parse_dimacs(text: str) -> CNF:
    """Handle comments, clauses split across lines and multiple clauses per line."""
    header = None
    clauses = []
    pending = []
    for line_number, line in enumerate(text.splitlines(), 1):
        tokens = line.split()
        if not tokens or tokens[0] == "c":
            continue
        if tokens[0] == "p":
            if header or len(tokens) != 4 or tokens[1] != "cnf":
                raise ValueError(f"Cabecera DIMACS inválida en la línea {line_number}.")
            header = (int(tokens[2]), int(tokens[3]))
            continue
        if header is None:
            raise ValueError("Falta la cabecera p cnf VARIABLES CLÁUSULAS.")
        for token in tokens:
            literal = int(token)
            if literal:
                pending.append(literal)
            else:
                # A repeated literal is one control. Keep both signs for tautologies.
                clauses.append(tuple(dict.fromkeys(pending)))
                pending.clear()
    if not header or pending or header[1] != len(clauses):
        raise ValueError("Revisa la cabecera y el 0 final de cada cláusula DIMACS.")
    return CNF(header[0], tuple(clauses))


def load_cnf(path: Path) -> CNF:
    return parse_dimacs(path.read_text(encoding="utf-8-sig"))
