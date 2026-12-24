#!/usr/bin/env python3
"""Break judge.py one place at a time and see that test_judge.py notices: ``python3 -I mutate.py``.

Mutants: every finding dropped, every input check dropped, every comparison inverted and every ``<`` / ``<=`` style
boundary moved, every ``and`` / ``or`` swapped, every ``not`` removed. A mutant that passes the tests is printed with
its line; exit status 1 if any survives that is not listed in EQUIVALENT with the reason it cannot change a verdict."""

import ast
import concurrent.futures
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
INVERTED = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.GtE: ast.Lt,
    ast.Gt: ast.LtE,
    ast.LtE: ast.Gt,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}
BOUNDARY = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
# (function, source of the unmutated node, kind) -> why no input can tell the mutant from the original
EQUIVALENT = {
    ("is_num", "abs(x) <= sys.float_info.max", "boundary0"): "no measurement is exactly the largest float",
    (
        "check_order",
        "sc[1] < sr[1]",
        "boundary0",
    ): "a pair started together is flagged whichever side counts as first",
    (
        "check_order",
        "c['position'] < r['position']",
        "boundary0",
    ): "equal positions are caught one term earlier",
    (
        "check_cards",
        "c.get('cards') and r.get('cards')",
        "andor",
    ): "a run without cards is already missing:cards",
    (
        "check",
        "self.found.flag(BLOCKER, 'missing:hit', 'evidence.n_ranks is missing')",
        "drop",
    ): "with no rank count nothing is verified, which flags missing:hit for every arm",
    ("check_memory", "spec is not None", "invert0"): "chooses the wording of the detail only",
    (
        "final_class",
        "i['high'] < 0",
        "boundary0",
    ): "an upper bound of exactly 0 only changes which reason says insufficient",
}


def sites(tree):
    """(node, kind) in a fixed order, with the name of the enclosing function."""
    out = []

    def walk(node, where):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            where = node.name
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            called = node.value.func
            name = called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")
            if name in ("flag", "need"):
                out.append((where, node, "drop"))
        if isinstance(node, ast.Compare):
            for index, op in enumerate(node.ops):
                out.append((where, node, f"invert{index}"))
                if type(op) in BOUNDARY:
                    out.append((where, node, f"boundary{index}"))
        if isinstance(node, ast.BoolOp):
            out.append((where, node, "andor"))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            out.append((where, node, "unnot"))
        for child in ast.iter_child_nodes(node):
            walk(child, where)

    walk(tree, "<module>")
    return out


def mutate(source, number):
    tree = ast.parse(source)
    where, node, kind = sites(tree)[number]
    before = ast.unparse(node)
    if kind == "drop":
        node.value = ast.Constant(None)
    elif kind.startswith("invert") or kind.startswith("boundary"):
        table = INVERTED if kind.startswith("invert") else BOUNDARY
        index = int("".join(filter(str.isdigit, kind)))
        node.ops[index] = table[type(node.ops[index])]()
    elif kind == "andor":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    else:
        node.op = ast.UAdd()
        node.operand = ast.Call(ast.Name("bool", ast.Load()), [node.operand], [])
    return ast.unparse(tree), (where, before, kind), node.lineno


def passes(path):
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-B", str(HERE / "test_judge.py"), str(path)],
            capture_output=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def main():
    source = (HERE / "judge.py").read_text()
    count = len(sites(ast.parse(source)))
    with tempfile.TemporaryDirectory() as folder:
        plain = Path(folder, "plain.py")
        plain.write_text(ast.unparse(ast.parse(source)))
        if not passes(plain):
            print("the unmutated source does not pass the tests")
            return 2
        mutants = [mutate(source, n) for n in range(count)]
        paths = []
        for number, (text, _, _) in enumerate(mutants):
            paths.append(Path(folder, f"m{number}.py"))
            paths[-1].write_text(text)
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            survived = [n for n, ok in enumerate(pool.map(passes, paths)) if ok]
    unexplained = 0
    for number in survived:
        _, key, line = mutants[number]
        reason = EQUIVALENT.get(key)
        unexplained += reason is None
        print(f"{'equivalent' if reason else 'SURVIVED'} line {line} {key[0]} [{key[2]}] {key[1]}")
        if reason:
            print(f"    {reason}")
    print(
        f"{count} mutants, {count - len(survived)} caught, {len(survived) - unexplained} equivalent, {unexplained} survived"
    )
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main())
