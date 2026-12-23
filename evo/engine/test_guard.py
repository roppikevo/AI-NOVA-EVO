"""The guard at every deploy (the Creator 28.11): a patch may not quietly weaken the tests that judge it.

Between two commits it compares every test file: the test functions it defines and the checks it makes (assert
statements and pytest.raises). A test function that disappears, or a file with fewer checks than before, stops the
deploy; new tests and more checks are always fine. A test may still be renamed or removed on purpose - then the
deploy says so and needs the Creator, it is never silent.

    python -m evo.engine.test_guard HEAD~1 HEAD        # exit 1 and the list when something got weaker
"""

from __future__ import annotations

import argparse
import ast
import subprocess


def counts(source: str) -> dict:
    """{"tests": set of test function names, "checks": number of assert statements and pytest.raises uses}."""
    tree = ast.parse(source)
    tests = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")}
    checks = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
    checks += sum(1 for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "raises"
                  and isinstance(n.value, ast.Name) and n.value.id == "pytest")
    return {"tests": tests, "checks": checks}


def _files(ref: str) -> dict[str, str]:
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, "tests/"], capture_output=True, text=True,
                           check=True).stdout.split()
    out = {}
    for n in names:
        if n.endswith(".py"):
            out[n] = subprocess.run(["git", "show", f"{ref}:{n}"], capture_output=True, text=True, check=True).stdout
    return out


def compare(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """What got weaker from `before` to `after` (path -> source)."""
    out = []
    for path, src in sorted(before.items()):
        b = counts(src)
        if path not in after:
            if b["tests"]:
                out.append(f"{path}: the file is gone ({len(b['tests'])} tests)")
            continue
        try:
            a = counts(after[path])
        except SyntaxError as exc:
            out.append(f"{path}: does not parse ({exc.msg})")
            continue
        gone = sorted(b["tests"] - a["tests"])
        if gone:
            out.append(f"{path}: tests gone: {', '.join(gone)}")
        if a["checks"] < b["checks"]:
            out.append(f"{path}: checks {b['checks']} -> {a['checks']}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after", nargs="?", default="HEAD")
    a = ap.parse_args(argv)
    weaker = compare(_files(a.before), _files(a.after))
    for line in weaker:
        print("WEAKER", line)
    print(f"test guard {a.before}..{a.after}: {'STOP' if weaker else 'ok'}")
    return 1 if weaker else 0


if __name__ == "__main__":
    raise SystemExit(main())
