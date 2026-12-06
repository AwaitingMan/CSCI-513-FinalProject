"""T-PER-1 guard: perception code can never reach the simulator's ground-truth module, directly or transitively.

Static check over the import graph of the `swarm` package (no perception module is executed, so heavy optional
dependencies do not matter). Passes vacuously if swarm/perception does not exist.
"""
from __future__ import annotations

import ast
from pathlib import Path

SWARM = Path(__file__).resolve().parents[1]
TRUTH = "swarm.sim.truth"


def _module_file(mod: str):
    p = SWARM.parent.joinpath(*mod.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    if (p / "__init__.py").exists():
        return p / "__init__.py"
    return None


def _module_name(path: Path) -> str:
    rel = path.relative_to(SWARM.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path: Path) -> set:
    mod = _module_name(path)
    pkg = mod if path.name == "__init__.py" else mod.rpartition(".")[0]
    out = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                m = ".".join(base + ([node.module] if node.module else []))
            else:
                m = node.module or ""
            out.add(m)
            for a in node.names:
                out.add(f"{m}.{a.name}")
    # importing a.b.c also runs a/__init__ and a/b/__init__
    full = set()
    for m in out:
        parts = m.split(".")
        for k in range(1, len(parts) + 1):
            full.add(".".join(parts[:k]))
    return {m for m in full if m.split(".")[0] == "swarm"}


def reachable_modules(start_files: list) -> dict:
    """BFS over swarm-internal imports. Returns {module: importer} for every reachable module."""
    seen: dict = {}
    queue = [(_module_name(f), None) for f in start_files]
    while queue:
        m, parent = queue.pop()
        if m in seen:
            continue
        seen[m] = parent
        f = _module_file(m)
        if f is None:
            continue
        for dep in sorted(_imports(f)):
            if dep not in seen:
                queue.append((dep, m))
    return seen


def _chain(seen: dict, m: str) -> list:
    out = [m]
    while seen.get(m):
        m = seen[m]
        out.append(m)
    return out[::-1]


def test_perception_cannot_import_ground_truth():
    perc = SWARM / "perception"
    files = sorted(perc.rglob("*.py")) if perc.is_dir() else []
    seen = reachable_modules(files)
    assert TRUTH not in seen, f"perception reaches ground truth via: {' -> '.join(_chain(seen, TRUTH))}"


def test_public_sim_modules_do_not_import_truth():
    """Modules perception or controllers may legitimately use must stay truth-free."""
    public = ["swarm.sim", "swarm.sim.camera", "swarm.sim.scenario", "swarm.sim.imagery", "swarm.sim.brain",
              "swarm.sim.builtin_controller", "swarm.sim.comms", "swarm.sim.sensors", "swarm.sim.kinematics"]
    seen = reachable_modules([_module_file(m) for m in public])
    assert TRUTH not in seen, f"public sim module reaches truth via: {' -> '.join(_chain(seen, TRUTH))}"


def test_checker_detects_a_violation(tmp_path):
    """The checker itself must catch a transitive import (guards against a vacuous test)."""
    seen = reachable_modules([_module_file("swarm.sim.engine")])
    assert TRUTH in seen
