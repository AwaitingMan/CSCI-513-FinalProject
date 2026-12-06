"""T-PER-1: perception never reaches the simulator's ground truth.

1. Static (AST): no module in swarm/perception imports swarm.sim.truth (the ground-truth side channel) or,
   stricter and current policy, anything in swarm.sim, by `import`, `from ... import`, relative import, or a
   string passed to importlib/__import__. If perception ever needs a public sim module (e.g. swarm.sim.camera),
   relax only the "anything in swarm.sim" part; truth stays forbidden and check 3 catches transitive imports.
2. The real-detector path (detector, geotag, tracker, calibration) does not import sensor_model, the one
   module that receives truth positions as arguments in no-frame runs.
3. Runtime: importing every perception module loads nothing from swarm.sim, in particular not
   swarm.sim.truth, even transitively (passes trivially if swarm/sim does not exist).
"""
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "swarm" / "perception"
REAL_PATH = {"detector", "geotag", "tracker", "calibration"}


def _imports(path: Path):
    tree = ast.parse(path.read_text(), str(path))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            if n.level:   # relative import inside swarm.perception
                base = "swarm.perception" if n.level == 1 else "swarm"
                mod = f"{base}.{n.module}" if n.module else base
            else:
                mod = n.module or ""
            out.append(mod)
            out += [f"{mod}.{a.name}" for a in n.names]
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("import_module", "__import__", "spec_from_file_location") and n.args:
                a0 = n.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    out.append(a0.value)
    return out


def _modules():
    return sorted(p for p in PKG.rglob("*.py") if "_dev" not in p.parts)


def test_perception_has_modules():
    names = {p.stem for p in _modules()}
    assert REAL_PATH <= names and "sensor_model" in names


def test_no_simulator_imports():
    bad = []
    for p in _modules():
        for m in _imports(p):
            if ("truth" in m.split(".")[-1] or m == "swarm.sim" or m.startswith("swarm.sim.") or m.startswith("sim.")
                    or m == "sim" or "/sim/" in m):
                bad.append((p.name, m))
    assert not bad, f"perception imports the simulator: {bad}"


def test_real_detector_path_does_not_import_sensor_model():
    for p in _modules():
        if p.stem in REAL_PATH:
            assert not [m for m in _imports(p) if "sensor_model" in m], p.name


def test_runtime_import_loads_no_sim_module():
    code = ("import sys, importlib, pkgutil, swarm.perception as P\n"
            "for m in pkgutil.iter_modules(P.__path__):\n"
            "    importlib.import_module('swarm.perception.' + m.name)\n"
            "assert 'swarm.sim.truth' not in sys.modules, 'perception loaded the ground-truth module'\n"
            "bad = [k for k in sys.modules if k == 'swarm.sim' or k.startswith('swarm.sim.')]\n"
            "assert not bad, bad\nprint('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr
