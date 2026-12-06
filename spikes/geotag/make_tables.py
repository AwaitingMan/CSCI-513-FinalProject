"""Render tolerance tables (markdown) from tolerance_results.json (no hand-typed numbers)."""
import json
r = json.load(open("tolerance_results.json"))["table"]
sc = list(r); alts = ["20", "30", "40", "60", "80"]
labs = [("N1", "single observation (1 frame)"), ("N7_one_pass", "7 frames, same scout, one pass (GPS + yaw bias shared)"),
        ("N3_indep", "3 independent scouts x 1 frame"), ("N3x7", "3 scouts x 7 frames")]
out = []
for k, lab in labs:
    out.append(f"\n**{lab}** - median / p95 (m); PASS = median <= 3.0 m\n")
    out.append("| Alt | " + " | ".join(sc) + " |"); out.append("|---" * (len(sc) + 1) + "|")
    for a in alts:
        out.append(f"| {a} m | " + " | ".join(f"{r[s][a][k][0]:.2f} / {r[s][a][k][1]:.2f} {'PASS' if r[s][a][k][0] <= 3.0 else '**FAIL**'}" for s in sc) + " |")
t = json.load(open("tolerance_results.json"))["terrain_40m_nominal"]
out.append("\n**Terrain (40 m, SIM nominal noise)** - median / p95 (m)\n")
keys = list(next(iter(t.values())))
out.append("| relief A | " + " | ".join(keys) + " |"); out.append("|---" * (len(keys) + 1) + "|")
for a, v in t.items():
    out.append(f"| {a} m | " + " | ".join(f"{v[k][0]:.2f} / {v[k][1]:.2f}" for k in keys) + " |")
open("tolerance_tables_full.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
