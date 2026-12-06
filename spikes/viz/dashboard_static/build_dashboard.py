"""Build a single self-contained, offline replay dashboard HTML from a trace JSON.

usage: python build_dashboard.py trace.json out.html
plotly.js is taken from the installed `plotly` Python package (no CDN), the trace is inlined.
The page also has a file picker to load any other trace JSON with the same schema.
"""
import json, sys, pathlib
from plotly.offline import get_plotlyjs
import plotly

src, out = sys.argv[1], sys.argv[2]
trace = json.load(open(src))
tpl = (pathlib.Path(__file__).parent / "template.html").read_text()
html = (tpl.replace("/*PLOTLYJS*/", get_plotlyjs())
           .replace("/*TRACE*/null", json.dumps(trace))
           .replace("__PLOTLY_VER__", plotly.__version__))
pathlib.Path(out).write_text(html)
print(f"wrote {out} ({len(html)/1e6:.2f} MB), plotly.py {plotly.__version__}")
