"""Build report/deep.html from results/deep.json, reusing the main report's styles and
chart helpers (single source of truth in report/template.html).

    python report/build_deep.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "deep.json").read_text())
fwd = ROOT / "results" / "forward_test.json"
R["forward"] = json.loads(fwd.read_text()) if fwd.exists() else {}
reg = ROOT / "preregistration" / "spcx_forward_tests_v1.json"
R["prereg_hash"] = hashlib.sha256(reg.read_bytes()).hexdigest()
mg = ROOT / "results" / "merger.json"
R["merger"] = json.loads(mg.read_text()) if mg.exists() else None
add = ROOT / "preregistration" / "addendum_2026-12-02_tesla_merger.json"
if add.exists():
    R["addendum"] = json.loads(add.read_text())
    R["addendum_hash"] = hashlib.sha256(add.read_bytes()).hexdigest()

main = (ROOT / "report" / "template.html").read_text()
style = main[main.index("<style>") + 7: main.index("</style>")]
h0 = main.index("const $=s=>")
h1 = main.index("/* ---------- headline ---------- */")
helpers = main[h0:h1].replace("const F=Object.fromEntries(D.fams.map(f=>[f.key,f]));\n", "")
assert "D.fams" not in helpers

page = (ROOT / "report" / "deep_template.html").read_text()
page = page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers)
blob = json.dumps(R, separators=(",", ":")).replace("</", "<\\/")
(ROOT / "report" / "deep.html").write_text(page.replace("/*__DATA__*/null", blob))
print("wrote report/deep.html", round(len(blob) / 1024), "KB data")
