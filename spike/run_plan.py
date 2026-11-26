import sys, json
from pathlib import Path
from common import load_json, save_json
from plan import plan_all
src = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else src
an = load_json(src / "analysis.json")
tls, rep = plan_all(an)
for n, t in tls.items():
    save_json(t, out / f"timeline_{n}.json")
save_json(rep, out / "report.json")
print(json.dumps(rep, indent=1))
