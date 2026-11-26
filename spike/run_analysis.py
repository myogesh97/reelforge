import sys, json
from pathlib import Path
from analyze import analyze_folder
from common import log, save_json
folder = Path(sys.argv[1]); out = Path(sys.argv[2])
res = analyze_folder(folder, out / "cache")
save_json(res, out / "analysis.json")
log("DONE", len(res["videos"]), "videos", len(res["photos"]), "photos", len(res["music"]), "music", "warnings:", len(res["warnings"]))
