"""Parallel cache warm-up for video analysis with a wall-clock budget (resumable)."""
import sys, time
from multiprocessing import Pool
from pathlib import Path
from analyze import analyze_video
from common import classify, file_sig, save_json, log

folder, out, budget = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
deadline = time.time() + budget
cache = out / "cache"

def job(p):
    c = cache / f"video_{p.name}_{file_sig(p)}.json"
    if c.exists() or time.time() > deadline:
        return None
    try:
        save_json(analyze_video(p), c); return p.name
    except Exception as e:
        return f"FAIL {p.name} {e}"

if __name__ == "__main__":
    vids = sorted(p for p in folder.rglob("*") if p.is_file() and classify(p) == "video")
    todo = [p for p in vids if not (cache / f"video_{p.name}_{file_sig(p)}.json").exists()]
    log(f"{len(vids)-len(todo)}/{len(vids)} cached, {len(todo)} to do")
    with Pool(3) as pool:
        for r in pool.imap_unordered(job, todo):
            if r: log("done", r)
    left = sum(1 for p in vids if not (cache / f"video_{p.name}_{file_sig(p)}.json").exists())
    log("REMAINING", left)
