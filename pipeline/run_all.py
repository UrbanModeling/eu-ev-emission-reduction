"""Run the full workflow from the raw data in data/.

Usage: python -X utf8 pipeline/run_all.py [--from N]"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["pipeline/build_lau_panel.py"],
    ["pipeline/calc_emissions.py"],
    ["pipeline/build_lau_auxiliary.py"],
    ["pipeline/build_more_countries.py"],
    ["pipeline/build_income.py"],
    ["analysis/01_nordic_fleets.py"],
    ["analysis/02_cross_section.py"],
    ["analysis/02_cross_section.py", "--private"],
    ["analysis/02_cross_section.py", "--private", "--gridded"],
    ["analysis/03_degurba.py"],
    ["analysis/04_mileage.py"],
    ["analysis/05_life_cycle_sensitivity.py"],
    ["analysis/06_modelled_vs_observed.py"],
    ["analysis/07_fua.py"],
]
LOGS = ROOT / "logs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1, help="1-based step to start from")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    for i, step in enumerate(STEPS, 1):
        if i < args.start:
            continue
        name = Path(step[0]).stem + "".join("_" + a.lstrip("-") for a in step[1:])
        t0 = time.time()
        print(f"[{i}/{len(STEPS)}] {' '.join(step)}", flush=True)
        with open(LOGS / f"{i:02d}_{name}.log", "w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / step[0]), *step[1:]], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"      {'ok' if r.returncode == 0 else 'FAILED'} in {time.time() - t0:.0f}s (log: logs/{i:02d}_{name}.log)", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
