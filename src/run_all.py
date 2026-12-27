import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from download_data import FOLDERS, MATCHES_FILE, RAW_DIR, XT_FILE, all_match_ids

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent

STEPS = (
    "match_timeline",
    "possession_style",
    "central_circulation_360",
    "final_third_attack",
    "players_common",
    "players_defending",
    "attacking_transition",
    "set_pieces",
    "goals",
    "lineup",
    "corner_delivery",
    "goalkeeper",
    "press_beaten",
    "labels",
    "lanes_profile",
    "v3_p01_summary",
    "v3_p02_shapes",
    "v3_p03_profile",
    "v3_p04_build_up",
    "v3_p04_after_regain",
    "v3_p06_shots",
    "v3_p07_players",
    "v3_p07_chance_check",
    "v3_p07_one_fact",
    "v3_p08_pressing",
    "v3_p08_shape",
    "v3_p09_opponent_arrivals",
    "v3_p10_set_pieces",
    "v4_p06_creators",
    "v4_p07_between_lines",
    "report_v4_build",
)


def raw_data_present() -> bool:
    if not MATCHES_FILE.exists() or not XT_FILE.exists():
        return False
    return all((RAW_DIR / folder / f"{match_id}.json").exists() for match_id in all_match_ids() for folder in FOLDERS)


def run_step(name: str, position: int, total: int) -> None:
    print(f"[{position}/{total}] {name} ...", end=" ", flush=True)
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, str(SRC_DIR / f"{name}.py")],
        cwd=ROOT_DIR,
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
    )
    elapsed = time.monotonic() - started
    if result.returncode:
        print(f"FAILED after {elapsed:.0f}s")
        print(result.stdout[-2000:])
        print(result.stderr[-4000:], file=sys.stderr)
        raise SystemExit(result.returncode)
    print(f"ok {elapsed:.0f}s")
    if result.stderr:
        print(result.stderr, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the report from the raw StatsBomb data.")
    parser.add_argument("--skip-download", action="store_true", help="never download, use data/raw as it is")
    args = parser.parse_args()

    steps = list(STEPS)
    if not args.skip_download:
        if raw_data_present():
            print("data/raw is complete, skipping download")
        else:
            steps.insert(0, "download_data")

    started = time.monotonic()
    for position, name in enumerate(steps, start=1):
        run_step(name, position, len(steps))
    print(f"Done in {(time.monotonic() - started) / 60:.1f} min. Report: output/report/england_prematch_report.pdf")


if __name__ == "__main__":
    main()
