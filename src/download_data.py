import json
import urllib.request
from http.client import HTTPException
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/hudl/open-data/master/data"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
COMPETITION_ID = 55
SEASON_ID = 282
MATCHES_FILE = RAW_DIR / "matches" / f"{COMPETITION_ID}_{SEASON_ID}.json"
TEAM = "England"
FOLDERS = ("events", "lineups", "three-sixty")
XT_URL = "https://karun.in/blog/data/open_xt_12x8_v1.json"
XT_FILE = RAW_DIR / "xt" / "open_xt_12x8_v1.json"


def england_match_ids(matches_file: Path = MATCHES_FILE, team: str = TEAM) -> list[int]:
    matches = json.loads(matches_file.read_text(encoding="utf-8"))
    return sorted(
        m["match_id"]
        for m in matches
        if team in (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"])
    )


def all_match_ids(matches_file: Path = MATCHES_FILE) -> list[int]:
    matches = json.loads(matches_file.read_text(encoding="utf-8"))
    return sorted(m["match_id"] for m in matches)


def download(url: str, destination: Path) -> bool:
    if destination.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read()
    except (OSError, HTTPException) as error:
        raise SystemExit(f"Download failed for {destination.relative_to(RAW_DIR)}: {error} ({url})") from error
    partial = destination.with_name(f"{destination.name}.part")
    partial.write_bytes(content)
    partial.replace(destination)
    return True


def main() -> None:
    download(f"{BASE_URL}/matches/{COMPETITION_ID}/{SEASON_ID}.json", MATCHES_FILE)
    for match_id in all_match_ids():
        for folder in FOLDERS:
            destination = RAW_DIR / folder / f"{match_id}.json"
            fetched = download(f"{BASE_URL}/{folder}/{match_id}.json", destination)
            print(f"{'downloaded' if fetched else 'exists    '} {folder}/{match_id}.json")
    fetched = download(XT_URL, XT_FILE)
    print(f"{'downloaded' if fetched else 'exists    '} xt/{XT_FILE.name}")


if __name__ == "__main__":
    main()
