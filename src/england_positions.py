import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TEAM = "England"
MAX_PERIOD = 4
NON_ACTION_TYPES = (
    "Starting XI",
    "Tactical Shift",
    "Substitution",
    "Half Start",
    "Half End",
    "Player On",
    "Player Off",
    "Injury Stoppage",
    "Referee Ball-Drop",
)

POSITION_ABBREVIATIONS = {
    "Goalkeeper": "GK",
    "Right Back": "RB",
    "Right Center Back": "RCB",
    "Center Back": "CB",
    "Left Center Back": "LCB",
    "Left Back": "LB",
    "Right Wing Back": "RWB",
    "Left Wing Back": "LWB",
    "Right Defensive Midfield": "RDM",
    "Center Defensive Midfield": "CDM",
    "Left Defensive Midfield": "LDM",
    "Right Midfield": "RM",
    "Right Center Midfield": "RCM",
    "Center Midfield": "CM",
    "Left Center Midfield": "LCM",
    "Left Midfield": "LM",
    "Right Wing": "RW",
    "Right Attacking Midfield": "RAM",
    "Center Attacking Midfield": "CAM",
    "Left Attacking Midfield": "LAM",
    "Left Wing": "LW",
    "Right Center Forward": "RCF",
    "Striker": "ST",
    "Center Forward": "CF",
    "Left Center Forward": "LCF",
    "Secondary Striker": "SS",
}


IN_POSSESSION_TYPES = ("Pass", "Ball Receipt*")
DEFENSIVE_TYPES = (
    "Pressure",
    "Duel",
    "Block",
    "Clearance",
    "Interception",
    "Ball Recovery",
    "Foul Committed",
    "Dribbled Past",
    "50/50",
    "Goal Keeper",
    "Shield",
)


def load_events(match_id: int, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    raw = json.loads((raw_dir / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    rows = []
    for event in raw:
        location = event.get("location")
        hours, minutes, seconds = event["timestamp"].split(":")
        rows.append(
            {
                "match_id": match_id,
                "index": event["index"],
                "period": event["period"],
                "seconds": int(hours) * 3600 + int(minutes) * 60 + float(seconds),
                "type": event["type"]["name"],
                "team": event["team"]["name"],
                "possession_team": event["possession_team"]["name"],
                "player": event.get("player", {}).get("name"),
                "position": event.get("position", {}).get("name"),
                "x": location[0] if location else None,
                "y": location[1] if location else None,
                "formation": event.get("tactics", {}).get("formation"),
            }
        )
    return pd.DataFrame(rows).sort_values("index").reset_index(drop=True)


def opponent_name(events: pd.DataFrame, team: str = TEAM) -> str:
    return events.loc[events["team"] != team, "team"].iloc[0]


def tag_actions(events: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    active = events["formation"].where(events["team"] == team).ffill().astype("Int64").astype(str)
    in_play = events[events["period"] <= MAX_PERIOD].assign(active_formation=active)
    next_seconds = in_play.groupby("period")["seconds"].shift(-1)
    in_play["duration"] = (next_seconds - in_play["seconds"]).fillna(0)
    in_play["opponent"] = opponent_name(events, team)
    in_play["phase"] = in_play["possession_team"].eq(team).map({True: "in", False: "out"})
    return in_play


def formation_minutes(tagged: pd.DataFrame) -> pd.Series:
    return tagged.groupby("active_formation")["duration"].sum() / 60


def actions_of(tagged: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    selected = tagged[
        (tagged["team"] == team)
        & ~tagged["type"].isin(NON_ACTION_TYPES)
        & tagged["player"].notna()
        & tagged["position"].notna()
        & tagged["x"].notna()
    ]
    return selected.assign(slot=selected["position"].map(POSITION_ABBREVIATIONS))


@lru_cache(maxsize=None)
def display_names(team: str = TEAM, raw_dir: Path = RAW_DIR) -> dict[str, str]:
    names: dict[str, str] = {}
    for path in sorted((raw_dir / "lineups").glob("*.json")):
        for side in json.loads(path.read_text(encoding="utf-8")):
            if side["team_name"] != team:
                continue
            for player in side["lineup"]:
                names[player["player_name"]] = (player["player_nickname"] or player["player_name"]).split()[-1]
    return names


def formation_label(formation: str | None) -> str | None:
    return "-".join(formation) if formation else formation


def surname(full_name: str) -> str:
    return display_names().get(full_name, full_name.split()[-1])


def minutes_played(tagged: pd.DataFrame, formation: str | None = None, opponents: list[str] | None = None) -> float:
    subset = tagged
    if formation is not None:
        subset = subset[subset["active_formation"] == formation]
    if opponents is not None:
        subset = subset[subset["opponent"].isin(opponents)]
    return subset["duration"].sum() / 60


def phase_actions(actions: pd.DataFrame, phase: str) -> pd.DataFrame:
    selected = actions[actions["phase"] == phase]
    if phase == "in":
        return selected[selected["type"].isin(IN_POSSESSION_TYPES)]
    return selected[selected["type"].isin(DEFENSIVE_TYPES)]


def slot_positions(actions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for slot, group in actions.groupby("slot"):
        by_player = group["player"].value_counts()
        rows.append(
            {
                "slot": slot,
                "x": group["x"].mean(),
                "y": group["y"].mean(),
                "n": len(group),
                "main_player": surname(by_player.index[0]),
                "label": surname(by_player.index[0]),
            }
        )
    return pd.DataFrame(rows)


def player_positions(actions: pd.DataFrame) -> pd.DataFrame:
    grouped = actions.groupby(["player", "slot"], as_index=False).agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size"))
    grouped["label"] = grouped["player"].map(surname)
    return grouped
