from collections import defaultdict
from pathlib import Path

import pandas as pd

from build_up import (
    PROCESSED_DIR,
    is_counted_location,
    is_long_wyscout,
    load_match,
    match_teams,
    split_possessions,
)
from download_data import all_match_ids
from england_positions import MAX_PERIOD

PITCH_LENGTH = 120.0
OWN_60_PCT_X = 0.6 * PITCH_LENGTH
HALFWAY_X = PITCH_LENGTH / 2
SUCCESS_PREFIXES = ("Won", "Success")
SET_PIECE_PATTERNS = ("From Corner", "From Free Kick")
COUNTER_PATTERN = "From Counter"
PENALTY = "Penalty"
PRESSING_PERIODS = (1, 2)
BUILD_UPS_FILE = PROCESSED_DIR / "build_up_possessions.csv"
PROFILES_FILE = PROCESSED_DIR / "team_style_profiles.csv"

METRIC_LABELS = {
    "possession_share": "Possession share (% of passes)",
    "long_pass_share": "Long passes (% of passes, Wyscout)",
    "build_up_long_first_pass": "Build-ups: first pass long (%)",
    "build_up_reach_final": "Build-ups reaching final third (%)",
    "ppda": "PPDA",
    "pressures_opp_half_share": "Pressures in opponent half (%)",
    "avg_x_defensive_actions": "Avg x of defensive actions (0-120)",
    "counterpress_share": "Counterpress (% of pressures)",
    "counter_shot_share": "Shots from counters (% of shots)",
    "xg_per_match": "xG per match (non-pen)",
    "xg_per_possession": "xG per possession (non-pen)",
    "cross_shot_share": "Shots after a cross (%)",
    "set_piece_xg_share": "Set-piece xG (% of xG)",
    "xg_against_per_match": "xG against per match (non-pen)",
    "xg_against_per_opp_possession": "xG against per opp. possession (non-pen)",
}


def formation_label(code: int) -> str:
    return "-".join(str(code))


def elapsed_minutes(events: list[dict]) -> dict[int, tuple[float, float]]:
    spans: dict[int, tuple[float, float]] = {}
    offset = 0.0
    for period in range(1, MAX_PERIOD + 1):
        start = next((e for e in events if e["type"]["name"] == "Half Start" and e["period"] == period), None)
        end = next((e for e in events if e["type"]["name"] == "Half End" and e["period"] == period), None)
        if start is None or end is None:
            continue
        start_clock = start["minute"] + start["second"] / 60
        end_clock = end["minute"] + end["second"] / 60
        spans[period] = (start_clock, offset)
        offset += end_clock - start_clock
    spans[0] = (0.0, offset)
    return spans


def elapsed_at(event: dict, spans: dict[int, tuple[float, float]]) -> float:
    start_clock, offset = spans[event["period"]]
    return offset + (event["minute"] + event["second"] / 60) - start_clock


def formation_minutes(events: list[dict]) -> dict[str, dict[str, float]]:
    spans = elapsed_minutes(events)
    total = spans[0][1]
    per_team: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for e in events:
        kind = e["type"]["name"]
        if kind in ("Starting XI", "Tactical Shift"):
            moment = 0.0 if kind == "Starting XI" else elapsed_at(e, spans)
            per_team[e["team"]["name"]].append((moment, formation_label(e["tactics"]["formation"])))
    result: dict[str, dict[str, float]] = {}
    for team, changes in per_team.items():
        changes.sort(key=lambda c: c[0])
        minutes: dict[str, float] = defaultdict(float)
        for i, (moment, label) in enumerate(changes):
            until = changes[i + 1][0] if i + 1 < len(changes) else total
            minutes[label] += until - moment
        result[team] = dict(minutes)
    return result


def is_successful(details: dict) -> bool:
    return str(details.get("outcome", {}).get("name", "")).startswith(SUCCESS_PREFIXES)


def is_defensive_action(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Foul Committed":
        return not event.get("foul_committed", {}).get("offensive", False)
    if kind == "Interception":
        return is_successful(event["interception"])
    if kind == "Duel" and event["duel"]["type"]["name"] == "Tackle":
        return is_successful(event["duel"])
    return False


def shot_is_non_penalty(event: dict) -> bool:
    return event["type"]["name"] == "Shot" and event["shot"]["type"]["name"] != PENALTY


def cross_key_passes(events: list[dict]) -> set[str]:
    return {e["id"] for e in events if e["type"]["name"] == "Pass" and e["pass"].get("cross")}


def match_counts(match_id: int, teams: tuple[str, str]) -> dict[str, dict[str, float]]:
    events = load_match(match_id)
    crosses = cross_key_passes(events)
    counts: dict[str, dict[str, float]] = {team: defaultdict(float) for team in teams}
    for team in teams:
        opponent = teams[1] if team == teams[0] else teams[0]
        c = counts[team]
        c["matches"] = 1
        for e in events:
            kind = e["type"]["name"]
            owner = e["team"]["name"]
            pressing_period = e["period"] in PRESSING_PERIODS
            if owner == team:
                if kind == "Pass":
                    c["passes"] += 1
                    c["long_passes"] += is_long_wyscout(e["pass"]["length"], e["pass"].get("height", {}).get("name", ""))
                if pressing_period and is_defensive_action(e):
                    c["def_actions"] += 1
                    c["def_x_sum"] += e["location"][0]
                    c["def_actions_in_zone"] += e["location"][0] >= PITCH_LENGTH - OWN_60_PCT_X
                if pressing_period and kind == "Pressure":
                    c["pressures"] += 1
                    c["pressures_opp_half"] += e["location"][0] >= HALFWAY_X
                    c["counterpresses"] += bool(e.get("counterpress"))
                if shot_is_non_penalty(e):
                    xg = e["shot"].get("statsbomb_xg", 0.0)
                    c["shots"] += 1
                    c["xg"] += xg
                    c["counter_shots"] += e["play_pattern"]["name"] == COUNTER_PATTERN
                    c["cross_shots"] += e["shot"].get("key_pass_id") in crosses
                    if e["play_pattern"]["name"] in SET_PIECE_PATTERNS:
                        c["set_piece_xg"] += xg
            elif owner == opponent:
                if pressing_period and kind == "Pass" and e["location"][0] <= OWN_60_PCT_X:
                    c["opp_passes_in_zone"] += 1
                if kind == "Pass":
                    c["opp_passes"] += 1
                if shot_is_non_penalty(e):
                    c["xg_against"] += e["shot"].get("statsbomb_xg", 0.0)
        for _, chain in split_possessions(events):
            possession_team = chain[0]["possession_team"]["name"]
            if any(e["team"]["name"] == possession_team and is_counted_location(e) for e in chain):
                c["possessions" if possession_team == team else "opp_possessions"] += 1
    return counts


def formation_summary(match_ids: list[int]) -> pd.DataFrame:
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for match_id in match_ids:
        for team, minutes in formation_minutes(load_match(match_id)).items():
            for label, value in minutes.items():
                totals[team][label] += value
    rows = []
    for team, minutes in totals.items():
        total = sum(minutes.values())
        ordered = sorted(minutes.items(), key=lambda kv: -kv[1])
        rows.append(
            {
                "team": team,
                "main_formation": ordered[0][0],
                "main_formation_pct": ordered[0][1] / total * 100,
                "formations": "; ".join(f"{label} {value:.0f} min" for label, value in ordered),
            }
        )
    return pd.DataFrame(rows).set_index("team")


def build_up_metrics(path: Path = BUILD_UPS_FILE) -> pd.DataFrame:
    data = pd.read_csv(path)
    with_pass = data[data["first_pass_class"].isin(("short", "long"))]
    return pd.DataFrame(
        {
            "build_up_long_first_pass": with_pass.groupby("team")["first_pass_long"].mean() * 100,
            "build_up_reach_final": data.groupby("team")["reached_final_third"].mean() * 100,
            "build_ups": data.groupby("team").size(),
        }
    )


def style_profiles() -> pd.DataFrame:
    ids = all_match_ids()
    teams = match_teams()
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for match_id in ids:
        for team, counts in match_counts(match_id, teams[match_id]).items():
            for key, value in counts.items():
                totals[team][key] += value
    raw = pd.DataFrame(totals).T.fillna(0.0)
    all_passes = raw["passes"] + raw["opp_passes"]
    metrics = pd.DataFrame(
        {
            "matches": raw["matches"],
            "possession_share": raw["passes"] / all_passes * 100,
            "long_pass_share": raw["long_passes"] / raw["passes"] * 100,
            "ppda": raw["opp_passes_in_zone"] / raw["def_actions_in_zone"],
            "pressures_opp_half_share": raw["pressures_opp_half"] / raw["pressures"] * 100,
            "avg_x_defensive_actions": raw["def_x_sum"] / raw["def_actions"],
            "counterpress_share": raw["counterpresses"] / raw["pressures"] * 100,
            "counter_shot_share": raw["counter_shots"] / raw["shots"] * 100,
            "xg_per_match": raw["xg"] / raw["matches"],
            "xg_per_possession": raw["xg"] / raw["possessions"],
            "cross_shot_share": raw["cross_shots"] / raw["shots"] * 100,
            "set_piece_xg_share": raw["set_piece_xg"] / raw["xg"] * 100,
            "xg_against_per_match": raw["xg_against"] / raw["matches"],
            "xg_against_per_opp_possession": raw["xg_against"] / raw["opp_possessions"],
        }
    )
    metrics = metrics.join(build_up_metrics()).join(formation_summary(ids))
    metrics.index.name = "team"
    return metrics


def add_ranks(profiles: pd.DataFrame) -> pd.DataFrame:
    ranks = profiles[list(METRIC_LABELS)].rank(ascending=False, method="min").astype(int).add_prefix("rank_")
    return profiles.join(ranks)


def main() -> None:
    profiles = add_ranks(style_profiles())
    PROFILES_FILE.parent.mkdir(parents=True, exist_ok=True)
    profiles.reset_index().to_csv(PROFILES_FILE, index=False)


if __name__ == "__main__":
    main()
