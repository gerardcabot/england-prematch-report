import json
from pathlib import Path

import pandas as pd

from download_data import MATCHES_FILE, england_match_ids
from england_positions import MAX_PERIOD, RAW_DIR, TEAM, formation_label, surname

PROCESSED_DIR = RAW_DIR.parent / "processed"
REGULATION_END = {1: 45.0, 2: 90.0, 3: 105.0, 4: 120.0}
REGULATION_LENGTH = {1: 45.0, 2: 45.0, 3: 15.0, 4: 15.0}
STOPPAGE_WIDTH = 3.0


def match_info(match_id: int, matches_file: Path = MATCHES_FILE, team: str = TEAM) -> dict[str, str]:
    for match in json.loads(matches_file.read_text(encoding="utf-8")):
        if match["match_id"] != match_id:
            continue
        home = match["home_team"]["home_team_name"]
        away = match["away_team"]["away_team_name"]
        return {
            "match_id": match_id,
            "match_date": match["match_date"],
            "opponent": away if home == team else home,
            "stage": match["competition_stage"]["name"],
        }
    raise KeyError(match_id)


def load_raw_events(match_id: int, raw_dir: Path = RAW_DIR) -> list[dict]:
    raw = json.loads((raw_dir / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    return sorted(raw, key=lambda event: event["index"])


def clock_minutes(event: dict) -> float:
    return event["minute"] + event["second"] / 60


def period_bounds(raw: list[dict], team: str = TEAM) -> pd.DataFrame:
    rows = []
    elapsed = 0.0
    for period in range(1, MAX_PERIOD + 1):
        starts = [clock_minutes(e) for e in raw if e["type"]["name"] == "Half Start" and e["period"] == period and e["team"]["name"] == team]
        ends = [clock_minutes(e) for e in raw if e["type"]["name"] == "Half End" and e["period"] == period and e["team"]["name"] == team]
        if not starts or not ends:
            continue
        length = ends[0] - starts[0]
        rows.append(
            {
                "period": period,
                "clock_start": starts[0],
                "clock_end": ends[0],
                "start_min": elapsed,
                "end_min": elapsed + length,
            }
        )
        elapsed += length
    return pd.DataFrame(rows)


def to_match_minute(bounds: pd.DataFrame, period: int, clock: float) -> float:
    row = bounds[bounds["period"] == period].iloc[0]
    return row["start_min"] + clock - row["clock_start"]


def tv_period_start(period: int) -> float:
    return sum(REGULATION_LENGTH[p] + STOPPAGE_WIDTH for p in range(1, period))


def tv_axis_x(period: int, clock: float, period_end_clock: float) -> float:
    regulation_end = REGULATION_END[period]
    start = tv_period_start(period)
    if clock <= regulation_end or period_end_clock <= regulation_end:
        return start + REGULATION_LENGTH[period] - (regulation_end - min(clock, regulation_end))
    share = min((clock - regulation_end) / (period_end_clock - regulation_end), 1.0)
    return start + REGULATION_LENGTH[period] + share * STOPPAGE_WIDTH


def tv_label(period: int, clock: float) -> str:
    regulation_end = REGULATION_END[period]
    whole = int(clock)
    if clock >= regulation_end:
        return f"{int(regulation_end)}+{whole - int(regulation_end) + 1}'"
    return f"{whole + 1}'"


def _tv_x_for_rows(bounds: pd.DataFrame, periods: pd.Series, clocks: pd.Series) -> list[float]:
    ends = bounds.set_index("period")["clock_end"]
    return [round(tv_axis_x(int(p), float(c), float(ends[p])), 3) for p, c in zip(periods, clocks)]


def goal_events(raw: list[dict], team: str = TEAM) -> list[dict]:
    goals = []
    for event in raw:
        if event["period"] > MAX_PERIOD:
            continue
        kind = event["type"]["name"]
        scored_for_team = None
        if kind == "Shot" and event["shot"]["outcome"]["name"] == "Goal":
            scored_for_team = event["team"]["name"]
        elif kind == "Own Goal For":
            scored_for_team = event["team"]["name"]
        if scored_for_team is None:
            continue
        goals.append(
            {
                "index": event["index"],
                "period": event["period"],
                "clock": clock_minutes(event),
                "owner": "england" if scored_for_team == team else "opponent",
            }
        )
    return goals


def state_of(goal_diff: int) -> str:
    if goal_diff < 0:
        return "losing"
    if goal_diff > 0:
        return "winning"
    return "drawing"


def goal_diff_before(goals: list[dict], index: int) -> int:
    return sum(1 if g["owner"] == "england" else -1 for g in goals if g["index"] < index)


def match_segments(match_id: int) -> pd.DataFrame:
    raw = load_raw_events(match_id)
    info = match_info(match_id)
    bounds = period_bounds(raw)
    goals = goal_events(raw)
    rows = []
    diff = 0
    for bound in bounds.itertuples():
        period_goals = [g for g in goals if g["period"] == bound.period]
        segment_start, clock_start = bound.start_min, bound.clock_start
        for goal in period_goals:
            goal_min = to_match_minute(bounds, bound.period, goal["clock"])
            if goal_min > segment_start:
                rows.append(_segment_row(info, bound.period, segment_start, goal_min, clock_start, goal["clock"], diff))
            segment_start, clock_start = goal_min, goal["clock"]
            diff += 1 if goal["owner"] == "england" else -1
        if bound.end_min > segment_start:
            rows.append(_segment_row(info, bound.period, segment_start, bound.end_min, clock_start, bound.clock_end, diff))
    frame = pd.DataFrame(rows)
    frame["tv_start"] = _tv_x_for_rows(bounds, frame["period"], frame["clock_start"])
    frame["tv_end"] = _tv_x_for_rows(bounds, frame["period"], frame["clock_end"])
    return frame


def _segment_row(
    info: dict[str, str], period: int, start: float, end: float, clock_start: float, clock_end: float, diff: int
) -> dict:
    return {
        "match_id": info["match_id"],
        "match_date": info["match_date"],
        "opponent": info["opponent"],
        "stage": info["stage"],
        "period": period,
        "start_min": round(start, 3),
        "end_min": round(end, 3),
        "clock_start": round(clock_start, 3),
        "clock_end": round(clock_end, 3),
        "england_goal_diff": diff,
        "state": state_of(diff),
    }


def match_changes(match_id: int, team: str = TEAM) -> pd.DataFrame:
    raw = load_raw_events(match_id)
    info = match_info(match_id)
    bounds = period_bounds(raw)
    goals = goal_events(raw)
    rows = []
    active_formation: str | None = None
    for event in raw:
        if event["team"]["name"] != team or event["period"] > MAX_PERIOD:
            continue
        kind = event["type"]["name"]
        if kind == "Starting XI":
            active_formation = str(event["tactics"]["formation"])
            continue
        if kind not in ("Substitution", "Tactical Shift"):
            continue
        clock = clock_minutes(event)
        row = {
            "match_id": info["match_id"],
            "match_date": info["match_date"],
            "opponent": info["opponent"],
            "stage": info["stage"],
            "minute": round(to_match_minute(bounds, event["period"], clock), 3),
            "clock_minute": round(clock, 3),
            "period": event["period"],
            "player_off": None,
            "player_on": None,
            "reason": None,
            "formation_before": active_formation,
            "england_goal_diff": goal_diff_before(goals, event["index"]),
            "tv_x": round(tv_axis_x(event["period"], clock, bounds.set_index("period").loc[event["period"], "clock_end"]), 3),
            "tv_label": tv_label(event["period"], clock),
        }
        if kind == "Substitution":
            row["kind"] = "substitution"
            row["player_off"] = surname(event["player"]["name"])
            row["player_on"] = surname(event["substitution"]["replacement"]["name"])
            row["reason"] = event["substitution"]["outcome"]["name"]
            row["formation_after"] = active_formation
        else:
            new_formation = str(event["tactics"]["formation"])
            row["kind"] = "formation_change" if new_formation != active_formation else "tactical_shift_same_formation"
            row["formation_after"] = new_formation
            active_formation = new_formation
        rows.append(row)
    return pd.DataFrame(rows)


def build_segments(match_ids: list[int] | None = None) -> pd.DataFrame:
    ids = match_ids if match_ids is not None else england_match_ids()
    frame = pd.concat([match_segments(m) for m in ids], ignore_index=True)
    return frame.sort_values(["match_date", "start_min"]).reset_index(drop=True)


def build_changes(match_ids: list[int] | None = None) -> pd.DataFrame:
    ids = match_ids if match_ids is not None else england_match_ids()
    frame = pd.concat([match_changes(m) for m in ids], ignore_index=True)
    columns = [
        "match_id", "match_date", "opponent", "stage", "minute", "clock_minute", "period", "kind",
        "player_off", "player_on", "reason", "formation_before", "formation_after", "england_goal_diff",
        "tv_x", "tv_label",
    ]
    frame["formation_before"] = frame["formation_before"].map(formation_label)
    frame["formation_after"] = frame["formation_after"].map(formation_label)
    return frame[columns].sort_values(["match_date", "minute"], kind="stable").reset_index(drop=True)


def build_periods(match_ids: list[int] | None = None) -> pd.DataFrame:
    ids = match_ids if match_ids is not None else england_match_ids()
    frames = []
    for match_id in ids:
        info = match_info(match_id)
        bounds = period_bounds(load_raw_events(match_id))
        bounds["tv_start"] = _tv_x_for_rows(bounds, bounds["period"], bounds["clock_start"])
        bounds["tv_end"] = _tv_x_for_rows(bounds, bounds["period"], bounds["clock_end"])
        bounds = bounds.round(3)
        for key in ("stage", "opponent", "match_date", "match_id"):
            bounds.insert(0, key, info[key])
        frames.append(bounds)
    frame = pd.concat(frames, ignore_index=True)
    return frame.sort_values(["match_date", "period"]).reset_index(drop=True)


def export(out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    segments, changes, periods = build_segments(), build_changes(), build_periods()
    segments.to_csv(out_dir / "timeline_segments.csv", index=False)
    changes.to_csv(out_dir / "timeline_changes.csv", index=False)
    periods.to_csv(out_dir / "timeline_periods.csv", index=False)
    return segments, changes, periods


if __name__ == "__main__":
    export()
