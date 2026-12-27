from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mplsoccer import Pitch

import defensive_block as db
from attacking_transition import OTHER_PLAY_PATTERN, RECOVERIES_FILE, is_in_play_start, match_labels, match_parts
from attacking_transition_extras import on_pitch_at, pitch_states
from build_up import (
    METRES_PER_YARD,
    PROCESSED_DIR,
    is_long_wyscout,
    is_progressive,
    lane_of,
    load_match,
    match_teams,
    stage_of,
    third_of,
    timestamp_seconds,
)
from download_data import all_match_ids
from england_positions import TEAM
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    FORWARD_ANGLE,
    PASS_BAND_EDGES,
    PASS_BANDS,
    REGULAR_PERIODS,
    add_reference,
    band_of,
    is_restart_pass,
    state_minutes,
)
from team_style import OWN_60_PCT_X, PITCH_LENGTH, PROFILES_FILE, is_defensive_action

SUMMARY_FILE = PROCESSED_DIR / "defensive_pressing_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "defensive_pressing_consistency.csv"
PLAYERS_FILE = PROCESSED_DIR / "defensive_pressing_players.csv"
PRESSURES_FILE = PROCESSED_DIR / "defensive_pressing_england_pressures.csv"
AGGRESSION_CHART = db.CHECKS_DIR / "defensive_pressing_aggression_thirds.png"
MAP_CHART = db.CHECKS_DIR / "defensive_pressing_england_pressure_map.png"
SCATTER_CHART = db.CHECKS_DIR / "defensive_pressing_aggression_regain_scatter.png"

AGGRESSION_SECONDS = 2.0
REGAIN_SECONDS = 5.0
BURST_GAP_SECONDS = 5.0
MIN_PLAYER_MINUTES = 90.0
THIRDS = ("high", "middle", "low")
OWN_VIEW_THIRD = {"final": "high", "middle": "middle", "own": "low"}
LANES = ("left", "centre", "right")
LINES = ("defence", "midfield", "attack")
AGGRESSION_VARIANTS = ("pressed", "pressed_related_only", "pressed_ball_window", "pressed_no_running")
RELEASE_TYPES = frozenset({"Pass", "Shot", "Clearance", "Miscontrol", "Dispossessed"})
ON_BALL_TYPES = frozenset({"Pass", "Shot", "Ball Receipt*", "Carry", "Clearance", "Dribble", "Miscontrol"})
PASS_OUTCOMES = ("completion", "forward", "progressive_completed", "long")


def view_third(x: float) -> str:
    return OWN_VIEW_THIRD[third_of(x)]


def line_of(position: str | None) -> str | None:
    if position is None:
        return None
    if "Goalkeeper" in position:
        return "goalkeeper"
    if "Back" in position:
        return "defence"
    if "Midfield" in position:
        return "midfield"
    return "attack"


def role_of(position: str | None) -> str | None:
    if position is None:
        return None
    if "Goalkeeper" in position:
        return "goalkeeper"
    if "Center Back" in position:
        return "centre back"
    if "Back" in position:
        return "full or wing back"
    if "Attacking Midfield" in position:
        return "attacking midfield"
    if position in ("Left Midfield", "Right Midfield") or position.endswith("Wing"):
        return "winger or wide midfield"
    if "Midfield" in position:
        return "defensive or central midfield"
    return "forward"


def is_challenge(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Foul Committed":
        return not db.is_offensive_foul(event)
    return kind == "Pressure" or db.is_tackle(event)


def release_time(events: list[dict], position: int, receiver: int, team: str) -> float:
    receipt = events[position]
    for later in events[position + 1 :]:
        if later["period"] != receipt["period"] or later["possession"] != receipt["possession"]:
            return timestamp_seconds(later) if later["period"] == receipt["period"] else np.inf
        if later["team"]["name"] != team or later["type"]["name"] not in ON_BALL_TYPES | RELEASE_TYPES:
            continue
        if later.get("player", {}).get("id") != receiver or later["type"]["name"] in RELEASE_TYPES:
            return timestamp_seconds(later)
    return np.inf


def aimed_players(action: dict, by_id: dict[str, dict]) -> set[int]:
    related = (by_id[i] for i in action.get("related_events", []) if i in by_id)
    return {r["player"]["id"] for r in related if r["team"]["name"] != action["team"]["name"] and "player" in r}


def receipt_flags(
    events: list[dict], position: int, challenges: dict[tuple[str, int], list[dict]], by_id: dict[str, dict], defending: str
) -> dict[str, bool]:
    receipt = events[position]
    start = timestamp_seconds(receipt)
    receiver = receipt["player"]["id"]
    release = release_time(events, position, receiver, receipt["team"]["name"])
    flags = dict.fromkeys(AGGRESSION_VARIANTS, False)
    for action in challenges.get((defending, receipt["period"]), []):
        begin = timestamp_seconds(action)
        running = (
            action["type"]["name"] == "Pressure" and begin < start and begin + action.get("duration", 0.0) >= start
        )
        arriving = start <= begin <= start + AGGRESSION_SECONDS
        if not (running or arriving):
            continue
        targets = aimed_players(action, by_id)
        related = receiver in targets
        holding = begin <= release
        aimed = related or (not targets and holding)
        flags["pressed"] |= aimed
        flags["pressed_related_only"] |= related
        flags["pressed_ball_window"] |= holding
        flags["pressed_no_running"] |= aimed and arriving
    return flags


def regain_flags(events: list[dict], teams: tuple[str, str]) -> dict[str, list[dict]]:
    parts = match_parts(events)
    regains: dict[str, list[dict]] = {team: [] for team in teams}
    for position in range(1, len(parts)):
        part, previous = parts[position], parts[position - 1]
        team = part["owner"]
        if previous["owner"] == team or part["play_pattern"] in (OTHER_PLAY_PATTERN, "From Kick Off"):
            continue
        in_play = is_in_play_start(part)
        won_at = part["first_owner"] if in_play else previous["ordered"][-1]
        regains[team].append({"period": part["period"], "time": timestamp_seconds(won_at), "in_play": in_play})
    return regains


def regained(pressure: dict, regains: list[dict], in_play_only: bool) -> bool:
    start = timestamp_seconds(pressure)
    return any(
        r["period"] == pressure["period"]
        and (r["in_play"] or not in_play_only)
        and start <= r["time"] <= start + REGAIN_SECONDS
        for r in regains
    )


def pass_fields(event: dict) -> dict:
    details = event["pass"]
    complete = "outcome" not in details
    return {
        "pressed": bool(event.get("under_pressure")),
        "completion": float(complete),
        "forward": float(abs(details["angle"]) <= FORWARD_ANGLE),
        "progressive_completed": float(complete and is_progressive(event["location"], details["end_location"])),
        "long": float(is_long_wyscout(details["length"], details.get("height", {}).get("name", ""))),
    }


def a2_pass_rows(events: list[dict], keys) -> list[dict]:
    parts = match_parts(events)
    rows = []
    for position, part in enumerate(parts):
        if part["play_pattern"] in db.SET_PIECE_PATTERNS | {OTHER_PLAY_PATTERN}:
            continue
        if third_of(part["first_counted"]["location"][0]) != "own":
            continue
        following = parts[position + 1] if position + 1 < len(parts) else None
        defending = keys.opponent_of[part["owner"]]
        passes = sum(1 for e in part["owner_events"] if e["type"]["name"] == "Pass")
        rows.append(
            {
                **keys(defending, part["ordered"][0]),
                "band": band_of(passes, PASS_BAND_EDGES, PASS_BANDS),
                "opposed": db.first_action(part, following, defending, db.is_main_action) is not None,
            }
        )
    return rows


class MatchKeys:
    def __init__(self, match_id: int, events: list[dict], teams: tuple[str, str], stage: str) -> None:
        home, away = teams
        self.match_id = match_id
        self.stage = stage
        self.opponent_of = {home: away, away: home}
        self.goals = {team: goal_events(events, team) for team in self.opponent_of}

    def __call__(self, team: str, event: dict) -> dict:
        return {
            "match_id": self.match_id,
            "team": team,
            "opponent": self.opponent_of[team],
            "stage": self.stage,
            "period": event["period"],
            "game_state": state_of(goal_diff_before(self.goals[team], event["index"])),
        }


def build_tables() -> dict[str, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    rows: dict[str, list[dict]] = {
        name: [] for name in ("receipts", "pressures", "passes", "ppda", "a2", "minutes", "players")
    }
    for match_id in all_match_ids():
        events = load_match(match_id)
        keys = MatchKeys(match_id, events, teams[match_id], stages[match_id])
        by_id = {e["id"]: e for e in events}
        challenges: dict[tuple[str, int], list[dict]] = {}
        for event in events:
            if is_challenge(event):
                challenges.setdefault((event["team"]["name"], event["period"]), []).append(event)
        regains = regain_flags(events, teams[match_id])
        pitch = {team: pitch_states(events, team) for team in keys.opponent_of}
        for position, event in enumerate(events):
            if "team" not in event:
                continue
            acting = event["team"]["name"]
            other = keys.opponent_of[acting]
            kind = event["type"]["name"]
            if is_defensive_action(event) and event["location"][0] >= PITCH_LENGTH - OWN_60_PCT_X:
                rows["ppda"].append({**keys(acting, event), "actions": 1, "passes": 0})
            if kind == "Pass" and event["location"][0] <= OWN_60_PCT_X:
                rows["ppda"].append({**keys(other, event), "actions": 0, "passes": 1})
            if kind == "Ball Receipt*" and "outcome" not in event.get("ball_receipt", {}):
                x, y = event["location"][:2]
                rows["receipts"].append(
                    {
                        **keys(other, event),
                        "set_piece": db.is_set_piece_against(event, other),
                        "third": view_third(PITCH_LENGTH - x),
                        "lane": lane_of(80.0 - y),
                        "line": line_of(event.get("position", {}).get("name")),
                        **receipt_flags(events, position, challenges, by_id, other),
                    }
                )
            if kind == "Pass" and not is_restart_pass(event) and not db.is_set_piece_against(event, other):
                x, y = event["location"][:2]
                rows["passes"].append(
                    {
                        **keys(other, event),
                        "third": view_third(PITCH_LENGTH - x),
                        "lane": lane_of(80.0 - y),
                        **pass_fields(event),
                    }
                )
            if kind == "Pressure" and event["possession_team"]["name"] != acting:
                states, names, _ = pitch[acting]
                x, y = event["location"][:2]
                rows["pressures"].append(
                    {
                        **keys(acting, event),
                        "set_piece": db.is_set_piece_against(event, acting),
                        "event_id": event["id"],
                        "index": event["index"],
                        "possession": event["possession"],
                        "time": timestamp_seconds(event),
                        "player": event["player"]["name"],
                        "x": x,
                        "y": y,
                        "third": view_third(x),
                        "regain": regained(event, regains[acting], True),
                        "regain_restarts": regained(event, regains[acting], False),
                        "on_pitch": "|".join(names[i] for i in on_pitch_at(states, event["index"])),
                    }
                )
        rows["a2"].extend(a2_pass_rows(events, keys))
        for team, (_, names, seconds) in pitch.items():
            positions = {
                names[i]: Counter(
                    e["position"]["name"]
                    for e in events
                    if e.get("player", {}).get("id") == i and "position" in e
                )
                for i in seconds
            }
            for player_id, value in seconds.items():
                name = names[player_id]
                rows["players"].append(
                    {"team": team, "player": name, "minutes": value / 60, "positions": positions[name]}
                )
        for team in keys.opponent_of:
            for row in state_minutes(events, keys.goals[team]):
                rows["minutes"].append({"match_id": match_id, "team": team, "stage": keys.stage, **row})
    return {name: pd.DataFrame(value) for name, value in rows.items()}


def rate(series: pd.Series) -> tuple[float, int]:
    return (float(series.astype(float).mean()) if len(series) else np.nan, len(series))


def aggression_metrics(receipts: pd.DataFrame) -> dict[str, tuple[float, int]]:
    main = receipts[~receipts["set_piece"]]
    out: dict[str, tuple[float, int]] = {}
    groups = [("", main)]
    for column, values in (("third", THIRDS), ("lane", LANES), ("line", LINES)):
        prefix = "" if column == "third" else f"{column}_"
        groups += [(f"_{prefix}{value}", main[main[column] == value]) for value in values]
    for variant in AGGRESSION_VARIANTS:
        suffix = variant.removeprefix("pressed")
        suffix = f"_{suffix}" if suffix else ""
        for name, data in groups:
            out[f"aggression{name}{suffix}"] = rate(data[variant])
    out["aggression__with_set_pieces"] = rate(receipts["pressed"])
    return out


def bursts(pressures: pd.DataFrame) -> pd.DataFrame:
    ordered = pressures.sort_values(["match_id", "period", "possession", "index"])
    group = ["match_id", "period", "possession"]
    gap = ordered.groupby(group)["time"].diff()
    burst = (gap.isna() | (gap >= BURST_GAP_SECONDS)).cumsum()
    return ordered.groupby(burst).agg(
        third=("third", "first"), regain=("regain", "max"), regain_restarts=("regain_restarts", "max")
    )


def regain_metrics(pressures: pd.DataFrame) -> dict[str, tuple[float, int]]:
    main = pressures[~pressures["set_piece"]]
    grouped = bursts(main) if len(main) else main
    out: dict[str, tuple[float, int]] = {}
    for prefix, data in (("", main), ("burst_", grouped)):
        for name, cell in [("", data)] + [(f"_{t}", data[data["third"] == t]) for t in THIRDS]:
            out[f"{prefix}regain_share{name}"] = rate(cell["regain"])
            out[f"{prefix}regain_share_restarts{name}"] = rate(cell["regain_restarts"])
    out["regain_share__with_set_pieces"] = rate(pressures["regain"])
    for third in THIRDS:
        out[f"pressure_share_{third}"] = rate(main["third"] == third)
    return out


def ppda_metrics(ppda: pd.DataFrame) -> dict[str, tuple[float, int]]:
    actions = int(ppda["actions"].sum())
    return {"ppda": (ppda["passes"].sum() / actions if actions else np.nan, actions)}


def pass_cells(passes: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    cells = [("all", passes)]
    cells += [(t, passes[passes["third"] == t]) for t in THIRDS]
    cells += [(f"lane_{lane}", passes[passes["lane"] == lane]) for lane in LANES]
    return cells


def baselines(passes: pd.DataFrame) -> dict[tuple[str, str, str, bool, str], float]:
    regular = passes[passes["period"].isin(REGULAR_PERIODS)]
    out: dict[tuple[str, str, str, bool, str], float] = {}
    for attacking, own in regular.groupby("opponent"):
        for defending in sorted(set(regular["team"])):
            if defending == attacking:
                continue
            elsewhere = own[own["team"] != defending]
            for cell, data in pass_cells(elsewhere):
                for pressed, piece in data.groupby("pressed"):
                    for outcome in PASS_OUTCOMES:
                        out[(attacking, defending, cell, bool(pressed), outcome)] = float(piece[outcome].mean())
    return out


def on_ball_metrics(passes: pd.DataFrame, team: str, baseline: dict) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {"opp_pressed_pass_share": rate(passes["pressed"])}
    for cell, data in pass_cells(passes):
        for pressed, label in ((True, "pressed"), (False, "unpressed")):
            piece = data[data["pressed"] == pressed]
            if not len(piece):
                continue
            weights = piece["opponent"].value_counts()
            for outcome in PASS_OUTCOMES:
                name = f"opp_{outcome}__{label}_{cell}"
                out[name] = rate(piece[outcome])
                known = {
                    o: baseline[(o, team, cell, pressed, outcome)]
                    for o in weights.index
                    if (o, team, cell, pressed, outcome) in baseline
                }
                if known:
                    weight = weights[list(known)]
                    expected = float((pd.Series(known) * weight).sum() / weight.sum())
                    out[f"{name}__vs_elsewhere"] = (out[name][0] - expected, len(piece))
    return out


def regain_possessions() -> pd.DataFrame:
    recoveries = pd.read_csv(RECOVERIES_FILE)
    before: dict[tuple[int, int, int], str] = {}
    for match_id in all_match_ids():
        parts = match_parts(load_match(match_id))
        for previous, part in zip(parts, parts[1:]):
            before[(match_id, part["period"], part["possession"])] = previous["play_pattern"]
    keys = zip(recoveries["match_id"], recoveries["period"], recoveries["possession"])
    recoveries["set_piece"] = [before.get(k) in db.SET_PIECE_PATTERNS for k in keys]
    return recoveries


def opponent_possessions() -> pd.DataFrame:
    teams = match_teams()
    stages = stage_of()
    rows = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        keys = MatchKeys(match_id, events, teams[match_id], stages[match_id])
        for part in match_parts(events):
            defending = keys.opponent_of[part["owner"]]
            rows.append(
                {**keys(defending, part["ordered"][0]), "set_piece": part["play_pattern"] in db.SET_PIECE_PATTERNS}
            )
    return pd.DataFrame(rows)


def high_regain_metrics(recoveries: pd.DataFrame, faced: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    for suffix, drop in (("", True), ("__with_set_pieces", False)):
        won = recoveries[~recoveries["set_piece"]] if drop else recoveries
        total = int((~faced["set_piece"]).sum()) if drop else len(faced)
        for name, data in (("opp_half", won[won["opp_half"]]), ("final_third", won[won["start_third"] == "final"])):
            out[f"regains_{name}_per100{suffix}"] = (100 * len(data) / total if total else np.nan, total)
            out[f"regains_{name}_shot_share{suffix}"] = rate(data["shot_possession"])
            out[f"regains_{name}_xg_per_regain{suffix}"] = rate(data["np_xg_possession"])
            xg = data["np_xg_possession"].sum()
            out[f"regains_{name}_xg_per100{suffix}"] = (100 * xg / total if total else np.nan, total)
    return out


def a2_metrics(a2: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out = {"a2_opposed_share_all": rate(a2["opposed"])}
    for band in PASS_BANDS:
        out[f"a2_opposed_share_passes_{band}"] = rate(a2.loc[a2["band"] == band, "opposed"])
    return out


def build_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    tables = {**tables, "recoveries": regain_possessions(), "faced": opponent_possessions()}
    baseline = baselines(tables["passes"])
    names = ("receipts", "pressures", "passes", "ppda", "a2", "recoveries", "faced")
    rows: list[dict] = []
    for split_type, split_value, keep in db.split_specs():
        grouped = {n: dict(tuple(tables[n][keep(tables[n])].groupby("team"))) for n in names}
        played = tables["minutes"][keep(tables["minutes"])].groupby("team")["minutes"].sum()
        for team in sorted(grouped["receipts"]):
            own = {n: grouped[n].get(team, tables[n].iloc[0:0]) for n in names}
            metrics = {
                **aggression_metrics(own["receipts"]),
                **ppda_metrics(own["ppda"]),
                **regain_metrics(own["pressures"]),
                **on_ball_metrics(own["passes"], team, baseline),
                **high_regain_metrics(own["recoveries"], own["faced"]),
                **a2_metrics(own["a2"]),
            }
            for metric, (value, n) in metrics.items():
                if not np.isnan(value):
                    rows.append(
                        {
                            "split_type": split_type,
                            "split_value": split_value,
                            "team": team,
                            "metric": metric,
                            "value": float(value),
                            "n": int(n),
                            "minutes": float(played.get(team, np.nan)),
                        }
                    )
    table = pd.DataFrame(rows)
    profiles = pd.read_csv(PROFILES_FILE).set_index("team")["ppda"]
    total = (table["split_type"] == "all") & (table["split_value"] == db.TOTAL_LABEL) & (table["metric"] == "ppda")
    imported = table.loc[total, "team"].map(profiles)
    if not np.allclose(table.loc[total, "value"], imported):
        raise ValueError("per-team PPDA differs from team_style_profiles.csv")
    table.loc[total, "value"] = imported
    table = add_reference(table)
    table["show"] = (table["split_type"] != "game_state") | (table["minutes"] >= db.MIN_SHOW_MINUTES)
    table = table[~((table["split_type"] == "match") & (table["team"] != TEAM))].reset_index(drop=True)
    match_mask = table["split_type"] == "match"
    table.loc[match_mask, "split_value"] = table.loc[match_mask, "split_value"].astype(int).map(match_labels())
    return table[
        ["split_type", "split_value", "team", "metric", "value", "n", "minutes", "show", "mean_24", "median_24", "rank", "n_teams"]
    ]


def build_players(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    squad: dict[tuple[str, str], dict] = {}
    for row in tables["players"].itertuples():
        record = squad.setdefault((row.team, row.player), {"minutes": 0.0, "positions": Counter()})
        record["minutes"] += row.minutes
        record["positions"].update(row.positions)
    pressures = tables["pressures"]
    pressures = pressures[~pressures["set_piece"] & pressures["period"].isin(REGULAR_PERIODS)]
    on_counts: Counter = Counter()
    for team, on in zip(pressures["team"], pressures["on_pitch"]):
        on_counts.update((team, player) for player in on.split("|"))
    own = dict(tuple(pressures.groupby(["team", "player"])))
    rows = []
    for (team, player), record in squad.items():
        data = own.get((team, player), pressures.iloc[0:0])
        position = record["positions"].most_common(1)[0][0] if record["positions"] else None
        rows.append(
            {
                "team": team,
                "player": player,
                "position": position,
                "position_group": role_of(position),
                "minutes": record["minutes"],
                "pressures": len(data),
                "team_pressures_on_pitch": on_counts[(team, player)],
                "pressure_share": len(data) / on_counts[(team, player)] if on_counts[(team, player)] else np.nan,
                "regains": int(data["regain"].sum()),
                "regain_share": data["regain"].mean() if len(data) else np.nan,
                "median_x_yards": data["x"].median(),
                "median_y_yards": data["y"].median(),
                "median_x_m": data["x"].median() * METRES_PER_YARD,
            }
        )
    players = pd.DataFrame(rows)
    players["eligible"] = players["minutes"] >= MIN_PLAYER_MINUTES
    measures = ["pressure_share", "regain_share", "median_x_m"]
    reference = players[players["eligible"] & (players["team"] != TEAM)].groupby("position_group")[measures]
    stats = reference.mean().add_suffix("_position_mean")
    stats["position_players"] = reference.size()
    players = players.join(stats, on="position_group")
    return players[players["team"] == TEAM].sort_values("pressure_share", ascending=False).reset_index(drop=True)


def total_values(summary: pd.DataFrame, metric: str) -> pd.Series:
    total = db.total_rows(summary)
    return total[total["metric"] == metric].set_index("team")["value"]


def chart_aggression(summary: pd.DataFrame) -> Figure:
    panels = (("aggression", "Whole pitch"), ("aggression_high", "High third"), ("aggression_middle", "Middle third"), ("aggression_low", "Low third"))
    figure, axis = plt.subplots(figsize=(11, 6.5))
    jitter = np.random.default_rng(0)
    for position, (metric, _) in enumerate(panels):
        values = total_values(summary, metric) * 100
        others = values.drop(TEAM)
        axis.scatter(position + jitter.uniform(-0.09, 0.09, len(others)), others, color="#999999", s=28, label="Other teams" if position == 0 else None)
        axis.scatter(position, values[TEAM], color="#d62728", s=90, zorder=3, label=TEAM if position == 0 else None)
        axis.hlines(values.mean(), position - 0.2, position + 0.2, color="#000000", linestyle="--", label="24-team mean" if position == 0 else None)
        axis.text(position + 0.23, values[TEAM], f"{values[TEAM]:.1f}%", color="#d62728", va="center", fontsize=9)
    axis.set_xticks(range(len(panels)), [title for _, title in panels])
    axis.set_xlim(-0.4, len(panels) - 0.45)
    axis.set_ylabel("Aggression: opponent receipts challenged within 2 s (%)")
    axis.set_title("Aggression by third (thirds from the pressing team's view), Euro 2024, regular time")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False)
    figure.savefig(AGGRESSION_CHART, dpi=130, bbox_inches="tight")
    return figure


def chart_map(pressures: pd.DataFrame) -> Figure:
    data = pressures[(pressures["team"] == TEAM) & ~pressures["set_piece"] & pressures["period"].isin(REGULAR_PERIODS)]
    pitch = Pitch(pitch_type="statsbomb", line_color="#777777")
    figure, axis = pitch.draw(figsize=(11, 8))
    missed, won = data[~data["regain"]], data[data["regain"]]
    pitch.scatter(missed["x"], missed["y"], ax=axis, color="#bbbbbb", s=16, label=f"Pressure, no regain ({len(missed)})")
    pitch.scatter(won["x"], won["y"], ax=axis, color="#d62728", s=30, edgecolors="black", linewidth=0.5, label=f"Regain within 5 s ({len(won)})")
    for boundary in (40, 80):
        axis.vlines(boundary, -6, 80, color="#555555", linestyle=":", linewidth=1)
    for centre, third in zip((20, 60, 100), THIRDS[::-1]):
        cell = data[data["third"] == third]
        axis.text(centre, -2, f"{third} third: n={len(cell)}, regain {cell['regain'].mean():.0%}", ha="center", va="bottom", fontsize=10)
    axis.text(60, 83, "England attacks \u2192", ha="center", va="top", fontsize=10)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False)
    axis.set_title("England pressures on opponent possessions, regular time (corner and free-kick possessions excluded)", pad=18)
    figure.savefig(MAP_CHART, dpi=130, bbox_inches="tight")
    return figure


def chart_scatter(summary: pd.DataFrame) -> Figure:
    points = pd.DataFrame(
        {
            "ball": total_values(summary, "aggression_high") * 100,
            "height": total_values(summary, "regain_share_high") * 100,
        }
    )
    figure, axis = plt.subplots(figsize=(12, 9))
    england = points.index == TEAM
    axis.scatter(points.loc[~england, "ball"], points.loc[~england, "height"], color="#888888", s=35)
    axis.scatter(points.loc[england, "ball"], points.loc[england, "height"], color="#d62728", s=70)
    axis.axvline(points["ball"].mean(), color="#999999", linestyle="--", linewidth=0.8)
    axis.axhline(points["height"].mean(), color="#999999", linestyle="--", linewidth=0.8)
    axis.margins(0.1)
    axis.set_xlabel("Aggression in the high third (% of opponent receipts challenged within 2 s)")
    axis.set_ylabel("Pressure regains in the high third (% of pressures, ball won within 5 s)")
    axis.set_title("How often each team presses high and how often it wins the ball, Euro 2024, regular time")
    db.place_labels(figure, axis, points)
    figure.savefig(SCATTER_CHART, dpi=130, bbox_inches="tight")
    return figure


def export() -> None:
    tables = build_tables()
    summary = build_summary(tables)
    summary.to_csv(SUMMARY_FILE, index=False)
    db.build_consistency(summary).to_csv(CONSISTENCY_FILE, index=False)
    build_players(tables).to_csv(PLAYERS_FILE, index=False)
    pressures = tables["pressures"]
    pressures[pressures["team"] == TEAM].drop(columns=["index", "time"]).to_csv(PRESSURES_FILE, index=False)
    for chart in (chart_aggression(summary), chart_map(pressures), chart_scatter(summary)):
        plt.close(chart)


if __name__ == "__main__":
    export()
