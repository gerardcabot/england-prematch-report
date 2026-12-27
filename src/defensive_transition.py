from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

from attacking_transition import (
    in_box,
    is_in_play_start,
    is_recovery,
    live_elapsed,
    match_labels,
    match_parts,
    recovery_row,
)
from attacking_transition_extras import ON_BALL_ACTIONS, forced_events, on_pitch_at, pitch_states
from build_up import (
    FINAL_THIRD_X,
    GAME_STATES,
    LANES,
    PROCESSED_DIR,
    controlled_point,
    lane_of,
    load_match,
    match_teams,
    stage_of,
    timestamp_seconds,
)
from defensive_block import build_consistency
from download_data import all_match_ids
from england_positions import TEAM, display_names
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    EXTRA_TIME_PERIODS,
    REGULAR_PERIODS,
    STAGES,
    STOPPAGE_TYPES,
    add_reference,
    is_restart_pass,
    shots_summary,
    state_minutes,
)

SUMMARY_FILE = PROCESSED_DIR / "defensive_transition_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "defensive_transition_consistency.csv"
ADJUSTED_FILE = PROCESSED_DIR / "defensive_transition_opponent_adjusted.csv"
LOSSES_FILE = PROCESSED_DIR / "defensive_transition_england_losses.csv"
SHOTS_FILE = PROCESSED_DIR / "defensive_transition_england_shots.csv"
DROPPED_SHOTS_FILE = PROCESSED_DIR / "defensive_transition_england_shots_dropped.csv"
COUNTERPRESS_FILE = PROCESSED_DIR / "defensive_transition_england_counterpresses.csv"
PLAYERS_FILE = PROCESSED_DIR / "defensive_transition_players.csv"
CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
MAP_CHART = CHECKS_DIR / "defensive_transition_loss_map.png"
DAMAGE_CHART = CHECKS_DIR / "defensive_transition_damage_by_third.png"

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
COUNTERPRESS_SECONDS = 5.0
SHOT_WINDOWS = (10, 15, 20)
MAIN_SHOT_WINDOW = 20
BALL_DROP = "Referee Ball-Drop"
RESTART_SHOT_TYPES = frozenset({"Free Kick", "Penalty", "Corner", "Kick Off"})
WITH_RESTARTS = "__with_restarts"
ENGLAND_THIRD_OF = {"own": "final", "middle": "middle", "final": "own"}
THIRD_ORDER = ("own", "middle", "final")
WINDOWED = ("gain_5s_metres", "reach_final_third_15s", "reach_box_15s", "shot_15s", "np_xg_15s")
WHOLE_POSSESSION = ("shot_possession", "np_xg_possession")
def raw_elapsed(events: list[dict], origin: dict) -> dict[str, float]:
    start = timestamp_seconds(origin)
    return {e["id"]: timestamp_seconds(e) - start for e in events}


def loser_event(previous: dict, part: dict) -> dict:
    team, first_index = previous["owner"], part["first_owner"]["index"]
    own = [
        e
        for e in previous["ordered"] + part["ordered"]
        if e["team"]["name"] == team and e["index"] < first_index
    ] or previous["owner_events"]
    own = sorted(own, key=lambda e: e["index"])
    on_ball = [e for e in own if e["type"]["name"] in ON_BALL_ACTIONS]
    return (on_ball or own)[-1]


def loss_type(event: dict) -> str:
    kind = event["type"]["name"]
    if kind == "Pass":
        if "outcome" not in event["pass"]:
            return "after_completed_pass"
        return "high_pass" if event["pass"]["height"]["name"] == "High Pass" else "ground_or_low_pass"
    if kind == "Carry":
        return "after_carry"
    if kind in ("Dispossessed", "Miscontrol", "Dribble", "Clearance", "Shot"):
        return kind.lower()
    return "other"


def advance_of(events: list[dict], team: str, elapsed: dict[str, float], window: float) -> tuple[bool, bool]:
    points = [
        point
        for e in events
        if e["team"]["name"] == team and elapsed[e["id"]] <= window and (point := controlled_point(e)) is not None
    ]
    return any(p[0] >= FINAL_THIRD_X for p in points), any(in_box(list(p)) for p in points)


def break_of(event: dict) -> str | None:
    kind = event["type"]["name"]
    if is_restart_pass(event):
        return event["pass"]["type"]["name"]
    if kind == "Shot" and event["shot"]["type"]["name"] in RESTART_SHOT_TYPES:
        return f"{event['shot']['type']['name']} shot"
    return kind if kind == BALL_DROP or kind in STOPPAGE_TYPES else None


def is_ball_drop_loss(previous: dict, part: dict) -> bool:
    return BALL_DROP in (loser_event(previous, part)["type"]["name"], part["first_owner"]["type"]["name"])


def shot_record(event: dict, live: dict[str, float], raw: dict[str, float]) -> dict:
    return {
        "shot_id": event["id"],
        "shot_clock": f"{event['minute']}:{event['second']:02d}",
        "shot_minute": event["minute"] + 1,
        "seconds_after_loss_live": round(live[event["id"]], 1),
        "seconds_after_loss_raw": round(raw[event["id"]], 1),
        "shooter": event["player"]["name"],
        "xg": event["shot"]["statsbomb_xg"],
        "shot_type": event["shot"]["type"]["name"],
        "shot_play_pattern": event["play_pattern"]["name"],
        "outcome": event["shot"]["outcome"]["name"],
        "goal": event["shot"]["outcome"]["name"] == "Goal",
    }


def loss_row(previous: dict, part: dict, following: dict | None, period_events: list[dict]) -> dict:
    first = part["first_owner"]
    loser_team, opponent = previous["owner"], part["owner"]
    mirrored = recovery_row(part, following)
    loser = loser_event(previous, part)
    after = [e for e in period_events if e["index"] >= first["index"]]
    broken = next((e for e in after if break_of(e) is not None), None)
    clean = [e for e in after if broken is None or e["index"] < broken["index"]]
    clean_ids = {e["id"] for e in clean}
    uninterrupted = recovery_row(
        {
            **part,
            "ordered": [e for e in part["ordered"] if e["id"] in clean_ids],
            "owner_events": [e for e in part["owner_events"] if e["id"] in clean_ids],
        },
        following,
    )
    live = live_elapsed(period_events, first)
    raw = raw_elapsed(period_events, first)
    x = PITCH_LENGTH - mirrored["start_x"]
    y = PITCH_WIDTH - mirrored["start_y"]
    forced = any(e["type"]["name"] == "Pressure" for e in forced_events(previous, part))
    presses = [
        e
        for e in previous["ordered"] + part["ordered"]
        if e["team"]["name"] == loser_team
        and e.get("counterpress", False)
        and e["index"] > loser["index"]
        and live[e["id"]] <= COUNTERPRESS_SECONDS
    ]
    row = {
        "period": part["period"],
        "possession": part["possession"],
        "first_event_id": first["id"],
        "first_index": first["index"],
        "minute": first["minute"] + 1,
        "clock": f"{first['minute']}:{first['second']:02d}",
        "loss_x": x,
        "loss_y": y,
        "loss_third": ENGLAND_THIRD_OF[mirrored["start_third"]],
        "loss_lane": lane_of(y),
        "loser": loser.get("player", {}).get("name"),
        "loser_event_id": loser["id"],
        "loss_type": loss_type(loser),
        "forced": forced,
        "counterpressed": bool(presses),
        "counterpress_events_5s": len(presses),
        "opp_start_x": mirrored["start_x"],
    }
    for suffix, values in (("", uninterrupted), (WITH_RESTARTS, mirrored)):
        row[f"opp_first_pass_forward{suffix}"] = (
            float(values["first_pass_direction"] == "forward") if values["has_first_pass_5s"] else np.nan
        )
        row.update({f"opp_{name}{suffix}": values[name] for name in WINDOWED})
        if mirrored["start_x"] >= FINAL_THIRD_X:
            row[f"opp_reach_final_third_15s{suffix}"] = np.nan
        if mirrored["start_in_box"]:
            row[f"opp_reach_box_15s{suffix}"] = np.nan
    row.update({f"opp_{name}": mirrored[name] for name in WHOLE_POSSESSION})
    opponent_shots = [e for e in after if e["team"]["name"] == opponent and e["type"]["name"] == "Shot"]
    variants = (("", live, clean_ids), (WITH_RESTARTS, live, None), ("_raw", raw, None))
    for label, elapsed, allowed in variants:
        for window in SHOT_WINDOWS:
            shot, xg = shots_summary(
                [e for e in opponent_shots if elapsed[e["id"]] <= window and (allowed is None or e["id"] in allowed)]
            )
            row[f"opp_shot_{window}s{label}"] = shot
            row[f"opp_np_xg_{window}s{label}"] = xg
    within = [e for e in opponent_shots if live[e["id"]] <= MAIN_SHOT_WINDOW]
    shots = [e for e in within if e["id"] in clean_ids]
    row["shots_20s"] = [shot_record(e, live, raw) for e in shots]
    row["dropped_shots"] = [
        {**shot_record(e, live, raw), "reason": f"after {break_of(broken)}"} for e in within if e["id"] not in clean_ids
    ]
    reached_final, reached_box = advance_of(clean, opponent, live, MAIN_SHOT_WINDOW)
    row["followed_20s"] = (
        "goal"
        if any(s["goal"] for s in row["shots_20s"])
        else "shot"
        if shots
        else "box"
        if reached_box
        else "final_third"
        if reached_final
        else "none"
    )
    return row


def counterpress_row(event: dict, events: list[dict], regains: list[dict], losses: list[dict]) -> dict:
    team = event["team"]["name"]
    live = live_elapsed(events, event)
    own_possession = event["possession_team"]["name"] == team
    won_back = any(
        e["index"] > event["index"] and live[e["id"]] <= COUNTERPRESS_SECONDS for e in regains
    )
    visible = any(
        e["index"] <= event["index"] and -COUNTERPRESS_SECONDS <= live[e["id"]] <= 0 for e in losses
    )
    return {
        "event_id": event["id"],
        "period": event["period"],
        "minute": event["minute"] + 1,
        "event_type": event["type"]["name"],
        "player": event.get("player", {}).get("name"),
        "own_possession": own_possession,
        "without_visible_loss": own_possession and not visible,
        "regain_5s": won_back,
    }


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    losses: list[dict] = []
    presses: list[dict] = []
    possessions: list[dict] = []
    minutes: list[dict] = []
    squads: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        opponent_of = dict(zip(teams[match_id], reversed(teams[match_id])))
        goals = {team: goal_events(events, team) for team in opponent_of}

        def keys(team: str, period: int, index: int) -> dict:
            return {
                "match_id": match_id,
                "team": team,
                "opponent": opponent_of[team],
                "stage": stages[match_id],
                "period": period,
                "extra_time": period in EXTRA_TIME_PERIODS,
                "game_state": state_of(goal_diff_before(goals[team], index)),
            }

        parts = match_parts(events)
        periods = {
            period: sorted((e for e in events if e["period"] == period), key=lambda e: e["index"])
            for period in (*REGULAR_PERIODS, *EXTRA_TIME_PERIODS)
        }
        for position, part in enumerate(parts):
            if part["period"] not in periods:
                continue
            possessions.append(keys(part["owner"], part["period"], part["ordered"][0]["index"]))
            if not is_recovery(parts, position):
                continue
            previous = parts[position - 1]
            following = parts[position + 1] if position + 1 < len(parts) else None
            row = loss_row(previous, part, following, periods[part["period"]])
            row["excluded_ball_drop"] = is_ball_drop_loss(previous, part)
            losses.append({**keys(previous["owner"], part["period"], part["ordered"][0]["index"]), **row})
        for team, opponent in opponent_of.items():
            for period, period_events in periods.items():
                regains = [
                    p["first_owner"]
                    for p in parts
                    if p["period"] == period and p["owner"] == team and is_in_play_start(p)
                ]
                lost = [
                    p["first_owner"]
                    for i, p in enumerate(parts)
                    if p["period"] == period and p["owner"] == opponent and is_recovery(parts, i)
                ]
                for event in period_events:
                    if event.get("counterpress", False) and event["team"]["name"] == team:
                        presses.append(
                            {**keys(team, period, event["index"]), **counterpress_row(event, period_events, regains, lost)}
                        )
            for row in state_minutes(events, goals[team]):
                minutes.append({"match_id": match_id, "team": team, "stage": stages[match_id], **row})
        states, names, seconds = pitch_states(events, TEAM) if TEAM in opponent_of else ([], {}, {})
        if states:
            squads.append({"match_id": match_id, "states": states, "names": names, "seconds": seconds})
    return (
        pd.DataFrame(losses),
        pd.DataFrame(presses),
        pd.DataFrame(possessions),
        pd.DataFrame(minutes),
        pd.DataFrame(squads),
    )


def mean_of(series: pd.Series) -> tuple[float, int]:
    values = series.dropna()
    return (float(values.astype(float).mean()) if len(values) else np.nan, len(values))


def damage_metrics(data: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out = {
        "opp_shot_possession_share": mean_of(data["opp_shot_possession"]),
        "opp_np_xg_possession_per_loss": mean_of(data["opp_np_xg_possession"]),
        "opp_shot_20s_raw_share": mean_of(data["opp_shot_20s_raw"]),
        "opp_np_xg_20s_raw_per_loss": mean_of(data["opp_np_xg_20s_raw"]),
    }
    for suffix in ("", WITH_RESTARTS):
        out[f"opp_metres_gained_5s{suffix}"] = mean_of(data[f"opp_gain_5s_metres{suffix}"])
        out[f"opp_reach_final_third_15s{suffix}"] = mean_of(data[f"opp_reach_final_third_15s{suffix}"])
        out[f"opp_reach_box_15s{suffix}"] = mean_of(data[f"opp_reach_box_15s{suffix}"])
        out[f"opp_first_pass_forward_share{suffix}"] = mean_of(data[f"opp_first_pass_forward{suffix}"])
        out[f"opp_shot_15s_in_possession_share{suffix}"] = mean_of(data[f"opp_shot_15s{suffix}"])
        for window in SHOT_WINDOWS:
            out[f"opp_shot_{window}s_share{suffix}"] = mean_of(data[f"opp_shot_{window}s{suffix}"])
            out[f"opp_np_xg_{window}s_per_loss{suffix}"] = mean_of(data[f"opp_np_xg_{window}s{suffix}"])
    return out


def team_metrics(
    losses: pd.DataFrame, presses: pd.DataFrame, possessions: int, minutes: float, types: list[str]
) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if possessions:
        out["losses_per_100_possessions"] = (len(losses) / possessions * 100, possessions)
    if minutes > 0:
        out["losses_per_90"] = (len(losses) / minutes * 90, len(losses))
    if len(losses):
        for third in THIRD_ORDER:
            out[f"loss_share_{third}_third"] = mean_of(losses["loss_third"] == third)
        for lane in LANES:
            out[f"loss_share_lane_{lane}"] = mean_of(losses["loss_lane"] == lane)
        for name in types:
            out[f"loss_type_share_{name}"] = mean_of(losses["loss_type"] == name)
        out["forced_loss_share"] = mean_of(losses["forced"])
        out["losses_counterpressed_share"] = mean_of(losses["counterpressed"])
        out.update(damage_metrics(losses))
    if len(presses):
        visible = presses[~presses["own_possession"].astype(bool)]
        out["counterpress_regain_share_opp_possession"] = mean_of(visible["regain_5s"])
        out["counterpress_regain_share_all_events"] = mean_of(
            presses["regain_5s"].astype(bool) | presses["own_possession"].astype(bool)
        )
        out["counterpress_events_own_possession_share"] = mean_of(presses["own_possession"])
        out["counterpress_events_without_visible_loss_share"] = mean_of(presses["without_visible_loss"])
        if len(losses):
            out["counterpress_events_per_loss"] = (len(presses) / len(losses), len(losses))
    return out


def split_specs() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.Series], bool]]:
    regular = lambda d: d["period"].isin(REGULAR_PERIODS)
    specs = [
        ("all", "regular_time", regular, True),
        ("all", "extra_time", lambda d: d["period"].isin(EXTRA_TIME_PERIODS), True),
    ]
    specs += [("game_state", s, lambda d, s=s: regular(d) & (d["game_state"] == s), True) for s in GAME_STATES]
    specs += [("stage", s, lambda d, s=s: regular(d) & (d["stage"] == s), True) for s in STAGES]
    specs += [("loss_third", t, lambda d, t=t: regular(d) & (d["loss_third"] == t), False) for t in THIRD_ORDER]
    specs += [
        ("counterpressed", label, lambda d, f=flag: regular(d) & (d["counterpressed"] == f), False)
        for label, flag in (("yes", True), ("no", False))
    ]
    specs += [
        (
            "counterpressed_by_third",
            f"{label}|{t}",
            lambda d, f=flag, t=t: regular(d) & (d["counterpressed"] == f) & (d["loss_third"] == t),
            False,
        )
        for t in THIRD_ORDER
        for label, flag in (("yes", True), ("no", False))
    ]
    specs += [("match", str(m), lambda d, m=m: regular(d) & (d["match_id"] == m), True) for m in all_match_ids()]
    return specs


def build_summary(
    losses: pd.DataFrame, presses: pd.DataFrame, possessions: pd.DataFrame, minutes: pd.DataFrame
) -> pd.DataFrame:
    types = sorted(losses["loss_type"].unique())
    rows: list[dict] = []
    for split_type, split_value, keep, whole in split_specs():
        loss_slice = losses[keep(losses)]
        press_slice = presses[keep(presses)] if whole else presses.iloc[0:0]
        possession_counts = possessions[keep(possessions)].groupby("team").size() if whole else pd.Series(dtype=int)
        played = minutes[keep(minutes)].groupby("team")["minutes"].sum() if whole else pd.Series(dtype=float)
        for team in sorted(possessions["team"].unique()):
            metrics = team_metrics(
                loss_slice[loss_slice["team"] == team],
                press_slice[press_slice["team"] == team] if whole else press_slice,
                int(possession_counts.get(team, 0)),
                float(played.get(team, 0.0)),
                types,
            )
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
    table = add_reference(pd.DataFrame(rows))
    table["show"] = (table["split_type"] != "game_state") | (table["minutes"] >= 60.0)
    table = table[~((table["split_type"] == "match") & (table["team"] != TEAM))].copy()
    match_mask = table["split_type"] == "match"
    table.loc[match_mask, "split_value"] = table.loc[match_mask, "split_value"].astype(int).map(match_labels())
    columns = ["split_type", "split_value", "team", "metric", "value", "n", "minutes", "show"]
    return table[columns + ["mean_24", "median_24", "rank", "n_teams"]].reset_index(drop=True)


def build_adjusted(losses: pd.DataFrame) -> pd.DataFrame:
    regular = losses[losses["period"].isin(REGULAR_PERIODS)]
    rows = []
    for match_id, label in sorted(match_labels().items(), key=lambda item: item[1]):
        against = regular[(regular["match_id"] == match_id) & (regular["team"] == TEAM)]
        opponent = against["opponent"].iloc[0]
        elsewhere = damage_metrics(regular[(regular["opponent"] == opponent) & (regular["team"] != TEAM)])
        for metric, (value, n) in damage_metrics(against).items():
            other, n_other = elsewhere[metric]
            rows.append(
                {
                    "match": label,
                    "opponent": opponent,
                    "metric": metric,
                    "vs_england": value,
                    "n_vs_england": n,
                    "other_matches": other,
                    "n_other_matches": n_other,
                    "difference": value - other,
                }
            )
    table = pd.DataFrame(rows)
    grouped = table.groupby("metric")["difference"]
    table["mean_difference"] = grouped.transform("mean")
    table["matches_below_own_level"] = grouped.transform(lambda d: int((d < 0).sum()))
    return table


def england_shots(england: pd.DataFrame, column: str) -> pd.DataFrame:
    labels = match_labels()
    rows = [
        {
            "match_id": loss["match_id"],
            "match": labels[loss["match_id"]],
            "period": loss["period"],
            "loss_clock": loss["clock"],
            "loser": loss["loser"],
            "loss_type": loss["loss_type"],
            "loss_third": loss["loss_third"],
            "loss_lane": loss["loss_lane"],
            "counterpressed": loss["counterpressed"],
            "forced": loss["forced"],
            **shot,
            **({"reason": "loss excluded: Referee Ball-Drop"} if loss["excluded_ball_drop"] else {}),
        }
        for _, loss in england.sort_values(["match_id", "first_index"]).iterrows()
        for shot in loss[column]
    ]
    table = pd.DataFrame(rows)
    table["losses_within_window"] = table.groupby("shot_id")["loss_clock"].transform("|".join)
    table = table.drop_duplicates("shot_id", keep="last")
    table["order"] = table["match"]
    return table.sort_values(["order", "period", "shot_minute"]).drop(columns="order").reset_index(drop=True)


def build_players(england: pd.DataFrame, presses: pd.DataFrame, squads: pd.DataFrame) -> pd.DataFrame:
    regular = england[england["period"].isin(REGULAR_PERIODS)]
    own = presses[(presses["team"] == TEAM) & presses["period"].isin(REGULAR_PERIODS)]
    totals: dict[str, dict[str, float]] = {}

    def add(player: str, column: str, amount: float = 1) -> None:
        totals.setdefault(player, {})[column] = totals.get(player, {}).get(column, 0) + amount

    for squad in squads.to_dict("records"):
        names = squad["names"]
        for player_id, seconds in squad["seconds"].items():
            add(names[player_id], "minutes", seconds / 60)
        match_losses = regular[regular["match_id"] == squad["match_id"]]
        for _, loss in match_losses.iterrows():
            for player_id in on_pitch_at(squad["states"], loss["first_index"]):
                add(names[player_id], "team_losses_on_pitch")
                add(names[player_id], "team_losses_counterpressed_on_pitch", int(loss["counterpressed"]))
                add(names[player_id], "team_counterpress_events_after_losses_on_pitch", loss["counterpress_events_5s"])
    for _, press in own.iterrows():
        add(press["player"], "counterpress_events")
        add(press["player"], "counterpress_events_with_regain_5s", int(press["regain_5s"]))
    for _, loss in regular.iterrows():
        add(loss["loser"], "losses")
        add(loss["loser"], "losses_followed_by_shot_20s", int(loss["opp_shot_20s"]))
    nicknames = display_names()
    table = pd.DataFrame([{"player": p, "display_name": nicknames.get(p, p), **v} for p, v in totals.items()])
    numeric = table.columns.drop(["player", "display_name"])
    table[numeric] = table[numeric].fillna(0)
    table = table.sort_values(["counterpress_events", "minutes"], ascending=False)
    counts = [c for c in table.columns if c not in ("player", "display_name", "minutes")]
    table[counts] = table[counts].astype(int)
    table["minutes"] = table["minutes"].round(1)
    return table.reset_index(drop=True)


def chart_map(england: pd.DataFrame) -> None:
    data = england[england["period"].isin(REGULAR_PERIODS)]
    pitch = Pitch(pitch_type="statsbomb", line_color="#777777")
    figure, axis = pitch.draw(figsize=(11, 8.5))
    styles = (
        ("none", "Ball not taken to England's third", "o", "#bbbbbb", 28),
        ("final_third", "Reached England's third", "o", "#4c9ed9", 45),
        ("box", "Reached England's box, no shot", "s", "#f2a900", 55),
        ("shot", "Shot", "D", "#d62728", 75),
        ("goal", "Goal", "*", "#000000", 220),
    )
    for key, label, marker, colour, size in styles:
        cell = data[data["followed_20s"] == key]
        pitch.scatter(
            cell["loss_x"], cell["loss_y"], ax=axis, marker=marker, color=colour, s=size, alpha=0.85,
            label=f"{label} ({len(cell)})", zorder=3 + (key in ("shot", "goal")),
        )
    for boundary in (40, 80):
        axis.vlines(boundary, 0, 80, color="#999999", linestyle=":", linewidth=1)
    for centre, third in zip((20, 60, 100), THIRD_ORDER):
        share = (data["loss_third"] == third).mean()
        count = int((data["loss_third"] == third).sum())
        axis.text(centre, -1.5, f"{third} third: {count} ({share:.0%})", ha="center", va="bottom", fontsize=10)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False)
    axis.set_title(
        f"England in-play losses (n = {len(data)}, regular time) and what the opponent did within 20 s, before any restart or stoppage\n"
        "England attacks left to right; each dot is where the opponent's possession started",
        fontsize=11,
        pad=16,
    )
    figure.savefig(MAP_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def chart_damage(summary: pd.DataFrame) -> None:
    panels = (
        ("opp_metres_gained_5s", "Metres gained in 5 s", 1, "{:.1f}"),
        ("opp_first_pass_forward_share", "First pass forward (%)", 100, "{:.0f}"),
        ("opp_reach_final_third_15s", "Reach final third in 15 s (%)", 100, "{:.0f}"),
        ("opp_reach_box_15s", "Reach box in 15 s (%)", 100, "{:.0f}"),
        ("opp_shot_20s_share", "Shot within 20 s (%)", 100, "{:.1f}"),
        ("opp_np_xg_20s_per_loss", "Non-penalty xG within 20 s, per 100 losses", 100, "{:.2f}"),
    )
    england = summary[(summary["split_type"] == "loss_third") & (summary["team"] == TEAM)]
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    positions = np.arange(len(THIRD_ORDER))
    for axis, (metric, title, factor, template) in zip(axes.flat, panels):
        cell = england[england["metric"] == metric].set_index("split_value").reindex(list(THIRD_ORDER))
        for offset, column, label, colour in ((-0.19, "value", "England", "#c8102e"), (0.19, "mean_24", "24-team mean", "#999999")):
            values = cell[column] * factor
            bars = axis.bar(positions + offset, values.fillna(0), width=0.36, color=colour, label=label)
            axis.bar_label(bars, labels=["n/a" if np.isnan(v) else template.format(v) for v in values], fontsize=8)
        axis.set_xticks(
            positions,
            [f"lost in {t} third\n" + ("" if np.isnan(n) else f"n = {n:.0f}") for t, n in zip(THIRD_ORDER, cell["n"])],
            fontsize=9,
        )
        axis.set_title(title, fontsize=10)
        axis.margins(y=0.15)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    figure.suptitle("What opponents did after winning the ball from England, by England third of the loss (regular time, before any restart)")
    figure.tight_layout()
    figure.savefig(DAMAGE_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def export() -> None:
    every_loss, presses, possessions, minutes, squads = build_tables()
    losses = every_loss[~every_loss["excluded_ball_drop"]].copy()
    summary = build_summary(losses, presses, possessions, minutes)
    england = losses[losses["team"] == TEAM].copy()
    summary.to_csv(SUMMARY_FILE, index=False)
    build_consistency(summary).to_csv(CONSISTENCY_FILE, index=False)
    build_adjusted(losses).to_csv(ADJUSTED_FILE, index=False)
    england.drop(columns=["shots_20s", "dropped_shots", "excluded_ball_drop"]).sort_values(["match_id", "first_index"]).to_csv(LOSSES_FILE, index=False)
    shots = england_shots(england, "shots_20s")
    shots.to_csv(SHOTS_FILE, index=False)
    every_england = every_loss[every_loss["team"] == TEAM].copy()
    every_england["dropped_shots"] = [
        row["dropped_shots"] + (row["shots_20s"] if row["excluded_ball_drop"] else [])
        for _, row in every_england.iterrows()
    ]
    dropped = england_shots(every_england, "dropped_shots")
    dropped[~dropped["shot_id"].isin(shots["shot_id"])].to_csv(DROPPED_SHOTS_FILE, index=False)
    presses[presses["team"] == TEAM].to_csv(COUNTERPRESS_FILE, index=False)
    build_players(england, presses, squads).to_csv(PLAYERS_FILE, index=False)
    chart_map(england)
    chart_damage(summary)


if __name__ == "__main__":
    export()
