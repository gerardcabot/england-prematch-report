from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import VerticalPitch

from attacking_transition import live_elapsed, match_labels, match_parts, retention_outcome
from build_up import GAME_STATES, LANES, PROCESSED_DIR, lane_of, load_match, match_teams, stage_of, third_of
from defensive_block import build_consistency
from download_data import all_match_ids
from england_positions import TEAM, display_names
from final_third_attack_360 import KEEPER_POSITION, triangle_contains
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import EXTRA_TIME_PERIODS, REGULAR_PERIODS, STAGES, add_reference, state_minutes
from set_piece_common import (
    capped_phase,
    delivered_to_box,
    first_contact,
    opponent_break,
    second_ball,
    seconds_since,
)
from set_pieces import PITCH_LENGTH, set_piece_kind

STARTS_FILE = PROCESSED_DIR / "set_piece_starts.csv"
SUMMARY_FILE = PROCESSED_DIR / "set_piece_free_kicks_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "set_piece_free_kicks_consistency.csv"
ADJUSTED_FILE = PROCESSED_DIR / "set_piece_free_kicks_opponent_adjusted.csv"
EVENTS_FILE = PROCESSED_DIR / "set_piece_free_kicks_england_events.csv"
CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
METRICS_CHART = CHECKS_DIR / "set_piece_free_kicks_metrics.png"
MAP_CHART = CHECKS_DIR / "set_piece_free_kicks_map.png"

PITCH_WIDTH = 80.0
RETENTION_WINDOW = 10.0
MIN_SHOW_MINUTES = 60.0
TYPES = ("direct_shot", "delivery", "continuation")
SIDES = ("for", "against")
POPULATIONS = ("attacking", "all_free_kicks")


def fk_type(event: dict) -> str:
    if event["type"]["name"] == "Shot":
        return "direct_shot"
    if event["pass"].get("cross", False) or delivered_to_box(event):
        return "delivery"
    return "continuation"


def award_event(events: list[dict], position: int) -> dict | None:
    start = events[position]
    team = start["team"]["name"]
    for event in reversed(events[:position]):
        if event["period"] != start["period"]:
            return None
        kind = event["type"]["name"]
        own = event["team"]["name"] == team
        if (kind == "Foul Committed" and not own) or (kind == "Foul Won" and own):
            return event
        if not own and (
            kind == "Offside" or (kind == "Pass" and event["pass"].get("outcome", {}).get("name") == "Pass Offside")
        ):
            return event
        if set_piece_kind(event) is not None or kind == "Shot":
            return None
    return None


def foul_fields(events: list[dict], position: int, by_id: dict[str, dict]) -> dict:
    award = award_event(events, position)
    out = {"award": "not_found", "fouler": None, "fouled": None, "foul_x_fouler_frame": np.nan, "foul_y_fouler_frame": np.nan}
    if award is None:
        return out
    kind = award["type"]["name"]
    if kind not in ("Foul Committed", "Foul Won"):
        return {**out, "award": "offside"}
    out["award"] = "foul"
    other_kind = "Foul Won" if kind == "Foul Committed" else "Foul Committed"
    pair = next(
        (by_id[i] for i in award.get("related_events", []) if i in by_id and by_id[i]["type"]["name"] == other_kind), None
    )
    committed, won = (award, pair) if kind == "Foul Committed" else (pair, award)
    if committed is not None:
        out["fouler"] = committed.get("player", {}).get("name")
        out["foul_x_fouler_frame"], out["foul_y_fouler_frame"] = committed["location"][:2]
    else:
        out["foul_x_fouler_frame"] = PITCH_LENGTH - won["location"][0]
        out["foul_y_fouler_frame"] = PITCH_WIDTH - won["location"][1]
    if won is not None:
        out["fouled"] = won.get("player", {}).get("name")
    return out


def kept_after(events: list[dict], position: int, parts: list[dict]) -> str | None:
    start = events[position]
    team = start["team"]["name"]
    place = next(
        (
            i
            for i, part in enumerate(parts)
            if part["possession"] == start["possession"] and part["period"] == start["period"]
        ),
        None,
    )
    if place is None or parts[place]["owner"] != team:
        return None
    part = parts[place]
    period_events = [e for e in events if e["period"] == start["period"]]
    trimmed = {
        **part,
        "first_owner": start,
        "ordered": [e for e in part["ordered"] if e["index"] >= start["index"]],
        "owner_events": [e for e in part["owner_events"] if e["index"] >= start["index"]],
    }
    following = parts[place + 1] if place + 1 < len(parts) else None
    return retention_outcome(trimmed, following, live_elapsed(period_events, start), RETENTION_WINDOW)


def defenders_in_triangle(shot: dict) -> float:
    frame = shot["shot"].get("freeze_frame")
    if frame is None:
        return np.nan
    apex = tuple(shot["location"][:2])
    return float(
        sum(
            triangle_contains(tuple(p["location"][:2]), apex)
            for p in frame
            if not p["teammate"] and p["position"]["name"] != KEEPER_POSITION
        )
    )


def free_kick_row(
    match_id: int,
    events: list[dict],
    position: int,
    parts: list[dict],
    by_id: dict[str, dict],
    attacking: bool,
) -> dict:
    event = events[position]
    team = event["team"]["name"]
    kind = fk_type(event)
    detail = event.get("pass", {})
    phase = capped_phase(events, position)
    breaking = opponent_break(events, position)
    contact = first_contact(events, position) if kind == "delivery" else None
    loose = second_ball(events, position, contact) if kind == "delivery" else None
    x, y = event["location"][:2]
    return {
        "match_id": match_id,
        "event_id": event["id"],
        "period": event["period"],
        "index": event["index"],
        "clock": f"{event['minute']}:{event['second']:02d}",
        "attack_team": team,
        "is_attacking_free_kick": attacking,
        "fk_type": kind,
        "cross": bool(detail.get("cross", False)),
        "ends_in_box": kind != "direct_shot" and delivered_to_box(event),
        "taker": event.get("player", {}).get("name"),
        "x": x,
        "y": y,
        "third": third_of(x),
        "lane": lane_of(y),
        "end_reason": phase.end_reason,
        "end_seconds": phase.end_seconds,
        "shots": len(phase.shots),
        "xg": float(sum(s["shot"]["statsbomb_xg"] for s in phase.shots)),
        "goals": sum(s["shot"]["outcome"]["name"] == "Goal" for s in phase.shots),
        "first_shot_seconds": seconds_since(phase.shots[0], event) if phase.shots else np.nan,
        "shooters": ";".join(s["player"]["name"] for s in phase.shots),
        "direct_outcome": event["shot"]["outcome"]["name"] if kind == "direct_shot" else None,
        "direct_xg": event["shot"]["statsbomb_xg"] if kind == "direct_shot" else np.nan,
        "defenders_in_triangle": defenders_in_triangle(event) if kind == "direct_shot" else np.nan,
        "first_contact_side": contact.side if contact else None,
        "first_contact_player": contact.player if contact else None,
        "second_ball": loose,
        "retention_10s": kept_after(events, position, parts) if kind == "continuation" else None,
        "opp_control": breaking is not None,
        "opp_shot_20s": bool(breaking and breaking.shot_20s),
        "opp_np_xg_20s": breaking.np_xg_20s if breaking else 0.0,
        "opp_reach_def_third_15s": (
            np.nan
            if breaking and breaking.reach_defensive_third_15s is None
            else float(bool(breaking and breaking.reach_defensive_third_15s))
        ),
        **foul_fields(events, position, by_id),
    }


def free_kick_goals(match_id: int, events: list[dict]) -> list[dict]:
    rows = []
    for event in events:
        kind = event["type"]["name"]
        scored = (kind == "Shot" and event["shot"]["outcome"]["name"] == "Goal") or kind == "Own Goal For"
        if not scored or event["period"] > EXTRA_TIME_PERIODS[-1] or event["play_pattern"]["name"] != "From Free Kick":
            continue
        kicks = [
            i
            for i, e in enumerate(events)
            if set_piece_kind(e) == "free_kick"
            and e["possession"] == event["possession"]
            and e["index"] <= event["index"]
        ]
        row = {"match": match_labels()[match_id], "team": event["team"]["name"], "player": event.get("player", {}).get("name")}
        if not kicks:
            rows.append({**row, "seconds": np.nan, "fk_type": None, "inside_phase": False, "kick_id": None})
            continue
        start = events[kicks[-1]]
        inside = any(s["id"] == event["id"] for s in capped_phase(events, kicks[-1]).shots)
        rows.append(
            {
                **row,
                "seconds": seconds_since(event, start),
                "fk_type": fk_type(start),
                "inside_phase": inside,
                "kick_id": start["id"],
            }
        )
    return rows


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    starts = pd.read_csv(STARTS_FILE)
    attacking = set(starts.loc[starts["is_attacking_free_kick"], "event_id"])
    kicks, possessions, minutes, goals_list = [], [], [], []
    for match_id in all_match_ids():
        events = load_match(match_id)
        by_id = {e["id"]: e for e in events}
        opponent_of = dict(zip(teams[match_id], reversed(teams[match_id])))
        goals = {team: goal_events(events, team) for team in opponent_of}
        parts = match_parts(events)

        def keys(team: str, side: str, period: int, index: int) -> dict:
            return {
                "match_id": match_id,
                "team": team,
                "side": side,
                "opponent": opponent_of[team],
                "stage": stages[match_id],
                "period": period,
                "game_state": state_of(goal_diff_before(goals[team], index)),
            }

        for part in parts:
            if part["period"] > EXTRA_TIME_PERIODS[-1]:
                continue
            index = part["ordered"][0]["index"]
            possessions.append(keys(part["owner"], "for", part["period"], index))
            possessions.append(keys(opponent_of[part["owner"]], "against", part["period"], index))
        for position, event in enumerate(events):
            if set_piece_kind(event) != "free_kick" or event["period"] > EXTRA_TIME_PERIODS[-1]:
                continue
            row = free_kick_row(match_id, events, position, parts, by_id, event["id"] in attacking)
            team = row["attack_team"]
            for side, owner in (("for", team), ("against", opponent_of[team])):
                kicks.append({**keys(owner, side, event["period"], event["index"]), **row})
        for team in opponent_of:
            for row in state_minutes(events, goals[team]):
                minutes.append({"match_id": match_id, "team": team, "stage": stages[match_id], **row})
        if TEAM in opponent_of:
            goals_list += free_kick_goals(match_id, events)
    return pd.DataFrame(kicks), pd.DataFrame(possessions), pd.DataFrame(minutes), pd.DataFrame(goals_list)


def mean_of(series: pd.Series) -> tuple[float, int]:
    values = series.dropna()
    return (float(values.astype(float).mean()) if len(values) else np.nan, len(values))


def team_metrics(data: pd.DataFrame, every: int, possessions: int, minutes: float) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    count = len(data)
    if possessions:
        out["fk_per_100_possessions"] = (count / possessions * 100, possessions)
    if minutes > 0:
        out["fk_per_90"] = (count / minutes * 90, count)
    if every:
        out["share_of_all_free_kicks"] = (count / every, every)
    if not count:
        return out
    for name in TYPES:
        out[f"type_share_{name}"] = mean_of(data["fk_type"] == name)
    for name in ("own", "middle", "final"):
        out[f"origin_share_{name}_third"] = mean_of(data["third"] == name)
    for name in LANES:
        out[f"origin_share_lane_{name}"] = mean_of(data["lane"] == name)
    out["shot_share"] = mean_of(data["shots"] > 0)
    out["shots_per_fk"] = mean_of(data["shots"])
    out["np_xg_per_fk"] = mean_of(data["xg"])
    out["goals_per_fk"] = mean_of(data["goals"])
    out["goals_total"] = (float(data["goals"].sum()), count)
    delivery = data[data["fk_type"] == "delivery"]
    if len(delivery):
        contact = delivery[delivery["first_contact_side"].notna()]
        loose = delivery[delivery["second_ball"].notna()]
        out["delivery_contact_found_share"] = mean_of(delivery["first_contact_side"].notna())
        out["delivery_first_contact_attack_share"] = mean_of(contact["first_contact_side"] == "attack")
        out["delivery_second_ball_attack_control_share"] = mean_of(loose["second_ball"] == "attack_control")
        out["delivery_second_ball_attack_keeps_share"] = mean_of(
            loose["second_ball"].isin(("attack_control", "out_for_attack"))
        )
        out["delivery_shot_share"] = mean_of(delivery["shots"] > 0)
        out["delivery_shots_per_delivery"] = mean_of(delivery["shots"])
        out["delivery_np_xg_per_delivery"] = mean_of(delivery["xg"])
    out["delivery_count_cross_tag"] = (float((data["cross"] & (data["fk_type"] == "delivery")).sum()), count)
    out["delivery_count_ends_in_box"] = (float(data["ends_in_box"].sum()), count)
    out["delivery_count_either"] = (float(len(delivery)), count)
    direct = data[data["fk_type"] == "direct_shot"]
    out["direct_shot_count"] = (float(len(direct)), count)
    if len(direct):
        out["direct_shot_xg_mean"] = mean_of(direct["direct_xg"])
        out["direct_shot_goal_share"] = mean_of(direct["direct_outcome"] == "Goal")
        out["direct_shot_defenders_triangle_mean"] = mean_of(direct["defenders_in_triangle"])
    continuation = data[(data["fk_type"] == "continuation") & data["retention_10s"].notna()]
    if len(continuation):
        out["continuation_kept_10s_share"] = mean_of(continuation["retention_10s"] == "kept")
        out["continuation_kept_or_restart_10s_share"] = mean_of(
            continuation["retention_10s"].isin(("kept", "won_restart"))
        )
        out["continuation_lost_in_play_10s_share"] = mean_of(continuation["retention_10s"] == "lost_in_play")
    out["opp_control_share"] = mean_of(data["opp_control"])
    out["opp_shot_20s_share"] = mean_of(data["opp_shot_20s"])
    out["opp_np_xg_20s_per_fk"] = mean_of(data["opp_np_xg_20s"])
    out["opp_reach_def_third_15s_share"] = mean_of(data["opp_reach_def_third_15s"])
    return out


def split_specs() -> list[tuple[str, str]]:
    specs = [("all", "regular_time"), ("all", "extra_time")]
    specs += [("game_state", s) for s in GAME_STATES]
    specs += [("stage", s) for s in STAGES]
    return specs + [("match", str(m)) for m in all_match_ids()]


def split_mask(data: pd.DataFrame, split_type: str, split_value: str) -> pd.Series:
    if split_value == "extra_time":
        return data["period"].isin(EXTRA_TIME_PERIODS)
    regular = data["period"].isin(REGULAR_PERIODS)
    if split_type == "all":
        return regular
    if split_type == "match":
        return regular & (data["match_id"] == int(split_value))
    return regular & (data[split_type] == split_value)


def build_summary(kicks: pd.DataFrame, possessions: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    kick_groups = {k: v for k, v in kicks.groupby(["side", "team"])}
    possession_groups = {k: v for k, v in possessions.groupby(["side", "team"])}
    minute_groups = {k: v for k, v in minutes.groupby("team")}
    rows: list[dict] = []
    for split_type, split_value in split_specs():
        for (side, team), owned in possession_groups.items():
            faced = int(split_mask(owned, split_type, split_value).sum())
            if not faced:
                continue
            clock = minute_groups[team]
            played = float(clock.loc[split_mask(clock, split_type, split_value), "minutes"].sum())
            every = kick_groups.get((side, team), kicks.iloc[0:0])
            every = every[split_mask(every, split_type, split_value)]
            for population in POPULATIONS:
                chosen = every[every["is_attacking_free_kick"]] if population == "attacking" else every
                for metric, (value, n) in team_metrics(chosen, len(every) if population == "attacking" else 0, faced, played).items():
                    if not np.isnan(value):
                        rows.append(
                            {
                                "population": population,
                                "side": side,
                                "split_type": split_type,
                                "split_value": split_value,
                                "team": team,
                                "metric": metric,
                                "value": value,
                                "n": int(n),
                                "minutes": played,
                            }
                        )
    table = pd.DataFrame(rows)
    table = pd.concat([add_reference(group.reset_index(drop=True)) for _, group in table.groupby(["population", "side"])], ignore_index=True)
    table["show"] = (table["split_type"] != "game_state") | (table["minutes"] >= MIN_SHOW_MINUTES)
    table = table[(table["split_type"] != "match") | (table["team"] == TEAM)].copy()
    matches = table["split_type"] == "match"
    table.loc[matches, "split_value"] = table.loc[matches, "split_value"].astype(int).map(match_labels())
    columns = ["population", "side", "split_type", "split_value", "team", "metric", "value", "n", "minutes", "show"]
    return table[columns + ["mean_24", "median_24", "rank", "n_teams"]].reset_index(drop=True)


def consistency(summary: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for (population, side), group in summary.groupby(["population", "side"]):
        table = build_consistency(group)
        table.insert(0, "side", side)
        table.insert(0, "population", population)
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def build_adjusted(kicks: pd.DataFrame, possessions: pd.DataFrame) -> pd.DataFrame:
    regular = kicks[kicks["period"].isin(REGULAR_PERIODS)]
    owned = possessions[possessions["period"].isin(REGULAR_PERIODS)]

    def values(population: str, side: str, team: str, keep: pd.Series, keep_owned: pd.Series) -> dict:
        every = regular[keep & (regular["side"] == side) & (regular["team"] == team)]
        chosen = every[every["is_attacking_free_kick"]] if population == "attacking" else every
        faced = int((keep_owned & (owned["side"] == side) & (owned["team"] == team)).sum())
        return team_metrics(chosen, len(every) if population == "attacking" else 0, faced, 0.0)

    rows = []
    for match_id, label in sorted(match_labels().items(), key=lambda item: item[1]):
        opponent = owned.loc[(owned["match_id"] == match_id) & (owned["team"] == TEAM), "opponent"].iloc[0]
        for population in POPULATIONS:
            for side, mirror in (("for", "against"), ("against", "for")):
                here = values(population, side, TEAM, regular["match_id"] == match_id, owned["match_id"] == match_id)
                other = values(
                    population,
                    mirror,
                    opponent,
                    (regular["match_id"] != match_id) & (regular["opponent"] != TEAM),
                    (owned["match_id"] != match_id) & (owned["opponent"] != TEAM),
                )
                for metric, (value, n) in here.items():
                    if metric.startswith(("delivery_count", "goals_total", "direct_shot_count")) or metric not in other:
                        continue
                    elsewhere, n_other = other[metric]
                    rows.append(
                        {
                            "population": population,
                            "side": side,
                            "match": label,
                            "opponent": opponent,
                            "metric": metric,
                            "england": value,
                            "n_england": n,
                            "opponent_other_matches": elsewhere,
                            "n_other": n_other,
                            "difference": value - elsewhere,
                        }
                    )
    table = pd.DataFrame(rows).dropna(subset=["difference"])
    grouped = table.groupby(["population", "side", "metric"])
    table["mean_difference"] = grouped["difference"].transform("mean")
    table["matches_above"] = grouped["difference"].transform(lambda d: int((d > 0).sum()))
    table["matches_below"] = grouped["difference"].transform(lambda d: int((d < 0).sum()))
    table["matches_compared"] = grouped["difference"].transform("size")
    expected = table.assign(weighted=table["opponent_other_matches"] * table["n_england"]).groupby(
        ["population", "side", "metric"]
    )
    table["expected_weighted_by_england_n"] = expected["weighted"].transform("sum") / expected["n_england"].transform("sum")
    return table.reset_index(drop=True)


def england_events(kicks: pd.DataFrame, goals: pd.DataFrame) -> pd.DataFrame:
    mine = kicks[kicks["team"] == TEAM].sort_values(["match_id", "period", "index"]).copy()
    labels = match_labels()
    mine.insert(1, "match", mine["match_id"].map(labels))
    names: dict[str, str] = {}
    for team in sorted(set(mine["attack_team"]) | {TEAM} | set(mine["opponent"])):
        names.update(display_names(team))
    for column in ("taker", "first_contact_player", "fouler", "fouled"):
        mine[column] = mine[column].map(lambda p: names.get(p, p) if isinstance(p, str) else p)
    mine["shooters"] = mine["shooters"].map(lambda t: ";".join(names.get(p, p) for p in t.split(";")) if t else "")
    mine["goal_outside_phase"] = mine["event_id"].isin(goals.loc[~goals["inside_phase"], "kick_id"])
    return mine.drop(columns=["team", "index"]).reset_index(drop=True)


def chart_metrics(summary: pd.DataFrame) -> None:
    panels = (
        ("fk_per_100_possessions", "Attacking free kicks per 100 possessions", 1, "{:.1f}"),
        ("type_share_delivery", "Deliveries into the box (% of FKs)", 100, "{:.0f}"),
        ("delivery_first_contact_attack_share", "Attack wins first contact (%)", 100, "{:.0f}"),
        ("shot_share", "FKs with a shot (%)", 100, "{:.0f}"),
        ("np_xg_per_fk", "xG per 100 FKs", 100, "{:.1f}"),
        ("opp_reach_def_third_15s_share", "Break: defensive third in 15 s (%)", 100, "{:.0f}"),
    )
    data = summary[
        (summary["population"] == "attacking")
        & (summary["split_type"] == "all")
        & (summary["split_value"] == "regular_time")
        & (summary["team"] == TEAM)
    ]
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, (metric, title, factor, template) in zip(axes.flat, panels):
        cell = data[data["metric"] == metric].set_index("side").reindex(list(SIDES))
        positions = np.arange(len(SIDES))
        for offset, column, label, colour in ((-0.19, "value", "England", "#c8102e"), (0.19, "mean_24", "24-team mean", "#999999")):
            heights = cell[column] * factor
            bars = axis.bar(positions + offset, heights.fillna(0), width=0.36, color=colour, label=label)
            axis.bar_label(bars, labels=[template.format(v) for v in heights], fontsize=9)
        axis.set_xticks(
            positions,
            [
                f"{side}\nn = {row.n:.0f}, rank {row['rank']:.0f}/{row.n_teams:.0f}"
                for side, row in zip(SIDES, (cell.loc[s] for s in SIDES))
            ],
            fontsize=9,
        )
        axis.set_title(title, fontsize=10)
        axis.margins(y=0.18)
        axis.spines[["top", "right"]].set_visible(False)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("Attacking free kicks, England vs the 24 teams (Euro 2024, regular time; rank 1 = highest value)")
    figure.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=2.5)
    figure.savefig(METRICS_CHART, dpi=130)
    plt.close(figure)


def chart_map(kicks: pd.DataFrame) -> None:
    data = kicks[(kicks["team"] == TEAM) & kicks["is_attacking_free_kick"] & kicks["period"].isin(REGULAR_PERIODS)]
    pitch = VerticalPitch(pitch_type="statsbomb", line_color="#777777")
    figure, axes = plt.subplots(1, 2, figsize=(14, 8))
    styles = (("direct_shot", "Direct shot", "*", 190), ("delivery", "Delivery into box", "o", 60), ("continuation", "Continuation", "s", 45))
    for axis, side, title in zip(axes, SIDES, ("England's free kicks", "Free kicks against England")):
        pitch.draw(ax=axis)
        axis.set_ylim(36, 124)
        cell = data[data["side"] == side]
        for key, label, marker, size in styles:
            part = cell[cell["fk_type"] == key]
            for shot, colour in ((False, "#9a9a9a"), (True, "#c8102e")):
                chosen = part[(part["shots"] > 0) == shot]
                pitch.scatter(chosen["x"], chosen["y"], ax=axis, marker=marker, s=size, color=colour, alpha=0.85, zorder=3)
        counts = Counter(cell["fk_type"])
        axis.set_title(
            f"{title} (n = {len(cell)})\n"
            f"direct {counts['direct_shot']}, delivery {counts['delivery']}, continuation {counts['continuation']}",
            fontsize=11,
        )
    handles = [
        plt.Line2D([], [], color="#555555", marker=marker, linestyle="", markersize=9, label=label)
        for _, label, marker, _ in styles
    ]
    handles.append(plt.Line2D([], [], color="#c8102e", marker="o", linestyle="", markersize=9, label="Red: shot within the phase"))
    figure.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    figure.suptitle("Origin of attacking free kicks, regular time (the team taking the kick attacks upwards)")
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    figure.savefig(MAP_CHART, dpi=130)
    plt.close(figure)


def report(kicks: pd.DataFrame, goals: pd.DataFrame, events: pd.DataFrame) -> None:
    for side in SIDES:
        cell = kicks[(kicks["team"] == TEAM) & (kicks["side"] == side)]
        attacking = cell[cell["is_attacking_free_kick"]]
        for name, data in (("all", cell), ("attacking", attacking)):
            print(
                "check", side, name, len(data), "ET", int(data["period"].isin(EXTRA_TIME_PERIODS).sum()),
                "shots", int(data["shots"].sum()), "direct", int((data["fk_type"] == "direct_shot").sum()),
                "goals", int(data["goals"].sum()),
                "cross", int((data["cross"] & (data["fk_type"] == "delivery")).sum()),
                "box", int(data["ends_in_box"].sum()), "either", int((data["fk_type"] == "delivery").sum()),
            )
    print(goals.drop(columns="kick_id").to_string(index=False))
    mine = events[events["is_attacking_free_kick"]]
    for side, player in (("for", "fouled"), ("against", "fouler")):
        data = mine[mine["side"] == side]
        print(side, "award", dict(Counter(data["award"])), "takers", dict(Counter(data["taker"]).most_common(8)))
        print(side, player, dict(Counter(data[player].dropna()).most_common(10)))
        x = data["foul_x_fouler_frame"] if side == "against" else PITCH_LENGTH - data["foul_x_fouler_frame"]
        y = data["foul_y_fouler_frame"] if side == "against" else PITCH_WIDTH - data["foul_y_fouler_frame"]
        places = [f"{third_of(a)}/{lane_of(b)}" for a, b in zip(x, y) if not np.isnan(a)]
        print(side, "foul place (England frame)", dict(Counter(places).most_common()))
        direct = data[data["fk_type"] == "direct_shot"]
        print(direct[["match", "clock", "taker", "direct_xg", "direct_outcome", "defenders_in_triangle"]].to_string(index=False))


def main() -> None:
    kicks, possessions, minutes, goals = build_tables()
    summary = build_summary(kicks, possessions, minutes)
    events = england_events(kicks, goals)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_FILE, index=False)
    consistency(summary).to_csv(CONSISTENCY_FILE, index=False)
    build_adjusted(kicks, possessions).to_csv(ADJUSTED_FILE, index=False)
    events.to_csv(EVENTS_FILE, index=False)
    chart_metrics(summary)
    chart_map(kicks)
    report(kicks, goals, events)


if __name__ == "__main__":
    main()
