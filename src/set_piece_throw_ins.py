import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from attacking_transition import in_box, live_elapsed, match_labels, match_parts, retention_outcome
from build_up import (
    FINAL_THIRD_X,
    GAME_STATES,
    METRES_PER_YARD,
    PROCESSED_DIR,
    controlled_point,
    load_match,
    match_teams,
    stage_of,
    third_of,
)
from defensive_block import build_consistency
from defensive_transition import MAIN_SHOT_WINDOW, advance_of, break_of
from download_data import all_match_ids
from england_positions import TEAM
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    EXTRA_TIME_PERIODS,
    REGULAR_PERIODS,
    STAGES,
    add_reference,
    direction_of,
    state_minutes,
)
from set_piece_common import REACH_THIRD_SECONDS, capped_phase, delivered_to_box, seconds_since
from set_pieces import LONG_THROW_YARDS

SUMMARY_FILE = PROCESSED_DIR / "set_piece_throw_ins_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "set_piece_throw_ins_consistency.csv"
ADJUSTED_FILE = PROCESSED_DIR / "set_piece_throw_ins_opponent_adjusted.csv"
EVENTS_FILE = PROCESSED_DIR / "set_piece_throw_ins_england_events.csv"
CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
OVERVIEW_CHART = CHECKS_DIR / "set_piece_throw_ins_overview.png"
THIRDS_CHART = CHECKS_DIR / "set_piece_throw_ins_by_third.png"

KEEP_SECONDS = 10
THIRDS = ("own", "middle", "final")
DIRECTION_GROUPS = {"forward": "forward", "lateral": "sideways", "short_sideways": "sideways", "backward": "backward"}
SIDES = {"for": "team", "against": "opponent"}


def is_throw_in(event: dict) -> bool:
    return event["type"]["name"] == "Pass" and event["pass"].get("type", {}).get("name") == "Throw-in"


def throw_part(throw: dict, part: dict, index: int) -> tuple[dict, bool]:
    team = throw["team"]["name"]
    if part["owner"] != team:
        return {**part, "owner": team, "ordered": [throw], "owner_events": [throw], "first_owner": throw}, False
    ordered = [e for e in part["ordered"] if e["index"] >= index]
    owner_events = [e for e in ordered if e["team"]["name"] == team]
    return {**part, "ordered": ordered, "owner_events": owner_events, "first_owner": throw}, True


def opponent_shot_after_loss(period_events: list[dict], first: dict) -> bool:
    after = [e for e in period_events if e["index"] >= first["index"]]
    broken = next((e for e in after if break_of(e) is not None), None)
    clean = [e for e in after if broken is None or e["index"] < broken["index"]]
    live = live_elapsed(period_events, first)
    return any(
        e["team"]["name"] == first["team"]["name"]
        and e["type"]["name"] == "Shot"
        and live[e["id"]] <= MAIN_SHOT_WINDOW
        for e in clean
    )


def throw_row(events: list[dict], position: int, parts: list[dict], part_index: int) -> dict:
    throw = events[position]
    team = throw["team"]["name"]
    period_events = [e for e in events if e["period"] == throw["period"]]
    part, own_part = throw_part(throw, parts[part_index], throw["index"])
    following = (
        (parts[part_index + 1] if part_index + 1 < len(parts) else None) if own_part else parts[part_index]
    )
    live = live_elapsed(period_events, throw)
    outcome = retention_outcome(part, following, live, KEEP_SECONDS)
    x, y = throw["location"][:2]
    origin = third_of(x)
    phase = capped_phase(events, position)
    shots = [s for s in phase.shots if s["team"]["name"] == team]
    phase_points = [
        p for e in phase.events if e["team"]["name"] == team and (p := controlled_point(e)) is not None
    ]
    lost = outcome == "lost_in_play"
    shot_after_loss = opponent_shot_after_loss(period_events, following["first_owner"]) if lost else False
    detail = throw["pass"]
    completed = "outcome" not in detail
    direction = DIRECTION_GROUPS[direction_of(detail["angle"], detail["length"])]
    long_box = detail["length"] >= LONG_THROW_YARDS and delivered_to_box(throw)
    reached_final = (
        float(advance_of(part["owner_events"], team, live, REACH_THIRD_SECONDS)[0]) if x < FINAL_THIRD_X else np.nan
    )
    return {
        "event_id": throw["id"],
        "index": throw["index"],
        "period": throw["period"],
        "possession": throw["possession"],
        "clock": f"{throw['minute']}:{throw['second']:02d}",
        "x": x,
        "y": y,
        "origin_third": origin,
        "direction": direction,
        "length_m": round(detail["length"] * METRES_PER_YARD, 1),
        "completed": completed,
        "taker": throw["player"]["name"],
        "receiver": detail.get("recipient", {}).get("name") if completed else None,
        "long_box": long_box,
        "outcome_10s": outcome,
        "reach_final_third_15s": reached_final,
        "reach_box_phase": any(in_box(list(p)) for p in phase_points),
        "phase_end": phase.end_reason,
        "shots_phase": len(shots),
        "xg_phase": sum(s["shot"]["statsbomb_xg"] for s in shots),
        "lost_opp_shot_20s": shot_after_loss,
    }


def match_goals(events: list[dict]) -> list[dict]:
    goals = []
    for goal in events:
        kind = goal["type"]["name"]
        scored = kind == "Own Goal For" or (kind == "Shot" and goal["shot"]["outcome"]["name"] == "Goal")
        if not scored or goal["play_pattern"]["name"] != "From Throw In":
            continue
        throws = [
            (position, e)
            for position, e in enumerate(events)
            if is_throw_in(e)
            and e["period"] == goal["period"]
            and e["possession"] == goal["possession"]
            and e["index"] < goal["index"]
        ]
        record = {
            "scoring_team": goal["team"]["name"],
            "goal_clock": f"{goal['minute']}:{goal['second']:02d}",
            "goal_period": goal["period"],
            "scorer": goal.get("player", {}).get("name"),
            "throw_event_id": None,
        }
        if throws:
            position, throw = throws[-1]
            phase = capped_phase(events, position)
            record.update(
                throw_event_id=throw["id"],
                seconds_after_throw=round(seconds_since(goal, throw), 1),
                inside_phase=any(s["id"] == goal["id"] for s in phase.shots)
                or (kind == "Own Goal For" and any(e["id"] == goal["id"] for e in phase.events)),
                throw_by_scorer_team=throw["team"]["name"] == goal["team"]["name"],
            )
        goals.append(record)
    return goals


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    rows: list[dict] = []
    minutes: list[dict] = []
    goals: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        opponent_of = dict(zip(teams[match_id], reversed(teams[match_id])))
        scored = {team: goal_events(events, team) for team in opponent_of}
        parts = match_parts(events)
        part_of = {e["id"]: i for i, part in enumerate(parts) for e in part["ordered"]}
        for position, event in enumerate(events):
            if not is_throw_in(event) or event["period"] not in (*REGULAR_PERIODS, *EXTRA_TIME_PERIODS):
                continue
            team = event["team"]["name"]
            opponent = opponent_of[team]
            rows.append(
                {
                    "match_id": match_id,
                    "team": team,
                    "opponent": opponent,
                    "stage": stages[match_id],
                    "extra_time": event["period"] in EXTRA_TIME_PERIODS,
                    "state_team": state_of(goal_diff_before(scored[team], event["index"])),
                    "state_opponent": state_of(goal_diff_before(scored[opponent], event["index"])),
                    **throw_row(events, position, parts, part_of[event["id"]]),
                }
            )
        for team in opponent_of:
            for row in state_minutes(events, scored[team]):
                minutes.append({"match_id": match_id, "team": team, "stage": stages[match_id], **row})
        if TEAM in opponent_of:
            goals.extend({"match_id": match_id, **g} for g in match_goals(events))
    return pd.DataFrame(rows), pd.DataFrame(minutes), pd.DataFrame(goals)


def mean_of(series: pd.Series) -> tuple[float, int]:
    values = series.dropna().astype(float)
    return (float(values.mean()) if len(values) else np.nan, len(values))


def scaled(series: pd.Series, factor: float) -> tuple[float, int]:
    value, n = mean_of(series)
    return value * factor, n


def throw_metrics(data: pd.DataFrame, minutes: float) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if minutes > 0:
        out["throws_per_90"] = (len(data) / minutes * 90, len(data))
    if not len(data):
        return out
    for third in THIRDS:
        out[f"share_{third}_third"] = mean_of(data["origin_third"] == third)
    for direction in ("forward", "sideways", "backward"):
        out[f"share_{direction}"] = mean_of(data["direction"] == direction)
    final = data[data["origin_third"] == "final"]
    out["long_box_share_final_third"] = mean_of(final["long_box"])
    for label, cell in (("", data), *((f"_from_{t}", data[data["origin_third"] == t]) for t in THIRDS)):
        out[f"kept_10s{label}"] = mean_of(cell["outcome_10s"] == "kept")
        out[f"kept_or_won_restart_10s{label}"] = mean_of(cell["outcome_10s"].isin(("kept", "won_restart")))
        out[f"lost_in_play_10s{label}"] = mean_of(cell["outcome_10s"] == "lost_in_play")
        out[f"out_or_foul_against_10s{label}"] = mean_of(cell["outcome_10s"] == "out_or_foul_against")
    out["reach_final_third_15s"] = mean_of(data["reach_final_third_15s"])
    out["reach_box_phase"] = mean_of(data["reach_box_phase"])
    out["shots_per_100"] = scaled(data["shots_phase"], 100)
    out["xg_per_100"] = scaled(data["xg_phase"], 100)
    for third in ("middle", "final"):
        cell = data[data["origin_third"] == third]
        out[f"reach_box_phase_from_{third}"] = mean_of(cell["reach_box_phase"])
        out[f"shots_per_100_from_{third}"] = scaled(cell["shots_phase"], 100)
    own = data[data["origin_third"] == "own"]
    out["own_third_loss_then_opp_shot_20s"] = mean_of(own["lost_opp_shot_20s"])
    lost = own[own["outcome_10s"] == "lost_in_play"]
    out["own_third_opp_shot_20s_per_loss"] = mean_of(lost["lost_opp_shot_20s"])
    return out


def split_specs() -> list[tuple[str, str, bool]]:
    specs = [("all", "regular_time"), ("all", "extra_time")]
    specs += [("game_state", s) for s in GAME_STATES]
    specs += [("stage", s) for s in STAGES]
    specs += [("match", str(m)) for m in all_match_ids()]
    return specs


def slice_of(data: pd.DataFrame, split_type: str, value: str, state_column: str) -> pd.DataFrame:
    if split_type == "all" and value == "extra_time":
        return data[data["period"].isin(EXTRA_TIME_PERIODS)]
    regular = data[data["period"].isin(REGULAR_PERIODS)]
    if split_type == "game_state":
        return regular[regular[state_column] == value]
    if split_type == "stage":
        return regular[regular["stage"] == value]
    if split_type == "match":
        return regular[regular["match_id"] == int(value)]
    return regular


def build_summary(throws: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for split_type, value in split_specs():
        played = slice_of(minutes, split_type, value, "game_state").groupby("team")["minutes"].sum()
        for side, column in SIDES.items():
            data = slice_of(throws, split_type, value, f"state_{column}")
            groups = dict(tuple(data.groupby(column)))
            for team, team_minutes in played.items():
                cell = groups.get(team, data.iloc[0:0])
                for metric, (result, n) in throw_metrics(cell, float(team_minutes)).items():
                    if not np.isnan(result):
                        rows.append(
                            {
                                "split_type": split_type,
                                "split_value": value,
                                "team": team,
                                "metric": f"{side}_{metric}",
                                "value": result,
                                "n": n,
                                "minutes": float(team_minutes),
                            }
                        )
    table = add_reference(pd.DataFrame(rows))
    table["show"] = (table["split_type"] != "game_state") | (table["minutes"] >= 60.0)
    table = table[~((table["split_type"] == "match") & (table["team"] != TEAM))].copy()
    mask = table["split_type"] == "match"
    table.loc[mask, "split_value"] = table.loc[mask, "split_value"].astype(int).map(match_labels())
    columns = ["split_type", "split_value", "team", "metric", "value", "n", "minutes", "show"]
    return table[columns + ["mean_24", "median_24", "rank", "n_teams"]].reset_index(drop=True)


def build_adjusted(throws: pd.DataFrame) -> pd.DataFrame:
    regular = throws[throws["period"].isin(REGULAR_PERIODS)]
    rows = []
    for match_id, label in sorted(match_labels().items(), key=lambda item: item[1]):
        match = regular[regular["match_id"] == match_id]
        england = match[match["team"] == TEAM]
        opponent = england["opponent"].iloc[0]
        pairs = {
            "for": (england, regular[(regular["opponent"] == opponent) & (regular["team"] != TEAM)]),
            "against": (
                match[match["opponent"] == TEAM],
                regular[(regular["team"] == opponent) & (regular["opponent"] != TEAM)],
            ),
        }
        for side, (here, elsewhere) in pairs.items():
            other = throw_metrics(elsewhere, 0.0)
            for metric, (value, n) in throw_metrics(here, 0.0).items():
                reference, n_reference = other[metric]
                rows.append(
                    {
                        "match": label,
                        "opponent": opponent,
                        "metric": f"{side}_{metric}",
                        "vs_england": value,
                        "n_vs_england": n,
                        "other_matches": reference,
                        "n_other_matches": n_reference,
                        "difference": value - reference,
                    }
                )
    table = pd.DataFrame(rows)
    grouped = table.groupby("metric")["difference"]
    table["mean_difference"] = grouped.transform("mean")
    table["matches_below_own_level"] = grouped.transform(lambda d: int((d < 0).sum()))
    table["matches_above_own_level"] = grouped.transform(lambda d: int((d > 0).sum()))
    return table


def build_events(throws: pd.DataFrame, goals: pd.DataFrame) -> pd.DataFrame:
    england = throws[(throws["team"] == TEAM) | (throws["opponent"] == TEAM)].copy()
    england.insert(0, "match", england["match_id"].map(match_labels()))
    england.insert(1, "side", np.where(england["team"] == TEAM, "for", "against"))
    columns = ["throw_event_id", "scoring_team", "goal_clock", "scorer", "seconds_after_throw", "inside_phase"]
    linked = goals.dropna(subset=["throw_event_id"])[columns]
    england = england.merge(linked, left_on="event_id", right_on="throw_event_id", how="left")
    return england.drop(columns="throw_event_id").sort_values(["match", "index"])


def chart_overview(summary: pd.DataFrame) -> None:
    panels = (
        ("kept_10s", "Kept 10 s after the throw (%)", 100),
        ("lost_in_play_10s", "Lost in play within 10 s (%)", 100),
        ("reach_final_third_15s", "Reach final third in 15 s\nfrom own/middle third (%)", 100),
        ("reach_box_phase", "Reach box within phase (%)", 100),
        ("share_forward", "Thrown forward (%)", 100),
        ("long_box_share_final_third", "Long throw into box\n(% of final-third throws)", 100),
        ("shots_per_100", "Shots per 100 throw-ins", 1),
        ("xg_per_100", "xG per 100 throw-ins", 1),
    )
    total = summary[(summary["split_type"] == "all") & (summary["split_value"] == "regular_time")]
    figure, axes = plt.subplots(2, 4, figsize=(17, 9))
    for axis, (metric, title, factor) in zip(axes.flat, panels):
        for position, side in enumerate(SIDES):
            cell = total[total["metric"] == f"{side}_{metric}"]
            england = cell[cell["team"] == TEAM].iloc[0]
            others = cell[cell["team"] != TEAM]["value"] * factor
            axis.scatter(np.full(len(others), position), others, color="#bbbbbb", s=18)
            axis.scatter(position, england["value"] * factor, color="#c8102e", s=70, zorder=3)
            axis.hlines(england["mean_24"] * factor, position - 0.25, position + 0.25, color="#333333")
            axis.annotate(
                f"{england['value'] * factor:.{2 if metric == 'xg_per_100' else 1}f}\n{int(england['rank'])}/{int(england['n_teams'])}\nn={int(england['n'])}",
                (position + 0.3, england["value"] * factor),
                xytext=(0, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="#c8102e",
            )
        axis.set_xticks([0, 1], ["England throws", "Opponent throws\nv team"], fontsize=8)
        axis.set_xlim(-0.4, 1.7)
        axis.set_title(title, fontsize=10)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Throw-ins, regular time: England (red), other 23 teams (grey), 24-team mean (line). Rank 1 = highest value")
    figure.tight_layout()
    figure.savefig(OVERVIEW_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def chart_thirds(summary: pd.DataFrame) -> None:
    total = summary[
        (summary["split_type"] == "all") & (summary["split_value"] == "regular_time") & (summary["team"] == TEAM)
    ].set_index("metric")
    measures = (("kept_10s", "Kept 10 s (%)"), ("lost_in_play_10s", "Lost in play within 10 s (%)"))
    figure, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharey="row")
    positions = np.arange(len(THIRDS))
    for row, (metric, label) in enumerate(measures):
        for column, (side, title) in enumerate((("for", "England throws"), ("against", "Opponent throws v England"))):
            axis = axes[row, column]
            cells = total.reindex([f"{side}_{metric}_from_{t}" for t in THIRDS])
            for offset, field, name, colour in ((-0.19, "value", "England", "#c8102e"), (0.19, "mean_24", "24-team mean", "#999999")):
                bars = axis.bar(positions + offset, cells[field] * 100, width=0.36, color=colour, label=name)
                axis.bar_label(bars, fmt="%.0f", fontsize=8)
            axis.set_xticks(
                positions,
                [f"{t} third\nn={int(n)}, {int(r)}/{int(k)}" for t, n, r, k in zip(THIRDS, cells["n"], cells["rank"], cells["n_teams"])],
                fontsize=8,
            )
            axis.set_title(f"{title}: {label}", fontsize=10)
            axis.margins(y=0.15)
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("Throw-ins by third of origin (thirds from the thrower's side), regular time")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(THIRDS_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def player_table(events: pd.DataFrame) -> pd.DataFrame:
    england = events[(events["side"] == "for") & events["period"].isin(REGULAR_PERIODS)]
    frames = []
    for role in ("taker", "receiver"):
        grouped = england.dropna(subset=[role]).groupby(role)
        table = grouped.agg(
            throws=("event_id", "size"),
            kept_10s=("outcome_10s", lambda s: round((s == "kept").mean(), 2)),
            final_third=("origin_third", lambda s: int((s == "final").sum())),
        )
        frames.append(table.sort_values("throws", ascending=False).head(6).reset_index().assign(role=role))
    return pd.concat(frames, ignore_index=True)


def export() -> None:
    throws, minutes, goals = build_tables()
    summary = build_summary(throws, minutes)
    events = build_events(throws, goals)
    summary.to_csv(SUMMARY_FILE, index=False)
    build_consistency(summary).to_csv(CONSISTENCY_FILE, index=False)
    build_adjusted(throws).to_csv(ADJUSTED_FILE, index=False)
    events.to_csv(EVENTS_FILE, index=False)
    chart_overview(summary)
    chart_thirds(summary)
    print(events.groupby(["side", events["period"] > 2]).agg(n=("event_id", "size"), shots=("shots_phase", "sum")))
    print(goals.drop(columns="throw_event_id").to_string())
    print(player_table(events).to_string())


if __name__ == "__main__":
    export()
