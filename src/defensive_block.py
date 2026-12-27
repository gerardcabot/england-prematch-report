from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mplsoccer import Pitch

from attacking_transition import OTHER_PLAY_PATTERN, is_in_play_start, live_elapsed, match_labels, match_parts
from build_up import (
    FINAL_THIRD_X,
    GAME_STATES,
    METRES_PER_YARD,
    PROCESSED_DIR,
    load_match,
    match_teams,
    stage_of,
    third_of,
)
from download_data import all_match_ids
from england_positions import DEFENSIVE_TYPES, TEAM
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    EXTRA_TIME_PERIODS,
    REGULAR_PERIODS,
    STAGES,
    START_THIRDS,
    add_reference,
    controlled_point,
    shots_summary,
    state_minutes,
)

SUMMARY_FILE = PROCESSED_DIR / "defensive_block_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "defensive_block_consistency.csv"
ENGLAND_FILE = PROCESSED_DIR / "defensive_block_england_possessions.csv"
ADJUSTED_FILE = PROCESSED_DIR / "defensive_block_opponent_adjusted.csv"
CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
FIRST_ACTIONS_CHART = CHECKS_DIR / "defensive_block_first_opposition.png"
SCATTER_CHART = CHECKS_DIR / "defensive_block_height_scatter.png"
MATCHES_CHART = CHECKS_DIR / "defensive_block_england_matches.png"

PITCH_LENGTH = 120.0
SET_PIECE_PATTERNS = frozenset({"From Corner", "From Free Kick"})
BALL_TYPES = ("Pass", "Carry")
MIN_SHOW_MINUTES = 60.0
TOTAL_LABEL = "regular_time"
MAIN_VARIANT = "main"


def is_offensive_foul(event: dict) -> bool:
    return event["type"]["name"] == "Foul Committed" and bool(event.get("foul_committed", {}).get("offensive"))


def is_tackle(event: dict) -> bool:
    return event["type"]["name"] == "Duel" and event["duel"].get("type", {}).get("name") == "Tackle"


def is_main_action(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Foul Committed":
        return not is_offensive_foul(event)
    return kind in ("Pressure", "Interception") or is_tackle(event)


def is_interception_pass(event: dict) -> bool:
    return event["type"]["name"] == "Pass" and event["pass"].get("type", {}).get("name") == "Interception"


ACTION_VARIANTS: dict[str, Callable[[dict], bool]] = {
    MAIN_VARIANT: is_main_action,
    "pressures_only": lambda e: e["type"]["name"] == "Pressure",
    "no_pressures": lambda e: is_main_action(e) and e["type"]["name"] != "Pressure",
    "defensive_types": lambda e: e["type"]["name"] in DEFENSIVE_TYPES and not is_offensive_foul(e),
    "interception_passes": lambda e: is_main_action(e) or is_interception_pass(e),
}


def suffix_of(variant: str) -> str:
    return "" if variant == MAIN_VARIANT else f"__{variant}"


def is_set_piece_against(event: dict, defending: str) -> bool:
    return event["possession_team"]["name"] != defending and event["play_pattern"]["name"] in SET_PIECE_PATTERNS


def action_rows(events: list[dict], keys: Callable, opponent_of: dict[str, str]) -> tuple[list[dict], list[dict]]:
    actions, ball = [], []
    for event in events:
        if "location" not in event or "team" not in event:
            continue
        acting = event["team"]["name"]
        flags = {name: rule(event) for name, rule in ACTION_VARIANTS.items()}
        if any(flags.values()):
            actions.append(
                {
                    **keys(acting, event),
                    "x": event["location"][0],
                    "set_piece": is_set_piece_against(event, acting),
                    **flags,
                }
            )
        if event["type"]["name"] in BALL_TYPES:
            defending = opponent_of[acting]
            ball.append(
                {
                    **keys(defending, event),
                    "x": PITCH_LENGTH - event["location"][0],
                    "set_piece": is_set_piece_against(event, defending),
                }
            )
    return actions, ball


def first_action(part: dict, following: dict | None, defending: str, rule: Callable[[dict], bool]) -> dict | None:
    during = next(
        (e for e in part["ordered"] if e["team"]["name"] == defending and "location" in e and rule(e)), None
    )
    if during is not None:
        return during
    if (
        following is None
        or following["period"] != part["period"]
        or following["owner"] != defending
        or not is_in_play_start(following)
    ):
        return None
    opening = following["first_owner"]
    if rule(opening) and (is_tackle(opening) or opening["type"]["name"] == "Interception"):
        return opening
    return None


def first_action_fields(part: dict, following: dict | None, defending: str) -> dict:
    row: dict = {}
    for variant, rule in ACTION_VARIANTS.items():
        suffix = suffix_of(variant)
        action = first_action(part, following, defending, rule)
        row[f"opposed{suffix}"] = action is not None
        row[f"first_x{suffix}"] = action["location"][0] if action else np.nan
        row[f"first_third{suffix}"] = third_of(action["location"][0]) if action else None
        if action is None:
            row[f"passes_before{suffix}"] = np.nan
            row[f"seconds_before{suffix}"] = np.nan
        else:
            own = part["ordered"]
            chain = own if any(e["id"] == action["id"] for e in own) else own + [action]
            elapsed = live_elapsed(chain, part["first_owner"])
            row[f"passes_before{suffix}"] = sum(
                1
                for e in part["owner_events"]
                if e["type"]["name"] == "Pass" and "outcome" not in e["pass"] and e["index"] < action["index"]
            )
            row[f"seconds_before{suffix}"] = max(elapsed[action["id"]], 0.0)
        if variant == MAIN_VARIANT:
            row.update(
                {
                    "first_y": action["location"][1] if action else np.nan,
                    "first_type": action["type"]["name"] if action else None,
                    "first_player": action.get("player", {}).get("name") if action else None,
                    "first_event_id": action["id"] if action else None,
                    "first_in_next_possession": bool(action) and action["possession"] != part["possession"],
                }
            )
    return row


def possession_row(part: dict, following: dict | None, defending: str) -> dict:
    owner_events = part["owner_events"]
    start_x = part["first_counted"]["location"][0]
    points = [p for p in map(controlled_point, owner_events) if p is not None]
    shot, xg = shots_summary(owner_events)
    set_piece = part["play_pattern"] in SET_PIECE_PATTERNS
    excluded = set_piece or part["play_pattern"] == OTHER_PLAY_PATTERN
    in_a2 = not excluded and third_of(start_x) == START_THIRDS[0]
    row = {
        "period": part["period"],
        "possession": part["possession"],
        "play_pattern": part["play_pattern"],
        "start_x": start_x,
        "start_third": third_of(start_x),
        "excluded": excluded,
        "in_a2": in_a2,
        "reaches_final_third": any(p[0] >= FINAL_THIRD_X for p in points),
        "ends_in_shot": shot,
        "np_xg": xg,
    }
    if in_a2:
        row.update(first_action_fields(part, following, defending))
    return row


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    actions: list[dict] = []
    ball: list[dict] = []
    possessions: list[dict] = []
    minutes: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        home, away = teams[match_id]
        opponent_of = {home: away, away: home}
        goals = {team: goal_events(events, team) for team in opponent_of}

        def keys(team: str, event: dict) -> dict:
            return {
                "match_id": match_id,
                "team": team,
                "opponent": opponent_of[team],
                "stage": stages[match_id],
                "period": event["period"],
                "game_state": state_of(goal_diff_before(goals[team], event["index"])),
            }

        new_actions, new_ball = action_rows(events, keys, opponent_of)
        actions.extend(new_actions)
        ball.extend(new_ball)
        parts = match_parts(events)
        for position, part in enumerate(parts):
            defending = opponent_of[part["owner"]]
            following = parts[position + 1] if position + 1 < len(parts) else None
            possessions.append(
                {**keys(defending, part["ordered"][0]), **possession_row(part, following, defending)}
            )
        for team in opponent_of:
            for row in state_minutes(events, goals[team]):
                minutes.append({"match_id": match_id, "team": team, "stage": stages[match_id], **row})
    return pd.DataFrame(actions), pd.DataFrame(ball), pd.DataFrame(possessions), pd.DataFrame(minutes)


def mean_of(series: pd.Series) -> tuple[float, int]:
    values = series.dropna()
    return (float(values.astype(float).mean()) if len(values) else np.nan, len(values))


def median_of(series: pd.Series) -> tuple[float, int]:
    values = series.dropna()
    return (float(values.astype(float).median()) if len(values) else np.nan, len(values))


def scaled(pair: tuple[float, int], factor: float) -> tuple[float, int]:
    return pair[0] * factor, pair[1]


def height_metrics(actions: pd.DataFrame, ball: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    variants = [(suffix_of(v), actions[actions[v] & ~actions["set_piece"]]) for v in ACTION_VARIANTS]
    variants.append(("__with_set_pieces", actions[actions[MAIN_VARIANT]]))
    for suffix, data in variants:
        x = data["x"]
        out[f"def_distance_mean_yards{suffix}"] = mean_of(x)
        out[f"def_distance_median_yards{suffix}"] = median_of(x)
        out[f"def_distance_mean_m{suffix}"] = scaled(mean_of(x), METRES_PER_YARD)
        out[f"def_distance_median_m{suffix}"] = scaled(median_of(x), METRES_PER_YARD)
        thirds = x.map(third_of)
        for third in START_THIRDS:
            out[f"action_share_{third}{suffix}"] = mean_of(thirds == third)
    for suffix, data, action_suffix in (
        ("", ball[~ball["set_piece"]], ""),
        ("__with_set_pieces", ball, "__with_set_pieces"),
    ):
        location = mean_of(data["x"])
        out[f"opp_ball_distance_mean_yards{suffix}"] = location
        out[f"opp_ball_distance_mean_m{suffix}"] = scaled(location, METRES_PER_YARD)
        difference = out[f"def_distance_mean_yards{action_suffix}"][0] - location[0]
        out[f"height_minus_ball_yards{suffix}"] = (difference, out[f"def_distance_mean_yards{action_suffix}"][1])
        out[f"height_minus_ball_m{suffix}"] = (
            difference * METRES_PER_YARD,
            out[f"def_distance_mean_yards{action_suffix}"][1],
        )
    return out


def first_opposition_metrics(data: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if not len(data):
        return out
    for variant in ACTION_VARIANTS:
        suffix = suffix_of(variant)
        opposed = data[f"opposed{suffix}"].astype(bool)
        out[f"a2_opposed_share{suffix}"] = mean_of(opposed)
        x = data[f"first_x{suffix}"]
        out[f"a2_first_x_median_yards{suffix}"] = median_of(x)
        out[f"a2_first_x_median_m{suffix}"] = scaled(median_of(x), METRES_PER_YARD)
        thirds = data.loc[opposed, f"first_third{suffix}"]
        for third in START_THIRDS:
            out[f"a2_first_share_{third}{suffix}"] = mean_of(thirds == third)
        for name in ("passes_before", "seconds_before"):
            out[f"a2_{name}_median{suffix}"] = median_of(data[f"{name}{suffix}"])
            out[f"a2_{name}_mean{suffix}"] = mean_of(data[f"{name}{suffix}"])
    return out


def progression_metrics(possessions: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    main = possessions[~possessions["excluded"]]
    groups = [("", main), ("_a2", main[main["in_a2"]]), ("__with_set_pieces", possessions)]
    groups += [(f"_start_{t}", main[main["start_third"] == t]) for t in START_THIRDS]
    for suffix, data in groups:
        out[f"opp_reach_final_third_share{suffix}"] = mean_of(data["reaches_final_third"])
        out[f"opp_shot_share{suffix}"] = mean_of(data["ends_in_shot"])
        out[f"opp_np_xg_per_possession{suffix}"] = mean_of(data["np_xg"])
    return out


def team_metrics(actions: pd.DataFrame, ball: pd.DataFrame, possessions: pd.DataFrame) -> dict[str, tuple[float, int]]:
    return {
        **height_metrics(actions, ball),
        **first_opposition_metrics(possessions[possessions["in_a2"]]),
        **progression_metrics(possessions),
    }


def split_specs() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]]:
    regular = lambda d: d["period"].isin(REGULAR_PERIODS)
    specs = [
        ("all", TOTAL_LABEL, regular),
        ("all", "extra_time", lambda d: d["period"].isin(EXTRA_TIME_PERIODS)),
    ]
    specs += [("game_state", s, lambda d, s=s: regular(d) & (d["game_state"] == s)) for s in GAME_STATES]
    specs += [("stage", s, lambda d, s=s: regular(d) & (d["stage"] == s)) for s in STAGES]
    specs += [("match", str(m), lambda d, m=m: regular(d) & (d["match_id"] == m)) for m in all_match_ids()]
    return specs


def build_summary(
    actions: pd.DataFrame, ball: pd.DataFrame, possessions: pd.DataFrame, minutes: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict] = []
    for split_type, split_value, keep in split_specs():
        sliced = [table[keep(table)] for table in (actions, ball, possessions)]
        by_team = [dict(tuple(table.groupby("team"))) for table in sliced]
        played = minutes[keep(minutes)].groupby("team")["minutes"].sum()
        for team in sorted(by_team[2]):
            own = [groups.get(team, table.iloc[0:0]) for groups, table in zip(by_team, sliced)]
            for metric, (value, n) in team_metrics(*own).items():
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
    table["show"] = (table["split_type"] != "game_state") | (table["minutes"] >= MIN_SHOW_MINUTES)
    match_mask = table["split_type"] == "match"
    labels = match_labels()
    table = table[~(match_mask & (table["team"] != TEAM))].copy()
    match_mask = table["split_type"] == "match"
    table.loc[match_mask, "split_value"] = table.loc[match_mask, "split_value"].astype(int).map(labels)
    return table[
        [
            "split_type",
            "split_value",
            "team",
            "metric",
            "value",
            "n",
            "minutes",
            "show",
            "mean_24",
            "median_24",
            "rank",
            "n_teams",
        ]
    ].reset_index(drop=True)


def total_rows(summary: pd.DataFrame) -> pd.DataFrame:
    return summary[(summary["split_type"] == "all") & (summary["split_value"] == TOTAL_LABEL)]


def build_consistency(summary: pd.DataFrame) -> pd.DataFrame:
    england = summary[summary["team"] == TEAM]
    overall = total_rows(england).set_index("metric")
    matches = england[england["split_type"] == "match"].set_index(["metric", "split_value"])
    labels = sorted(match_labels().values())
    rows = []
    for metric in overall.index:
        value, mean = overall.loc[metric, "value"], overall.loc[metric, "mean_24"]
        metric_rows = []
        for label in labels:
            present = (metric, label) in matches.index
            match_value = matches.loc[(metric, label), "value"] if present else np.nan
            metric_rows.append(
                {
                    "metric": metric,
                    "match": label,
                    "value": match_value,
                    "n": int(matches.loc[(metric, label), "n"]) if present else 0,
                    "england_overall": value,
                    "mean_24": mean,
                    "same_side": bool(present and np.sign(match_value - mean) == np.sign(value - mean)),
                }
            )
        same = sum(r["same_side"] for r in metric_rows)
        with_value = sum(r["n"] > 0 for r in metric_rows)
        rows.extend({**r, "matches_same_side": same, "matches_with_value": with_value} for r in metric_rows)
    return pd.DataFrame(rows)


def adjusted_values(ball: pd.DataFrame, possessions: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out = progression_metrics(possessions)
    location = mean_of(ball[~ball["set_piece"]]["x"])
    out["opp_ball_distance_mean_m"] = scaled(location, METRES_PER_YARD)
    return out


def build_adjusted(ball: pd.DataFrame, possessions: pd.DataFrame) -> pd.DataFrame:
    regular_ball = ball[ball["period"].isin(REGULAR_PERIODS)]
    regular = possessions[possessions["period"].isin(REGULAR_PERIODS)]
    labels = match_labels()
    rows = []
    for match_id, label in sorted(labels.items(), key=lambda item: item[1]):
        opponent = regular[(regular["match_id"] == match_id) & (regular["team"] == TEAM)]["opponent"].iloc[0]
        against_england = adjusted_values(
            regular_ball[(regular_ball["match_id"] == match_id) & (regular_ball["team"] == TEAM)],
            regular[(regular["match_id"] == match_id) & (regular["team"] == TEAM)],
        )
        elsewhere = adjusted_values(
            regular_ball[(regular_ball["opponent"] == opponent) & (regular_ball["team"] != TEAM)],
            regular[(regular["opponent"] == opponent) & (regular["team"] != TEAM)],
        )
        for metric, (value, n) in against_england.items():
            if "__" in metric:
                continue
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


def england_table(possessions: pd.DataFrame) -> pd.DataFrame:
    table = possessions[possessions["team"] == TEAM]
    keep = [c for c in table.columns if "__" not in c]
    return table[keep].rename(columns={"team": "defending_team"}).reset_index(drop=True)


def chart_first_opposition(possessions: pd.DataFrame) -> Figure:
    data = possessions[
        (possessions["team"] == TEAM) & possessions["period"].isin(REGULAR_PERIODS) & possessions["in_a2"]
    ]
    opposed = data[data["opposed"].astype(bool)]
    pitch = Pitch(pitch_type="statsbomb", line_color="#777777")
    figure, axis = pitch.draw(figsize=(11, 8))
    styles = {
        "Pressure": ("o", "#1f77b4"),
        "Duel": ("s", "#d62728"),
        "Interception": ("^", "#2ca02c"),
        "Foul Committed": ("X", "#9467bd"),
    }
    for kind, (marker, colour) in styles.items():
        cell = opposed[opposed["first_type"] == kind]
        label = "Tackle" if kind == "Duel" else kind
        pitch.scatter(
            cell["first_x"], cell["first_y"], ax=axis, marker=marker, color=colour, s=45, alpha=0.75,
            label=f"{label} ({len(cell)})",
        )
    for boundary in (40, 80):
        axis.vlines(boundary, -3, 80, color="#999999", linestyle=":", linewidth=1)
    for centre, third in zip((20, 60, 100), START_THIRDS):
        share = (opposed["first_third"] == third).mean()
        axis.text(centre, -2, f"{third} third: {share:.0%}", ha="center", va="bottom", fontsize=10)
    median = opposed["first_x"].median()
    axis.vlines(median, 0, 80, color="#000000", linewidth=1.5)
    axis.text(60, 83.5, "England attacks \u2192   (England goal line on the left)", ha="center", va="top", fontsize=10)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False)
    axis.set_title(
        "England first opposition to opponent build-ups from their own third, regular time\n"
        f"{len(opposed)} of {len(data)} possessions opposed; black line = median, "
        f"{median * METRES_PER_YARD:.0f} m from England's goal line",
        fontsize=11,
        pad=18,
    )
    figure.savefig(FIRST_ACTIONS_CHART, dpi=130, bbox_inches="tight")
    return figure


def place_labels(figure: Figure, axis: plt.Axes, points: pd.DataFrame) -> None:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    taken = [
        axis.transData.transform((x, y)) for x, y in zip(points["ball"], points["height"])
    ]
    boxes = [matplotlib.transforms.Bbox.from_bounds(px - 4, py - 4, 8, 8) for px, py in taken]
    offsets = [
        (dx * radius, dy * radius)
        for radius in (6, 9, 12, 16, 20, 26, 34, 44, 56)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (2, 1), (-2, 1), (2, -1), (-2, -1))
    ]
    for team, row in points.loc[sorted(points.index, key=lambda t: t != TEAM)].iterrows():
        for dx, dy in offsets:
            label = axis.annotate(
                team,
                (row["ball"], row["height"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right" if dx < 0 else "center",
                va="bottom" if dy > 0 else "top" if dy < 0 else "center",
                fontsize=8,
                fontweight="bold" if team == TEAM else "normal",
                arrowprops={"arrowstyle": "-", "color": "#bbbbbb", "lw": 0.6} if max(abs(dx), abs(dy)) > 12 else None,
            )
            label.update_positions(renderer)
            box = matplotlib.text.Text.get_window_extent(label, renderer)
            if not any(box.overlaps(other) for other in boxes):
                boxes.append(box)
                break
            label.remove()
        else:
            raise ValueError(f"no free label position for {team}")


def chart_scatter(summary: pd.DataFrame) -> Figure:
    total = total_rows(summary)
    points = pd.DataFrame(
        {
            "ball": total[total["metric"] == "opp_ball_distance_mean_m"].set_index("team")["value"],
            "height": total[total["metric"] == "def_distance_mean_m"].set_index("team")["value"],
        }
    )
    figure, axis = plt.subplots(figsize=(12, 9))
    england = points.index == TEAM
    axis.scatter(points.loc[~england, "ball"], points.loc[~england, "height"], color="#888888", s=35)
    axis.scatter(points.loc[england, "ball"], points.loc[england, "height"], color="#d62728", s=70)
    axis.axvline(points["ball"].mean(), color="#999999", linestyle="--", linewidth=0.8)
    axis.axhline(points["height"].mean(), color="#999999", linestyle="--", linewidth=0.8)
    axis.margins(0.1)
    axis.set_xlabel(
        "Opponents' mean on-ball location, metres from the defending team's goal line (higher = ball kept further away)"
    )
    axis.set_ylabel("Defensive distance, metres from own goal line (higher = defends higher)")
    axis.set_title("How high each team defends vs where its opponents have the ball, Euro 2024, regular time")
    place_labels(figure, axis, points)
    figure.savefig(SCATTER_CHART, dpi=130, bbox_inches="tight")
    return figure


def chart_matches(summary: pd.DataFrame) -> Figure:
    panels = (
        ("def_distance_mean_m", "Defensive distance (m from own goal line)", 1.0),
        ("opp_ball_distance_mean_m", "Opponents' ball location (m from England goal line)", 1.0),
        ("a2_first_share_final", "First opposition in the final third (%)", 100.0),
        ("opp_reach_final_third_share", "Opponent possessions reaching final third (%)", 100.0),
    )
    england = summary[summary["team"] == TEAM]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for axis, (metric, title, factor) in zip(axes.flat, panels):
        matches = england[(england["split_type"] == "match") & (england["metric"] == metric)].sort_values("split_value")
        total = total_rows(england).set_index("metric").loc[metric]
        labels = [label.split(" ", 1)[1] for label in matches["split_value"]]
        values = matches["value"] * factor
        axis.bar(labels, values, color="#4c72b0")
        for position, (value, n) in enumerate(zip(values, matches["n"])):
            axis.text(position, value / 2, f"{value:.0f}\nn={n}", ha="center", va="center", color="white", fontsize=8)
        axis.axhline(total["value"] * factor, color="#d62728", linewidth=1.2, label="England total")
        axis.axhline(total["mean_24"] * factor, color="#000000", linestyle="--", linewidth=1.2, label="24-team mean")
        axis.set_title(title, fontsize=10)
        axis.set_ylim(0, max(values.max(), total["mean_24"] * factor) * 1.12)
        axis.tick_params(axis="x", rotation=35)
    handles, names = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("England match by match, regular time (matches in date order)")
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    figure.savefig(MATCHES_CHART, dpi=130, bbox_inches="tight")
    return figure


def export() -> None:
    actions, ball, possessions, minutes = build_tables()
    summary = build_summary(actions, ball, possessions, minutes)
    summary.to_csv(SUMMARY_FILE, index=False)
    build_consistency(summary).to_csv(CONSISTENCY_FILE, index=False)
    build_adjusted(ball, possessions).to_csv(ADJUSTED_FILE, index=False)
    england_table(possessions).to_csv(ENGLAND_FILE, index=False)
    for chart in (chart_first_opposition(possessions), chart_scatter(summary), chart_matches(summary)):
        plt.close(chart)


if __name__ == "__main__":
    export()
