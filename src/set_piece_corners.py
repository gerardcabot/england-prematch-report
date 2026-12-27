import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import VerticalPitch

from attacking_transition import match_labels
from build_up import PROCESSED_DIR, load_match, match_teams, stage_of
from download_data import all_match_ids
from england_positions import TEAM, display_names
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import EXTRA_TIME_PERIODS, REGULAR_PERIODS, STAGES, add_reference, state_minutes
from set_piece_common import (
    KEEPER_HOLDS,
    PITCH_WIDTH,
    capped_phase,
    delivered_to_box,
    delivery_position,
    delivery_zone,
    first_contact,
    is_short_corner,
    keeper_action,
    opponent_break,
    second_ball,
    seconds_since,
)
from set_pieces import end_point
from final_third_attack_360 import KEEPER_POSITION, triangle_contains

SUMMARY_FILE = PROCESSED_DIR / "set_piece_corners_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "set_piece_corners_consistency.csv"
ADJUSTED_FILE = PROCESSED_DIR / "set_piece_corners_opponent_adjusted.csv"
EVENTS_FILE = PROCESSED_DIR / "set_piece_corners_england_events.csv"
ZONE_CONTACTS_FILE = PROCESSED_DIR / "set_piece_corners_zone_contacts.csv"
CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
FOR_CHART = CHECKS_DIR / "set_piece_corners_deliveries.png"
COMPARE_CHART = CHECKS_DIR / "set_piece_corners_vs_tournament.png"

SIDES = {"for": "team", "against": "opponent"}
GAME_STATES = ("winning", "drawing", "losing")
EXCLUSIONS = {"excl_Spain": "Spain", "excl_Slovakia": "Slovakia"}
MIN_SHOW_MINUTES = 60.0
TECHNIQUES = ("Inswinging", "Outswinging", "Straight")
POSTS = ("near", "central", "far")
DEPTHS = ("six_yard", "beyond")
ZONE_GROUPS = ("other_matches", "england_for", "england_against")
SECOND_BALL_KEPT = ("attack_control", "out_for_attack")


def corner_row(events: list[dict], position: int, names: dict[str, str]) -> dict:
    start = events[position]
    team = start["team"]["name"]
    detail = start["pass"]
    phase = capped_phase(events, position)
    delivered = delivery_position(events, position)
    contact = first_contact(events, position)
    short = is_short_corner(start)
    zone = None if short else delivery_zone(start)
    end = end_point(start)
    delivery = start if delivered is None else events[delivered]
    delivery_end = end_point(delivery)
    mirrored = start["location"][1] >= PITCH_WIDTH / 2
    own_goals = [e for e in phase.events if e["type"]["name"] == "Own Goal For" and e["team"]["name"] == team]
    shots = phase.shots
    triangle = [
        sum(
            triangle_contains(tuple(p["location"][:2]), tuple(shot["location"][:2]))
            for p in shot["shot"]["freeze_frame"]
            if not p["teammate"] and p["position"]["name"] != KEEPER_POSITION
        )
        for shot in shots
        if shot["shot"].get("freeze_frame") is not None
    ]
    claims = [
        e
        for e in phase.events
        if e["type"]["name"] == "Goal Keeper"
        and e["team"]["name"] != team
        and keeper_action(e) in KEEPER_HOLDS | {"Punch"}
    ]
    fouls = [e for e in phase.events if e["type"]["name"] == "Foul Committed" and e["team"]["name"] == team]
    breakout = opponent_break(events, position)
    reach = None if breakout is None else breakout.reach_defensive_third_15s
    contact_point = None if contact is None else contact.attack_location
    return {
        "period": start["period"],
        "index": start["index"],
        "event_id": start["id"],
        "clock": f"{start['minute']}:{start['second']:02d}",
        "team": team,
        "taker": names.get(start["player"]["name"], start["player"]["name"]),
        "pitch_side": "right" if mirrored else "left",
        "height": detail["height"]["name"],
        "technique": detail.get("technique", {}).get("name"),
        "short": short,
        "to_box": delivered_to_box(start),
        "end_x": end[0],
        "end_y": end[1],
        "zone_post": None if zone is None else zone.post,
        "zone_depth": None if zone is None else zone.depth,
        "has_delivery": delivered is not None,
        "plot_x": delivery_end[0],
        "plot_y": PITCH_WIDTH - delivery_end[1] if mirrored else delivery_end[1],
        "contact_side": None if contact is None else contact.side,
        "contact_player": None if contact is None else names.get(contact.player, contact.player),
        "contact_kind": None if contact is None else contact.kind,
        "contact_aerial": None if contact is None else contact.aerial,
        "contact_x": None if contact_point is None else contact_point[0],
        "contact_y": None if contact_point is None else contact_point[1],
        "second_ball": second_ball(events, position, contact),
        "phase_end": phase.end_reason,
        "phase_seconds": phase.end_seconds,
        "shots": len(shots),
        "xg": sum(s["shot"]["statsbomb_xg"] for s in shots),
        "goals": sum(s["shot"]["outcome"]["name"] == "Goal" for s in shots) + len(own_goals),
        "shooters": "; ".join(names.get(s["player"]["name"], s["player"]["name"]) for s in shots),
        "shot_outcomes": "; ".join(s["shot"]["outcome"]["name"] for s in shots),
        "shot_seconds": "; ".join(f"{seconds_since(s, start):.1f}" for s in shots),
        "shot_xg": "; ".join(f"{s['shot']['statsbomb_xg']:.3f}" for s in shots),
        "triangle_shots": len(triangle),
        "triangle_defenders": sum(triangle),
        "keeper_claim": bool(claims),
        "attack_foul": bool(fouls),
        "fouler": "; ".join(names.get(e["player"]["name"], e["player"]["name"]) for e in fouls),
        "opp_shot_20s": breakout is not None and breakout.shot_20s,
        "opp_gain_in_third": breakout is not None and reach is None,
        "opp_reach_third_15s": breakout is not None and reach is not False,
    }


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    names: dict[str, str] = {}
    for team in sorted({t for pair in teams.values() for t in pair}):
        names |= display_names(team)
    rows: list[dict] = []
    minute_rows: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        opponents = dict(zip(teams[match_id], reversed(teams[match_id])))
        goals = {team: goal_events(events, team) for team in opponents}
        for team in opponents:
            minute_rows += [
                {**row, "match_id": match_id, "team": team, "stage": stages[match_id]}
                for row in state_minutes(events, goals[team])
            ]
        for position, event in enumerate(events):
            if event["type"]["name"] != "Pass" or event["pass"].get("type", {}).get("name") != "Corner":
                continue
            row = corner_row(events, position, names)
            opponent = opponents[row["team"]]
            rows.append(
                {
                    "match_id": match_id,
                    "stage": stages[match_id],
                    "opponent": opponent,
                    "state_team": state_of(goal_diff_before(goals[row["team"]], row["index"])),
                    "state_opponent": state_of(goal_diff_before(goals[opponent], row["index"])),
                    **row,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(minute_rows)


def share(series: pd.Series) -> tuple[float, int]:
    values = series.dropna().astype(float)
    return (float(values.mean()) if len(values) else np.nan, len(values))


def ratio(top: float, bottom: int) -> tuple[float, int]:
    return (top / bottom if bottom else np.nan, bottom)


def corner_metrics(data: pd.DataFrame, minutes: float) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if minutes > 0:
        out["corners_per_90"] = (len(data) / minutes * 90, len(data))
    if not len(data):
        return out
    out["short_share"] = share(data["short"])
    out["not_to_box_share"] = share(~data["to_box"])
    out["left_side_share"] = share(data["pitch_side"] == "left")
    zoned = data.dropna(subset=["zone_post"])
    for post in POSTS:
        out[f"zone_{post}_share"] = share(zoned["zone_post"] == post)
    out["zone_six_yard_share"] = share(zoned["zone_depth"] == "six_yard")
    delivered = data[~data["short"]]
    for technique in TECHNIQUES:
        out[f"{technique.lower()}_share"] = share(delivered["technique"] == technique)
    deliveries = data[data["has_delivery"]]
    contacts = deliveries.dropna(subset=["contact_side"])
    out["first_contact_attack_share"] = share(contacts["contact_side"] == "attack")
    out["first_contact_attack_share_all_deliveries"] = share(deliveries["contact_side"] == "attack")
    out["first_contact_aerial_share"] = share(contacts["contact_aerial"])
    loose = data.dropna(subset=["second_ball"])
    out["second_ball_kept_share"] = share(loose["second_ball"].isin(SECOND_BALL_KEPT))
    out["shots_per_corner"] = share(data["shots"])
    out["corners_with_shot_share"] = share(data["shots"] > 0)
    out["xg_per_corner"] = share(data["xg"])
    out["xg_per_shot"] = ratio(data["xg"].sum(), int(data["shots"].sum()))
    out["goals"] = (float(data["goals"].sum()), len(data))
    out["goals_per_corner"] = share(data["goals"])
    out["keeper_claim_share"] = share(data["keeper_claim"])
    out["defenders_in_triangle_per_shot"] = ratio(data["triangle_defenders"].sum(), int(data["triangle_shots"].sum()))
    out["opp_shot_20s_share"] = share(data["opp_shot_20s"])
    out["opp_reach_third_15s_share"] = share(data["opp_reach_third_15s"])
    out["attack_foul_share"] = share(data["attack_foul"])
    return out


def split_specs() -> list[tuple[str, str]]:
    specs = [("all", "regular_time"), ("all", "extra_time")]
    specs += [("sensitivity", key) for key in EXCLUSIONS]
    specs += [("game_state", s) for s in GAME_STATES]
    specs += [("stage", s) for s in STAGES]
    specs += [("match", str(m)) for m in all_match_ids()]
    return specs


def excluded_match(opponent: str) -> int:
    return next(m for m, pair in match_teams().items() if set(pair) == {TEAM, opponent})


def slice_of(data: pd.DataFrame, split_type: str, value: str, state_column: str) -> pd.DataFrame:
    if split_type == "all" and value == "extra_time":
        return data[data["period"].isin(EXTRA_TIME_PERIODS)]
    regular = data[data["period"].isin(REGULAR_PERIODS)]
    if split_type == "sensitivity":
        return regular[regular["match_id"] != excluded_match(EXCLUSIONS[value])]
    if split_type == "game_state":
        return regular[regular[state_column] == value]
    if split_type == "stage":
        return regular[regular["stage"] == value]
    if split_type == "match":
        return regular[regular["match_id"] == int(value)]
    return regular


def build_summary(corners: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for split_type, value in split_specs():
        played = slice_of(minutes, split_type, value, "game_state").groupby("team")["minutes"].sum()
        for side, column in SIDES.items():
            data = slice_of(corners, split_type, value, f"state_{column}")
            groups = dict(tuple(data.groupby(column)))
            for team, team_minutes in played.items():
                cell = groups.get(team, data.iloc[0:0])
                for metric, (result, n) in corner_metrics(cell, float(team_minutes)).items():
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
    table["show"] = (table["split_type"] != "game_state") | (table["minutes"] >= MIN_SHOW_MINUTES)
    table = table[~((table["split_type"] == "match") & (table["team"] != TEAM))].copy()
    mask = table["split_type"] == "match"
    table.loc[mask, "split_value"] = table.loc[mask, "split_value"].astype(int).map(match_labels())
    columns = ["split_type", "split_value", "team", "metric", "value", "n", "minutes", "show"]
    return table[columns + ["mean_24", "median_24", "rank", "n_teams"]].reset_index(drop=True)


def build_consistency(summary: pd.DataFrame) -> pd.DataFrame:
    england = summary[summary["team"] == TEAM]
    overall = england[(england["split_type"] == "all") & (england["split_value"] == "regular_time")].set_index("metric")
    matches = england[england["split_type"] == "match"].set_index(["metric", "split_value"])
    labels = sorted(match_labels().values())
    rows = []
    for metric in overall.index:
        side = metric.split("_")[0]
        value, mean = overall.loc[metric, "value"], overall.loc[metric, "mean_24"]
        with_corner = {label for name, label in matches.index if name == f"{side}_short_share"}
        metric_rows = []
        for label in labels:
            present = label in with_corner and (metric, label) in matches.index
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
        with_value = sum(not np.isnan(r["value"]) for r in metric_rows)
        rows.extend(
            {
                **r,
                "matches_same_side": same,
                "matches_with_value": with_value,
                "matches_with_corner": len(with_corner),
            }
            for r in metric_rows
        )
    return pd.DataFrame(rows)


def build_adjusted(corners: pd.DataFrame) -> pd.DataFrame:
    regular = corners[corners["period"].isin(REGULAR_PERIODS)]
    rows = []
    for match_id, label in sorted(match_labels().items(), key=lambda item: item[1]):
        match = regular[regular["match_id"] == match_id]
        opponent = next(t for t in match_teams()[match_id] if t != TEAM)
        pairs = {
            "for": (match[match["team"] == TEAM], regular[(regular["opponent"] == opponent) & (regular["team"] != TEAM)]),
            "against": (
                match[match["team"] == opponent],
                regular[(regular["team"] == opponent) & (regular["opponent"] != TEAM)],
            ),
        }
        for side, (here, elsewhere) in pairs.items():
            other = corner_metrics(elsewhere, 0.0)
            for metric, (value, n) in corner_metrics(here, 0.0).items():
                if metric == "goals" or np.isnan(value):
                    continue
                reference, n_reference = other.get(metric, (np.nan, 0))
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
    valid = table.dropna(subset=["difference"])
    weighted = (valid["difference"] * valid["n_vs_england"]).groupby(valid["metric"]).sum() / valid.groupby("metric")[
        "n_vs_england"
    ].sum()
    grouped = table.groupby("metric")["difference"]
    table["mean_difference"] = grouped.transform("mean")
    table["weighted_difference"] = table["metric"].map(weighted)
    table["matches_compared"] = grouped.transform("count")
    table["matches_below_own_level"] = grouped.transform(lambda d: int((d < 0).sum()))
    table["matches_above_own_level"] = grouped.transform(lambda d: int((d > 0).sum()))
    return table


def build_events(corners: pd.DataFrame) -> pd.DataFrame:
    england = corners[(corners["team"] == TEAM) | (corners["opponent"] == TEAM)].copy()
    england.insert(0, "match", england["match_id"].map(match_labels()))
    england.insert(1, "side", np.where(england["team"] == TEAM, "for", "against"))
    state = np.where(england["team"] == TEAM, england["state_team"], england["state_opponent"])
    england.insert(2, "england_game_state", state)
    return england.drop(columns=["state_team", "state_opponent"]).sort_values(["match", "index"])


def chart_deliveries(events: pd.DataFrame) -> None:
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_color="#999999", pad_bottom=1)
    figure, axes = pitch.draw(nrows=1, ncols=2, figsize=(14, 6.4))
    styles = (
        ("attack", "#1f5fbf", "o", "attacking team first contact"),
        ("defence", "#e07b00", "o", "defending team first contact"),
        ("none", "#777777", "x", "no touch before play stopped"),
        ("short", "#777777", "^", "short, no cross within 8 s"),
    )
    titles = {"for": "England corners", "against": "Corners against England"}
    for axis, side in zip(axes, ("for", "against")):
        cell = events[(events["side"] == side) & events["period"].isin(REGULAR_PERIODS)]
        kind = cell["contact_side"].fillna("none").where(cell["has_delivery"], "short")
        for key, colour, marker, label in styles:
            points = cell[kind == key]
            pitch.scatter(
                points["plot_x"],
                points["plot_y"],
                ax=axis,
                c=colour,
                marker=marker,
                s=90,
                alpha=0.85,
                label=f"{label}",
            )
        shots = cell[(cell["shots"] > 0) & cell["has_delivery"]]
        pitch.scatter(
            shots["plot_x"],
            shots["plot_y"],
            ax=axis,
            s=230,
            facecolors="none",
            edgecolors="#c8102e",
            linewidths=1.8,
            label="corner led to a shot",
        )
        axis.set_title(f"{titles[side]} (regular time, n={len(cell)})", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10)
    figure.suptitle(
        "Corner delivery end points, all mirrored to come from the left corner (cross end point after a short corner)",
        y=0.99,
    )
    figure.subplots_adjust(bottom=0.1, top=0.92, wspace=0.05)
    figure.savefig(FOR_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def chart_compare(summary: pd.DataFrame) -> None:
    panels = (
        ("short_share", "Short corners (%)", 100),
        ("first_contact_attack_share", "First contact won by\nattacking team (%)", 100),
        ("second_ball_kept_share", "Loose ball kept by\nattacking team (%)", 100),
        ("corners_with_shot_share", "Corners with a shot (%)", 100),
        ("xg_per_corner", "xG per corner", 1),
        ("keeper_claim_share", "Keeper claim or punch (%)", 100),
        ("opp_reach_third_15s_share", "Opponent reaches attacking\nteam's third in 15 s (%)", 100),
        ("attack_foul_share", "Attacking foul (%)", 100),
    )
    total = summary[(summary["split_type"] == "all") & (summary["split_value"] == "regular_time")]
    figure, axes = plt.subplots(2, 4, figsize=(17, 9.5))
    for axis, (metric, title, factor) in zip(axes.flat, panels):
        for position, side in enumerate(SIDES):
            cell = total[total["metric"] == f"{side}_{metric}"]
            england = cell[cell["team"] == TEAM].iloc[0]
            others = cell[cell["team"] != TEAM]["value"] * factor
            axis.scatter(np.full(len(others), position), others, color="#bbbbbb", s=18)
            axis.scatter(position, england["value"] * factor, color="#c8102e", s=70, zorder=3)
            axis.hlines(england["mean_24"] * factor, position - 0.22, position + 0.22, color="#333333")
            axis.annotate(
                f"{england['value'] * factor:.{3 if factor == 1 else 0}f}\n{int(england['rank'])}/{int(england['n_teams'])}\nn={int(england['n'])}",
                (position + 0.27, england["value"] * factor),
                va="center",
                fontsize=8,
                color="#c8102e",
            )
        axis.set_xticks([0, 1], ["England\ncorners", "Corners\nagainst"], fontsize=8)
        axis.set_xlim(-0.35, 1.75)
        axis.set_title(title, fontsize=10)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        "Corners, regular time: England (red), other 23 teams (grey), 24-team mean (line). Rank 1 = highest value"
    )
    figure.tight_layout()
    figure.savefig(COMPARE_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def zone_delivery_rows() -> pd.DataFrame:
    teams = match_teams()
    rows: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        for position, event in enumerate(events):
            if event["type"]["name"] != "Pass" or event["pass"].get("type", {}).get("name") != "Corner":
                continue
            delivered = delivery_position(events, position)
            if event["period"] not in REGULAR_PERIODS or delivered is None:
                continue
            zone = delivery_zone(events[delivered])
            if zone is None:
                continue
            if TEAM not in teams[match_id]:
                group = "other_matches"
            else:
                group = "england_for" if event["team"]["name"] == TEAM else "england_against"
            contact = first_contact(events, position)
            rows.append(
                {
                    "group": group,
                    "depth": zone.depth,
                    "post": zone.post,
                    "contact": contact is not None,
                    "contact_attack": contact is not None and contact.side == "attack",
                    "with_shot": bool(capped_phase(events, position).shots),
                }
            )
    return pd.DataFrame(rows)


def build_zone_contacts() -> pd.DataFrame:
    deliveries = zone_delivery_rows()
    splits = [("depth", depth, {"depth": depth}) for depth in DEPTHS]
    splits += [("post", post, {"post": post}) for post in POSTS]
    splits += [("depth_post", f"{depth}_{post}", {"depth": depth, "post": post}) for depth in DEPTHS for post in POSTS]
    rows: list[dict] = []
    for group in ZONE_GROUPS:
        for split_type, split_value, filters in splits:
            cell = deliveries[deliveries["group"] == group]
            for column, wanted in filters.items():
                cell = cell[cell[column] == wanted]
            contacts, attack = int(cell["contact"].sum()), int(cell["contact_attack"].sum())
            shots = int(cell["with_shot"].sum())
            rows.append(
                {
                    "group": group,
                    "split_type": split_type,
                    "split_value": split_value,
                    "deliveries": len(cell),
                    "contacts": contacts,
                    "contacts_attack": attack,
                    "contact_attack_share": ratio(attack, contacts)[0],
                    "corners_with_shot": shots,
                    "shot_share": ratio(shots, len(cell))[0],
                }
            )
    return pd.DataFrame(rows)


def export() -> None:
    corners, minutes = build_tables()
    summary = build_summary(corners, minutes)
    events = build_events(corners)
    summary.to_csv(SUMMARY_FILE, index=False)
    build_consistency(summary).to_csv(CONSISTENCY_FILE, index=False)
    build_adjusted(corners).to_csv(ADJUSTED_FILE, index=False)
    events.to_csv(EVENTS_FILE, index=False)
    build_zone_contacts().to_csv(ZONE_CONTACTS_FILE, index=False)
    chart_deliveries(events)
    chart_compare(summary)
    print(
        events.groupby("side").agg(
            n=("event_id", "size"),
            shots=("shots", "sum"),
            goals=("goals", "sum"),
            short=("short", "sum"),
            attack_control=("second_ball", lambda s: int((s == "attack_control").sum())),
            fouls=("attack_foul", "sum"),
        )
    )
    print("opp gain already in third", int(corners["opp_gain_in_third"].sum()), "of", len(corners))


if __name__ == "__main__":
    export()
