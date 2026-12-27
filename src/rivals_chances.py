import json
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import VerticalPitch

from build_up import FINAL_THIRD_X, HALFWAY_X, PROCESSED_DIR, is_long_wyscout, load_match, match_teams
from download_data import RAW_DIR, all_match_ids
from england_positions import TEAM
from final_third_attack import SET_PIECE_PATTERNS, SHOTS_FILE, is_through_ball, pass_type_name
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import POSSESSIONS_FILE, REGULAR_PERIODS, RESTART_PASS_TYPES
from possession_style_extras import lane_name
from rivals_common import (
    HIGHER,
    RIVAL_NAMES,
    RIVALS,
    block_chance,
    compare_rivals,
    load_possessions,
    per_match,
    verdict,
)

CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
LIST_FILE = PROCESSED_DIR / "rivals_chances_list.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "rivals_chances_definitions.csv"
COMPARISON_FILE = PROCESSED_DIR / "rivals_chances_comparison.csv"
VERDICT_FILE = PROCESSED_DIR / "rivals_chances_verdict.csv"
CHANCE_FILE = PROCESSED_DIR / "rivals_chances_chance.csv"
RECOVERY_FILE = PROCESSED_DIR / "rivals_chances_recovery_yield.csv"
CHART_FILE = CHECKS_DIR / "rivals_chances.png"

FAST_SECONDS = 15.0
LOOKBACK_SECONDS = 10.0
LONG_POSSESSION_PASSES = 10
LONG_POSSESSION_SENSITIVITY = (8, 12)
SHORT_BUILD_PASSES = 3
OVERLOAD_RADIUS = 15.0
FAR_POST_Y = (36.0, 44.0)
GOAL_X = 120.0
TOP_CHANCES = 6
KEYS = ["match_id", "team", "period", "possession"]

FEATURES: dict[str, str] = {
    "entry_wide": "First final-third entry of the possession (completed open-play pass, carry or completed dribble from x<80 to x>=80) ends in a wide lane (y<18 or y>=62). Own definition, repo lanes.",
    "entry_inside": "Same first entry ends in a half-space or the centre (18<=y<62). Own definition.",
    "entry_pass": "First final-third entry is a completed open-play pass. Own definition.",
    "entry_carry": "First final-third entry is a carry or completed dribble. Own definition.",
    "switch": "Possession has a completed pass with the StatsBomb switch flag (more than 40 yards across the pitch).",
    "cross": "Possession has a pass with the StatsBomb cross flag, not a restart, completed or not.",
    "cutback": "Possession has a pass with the StatsBomb cut_back flag, completed or not.",
    "through_ball": "Possession has a pass with StatsBomb technique Through Ball, completed or not.",
    "fast_attack": "Possession starts in own half (x<60) and has a controlled ball at x>=80 within 15 s. Borrowed window: Hudl Counter Attacking Shots.",
    "recovery_start": "Open-play regain: not started by a restart pass or a set-piece/Other pattern (repo open_play_regain).",
    "long_ball": "Possession has an open-play pass longer than Wyscout long-pass limits (25 m high, 45 m otherwise).",
    "long_possession": "At least 10 pass attempts in the possession (convention; sensitivity 8 and 12).",
}
HYPOTHESES: dict[str, str] = {
    "h_switch_under_pressure": "Completed switch from x<80 by a passer under_pressure (switches against the press).",
    "h_direct_after_short": "Open-play Wyscout long pass after 3 or more completed non-long open-play passes in the possession.",
    "h_far_post_cross": "Cross from a wide lane ending beyond the far post (end y outside 36-44 on the other side), x>=102.",
    "h_overload_far_post": "Far-post cross where the 360 frame has at least as many attackers (with passer) as defenders within 15 yards of the passer. Radius is a convention.",
}
SENSITIVITY = {f"long_possession_{limit}": f"At least {limit} pass attempts." for limit in LONG_POSSESSION_SENSITIVITY}
TOTALS = {
    "total_shot_possession_share": "Share of possessions ending in a non-penalty shot.",
    "total_npxg_per_100": "Non-penalty xG per 100 possessions.",
    "total_final_third_share": "Share of possessions reaching the final third.",
}
LANE_COLOURS = {
    "wide_left": "#1f77b4",
    "half_space_left": "#17becf",
    "centre": "#d62728",
    "half_space_right": "#ff7f0e",
    "wide_right": "#9467bd",
    "no_entry": "#7f7f7f",
}


def event_seconds(event: dict) -> float:
    hours, minutes, seconds = event["timestamp"].split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def end_point(event: dict) -> list[float] | None:
    kind = event["type"]["name"]
    if kind == "Pass" and "outcome" not in event["pass"]:
        return event["pass"]["end_location"][:2]
    if kind == "Carry":
        return event["carry"]["end_location"][:2]
    if kind == "Dribble" and event["dribble"]["outcome"]["name"] == "Complete":
        return event["location"][:2]
    return None


def is_open_pass(event: dict) -> bool:
    return event["type"]["name"] == "Pass" and pass_type_name(event["pass"]) not in RESTART_PASS_TYPES


def is_long_pass(event: dict) -> bool:
    return is_long_wyscout(event["pass"]["length"], event["pass"]["height"]["name"])


def first_entry(owner: list[dict]) -> tuple[str, str, float] | None:
    previous: list[float] | None = None
    for event in owner:
        kind = event["type"]["name"]
        end = end_point(event)
        start = previous if kind == "Dribble" else event.get("location")
        if end is not None and start is not None and start[0] < FINAL_THIRD_X <= end[0]:
            if kind != "Pass" or is_open_pass(event):
                return ("pass" if kind == "Pass" else "carry", lane_name(end[1]), event_seconds(event))
        previous = end or event.get("location") or previous
    return None


@lru_cache(maxsize=8)
def frames_of(match_id: int) -> dict[str, list[dict]]:
    path = RAW_DIR / "three-sixty" / f"{match_id}.json"
    return {frame["event_uuid"]: frame["freeze_frame"] for frame in json.loads(path.read_text(encoding="utf-8"))}


def is_far_post_cross(event: dict) -> bool:
    if not is_open_pass(event) or not event["pass"].get("cross"):
        return False
    start_y, end = event["location"][1], event["pass"]["end_location"]
    wide = lane_name(start_y).startswith("wide")
    beyond = end[1] > FAR_POST_Y[1] if start_y < 40 else end[1] < FAR_POST_Y[0]
    return wide and beyond and end[0] >= 102


def has_overload(match_id: int, event: dict) -> bool:
    frame = frames_of(match_id).get(event["id"])
    if frame is None:
        return False
    x, y = event["location"][:2]
    near = [p for p in frame if (p["location"][0] - x) ** 2 + (p["location"][1] - y) ** 2 <= OVERLOAD_RADIUS**2]
    attackers = sum(p["teammate"] for p in near)
    return attackers >= len(near) - attackers


def possession_features(match_id: int, owner: list[dict], start: float) -> dict[str, bool]:
    passes = [e for e in owner if e["type"]["name"] == "Pass"]
    open_passes = [e for e in passes if is_open_pass(e)]
    entry = first_entry(owner)
    short = 0
    direct = False
    for event in open_passes:
        long = is_long_pass(event)
        if long and short >= SHORT_BUILD_PASSES:
            direct = True
        if not long and "outcome" not in event["pass"]:
            short += 1
    reach = [event_seconds(e) for e in owner if (end_point(e) or [0])[0] >= FINAL_THIRD_X]
    first_x = owner[0].get("location", [HALFWAY_X])[0] if owner else HALFWAY_X
    far = [e for e in open_passes if is_far_post_cross(e)]
    return {
        "entry_wide": entry is not None and entry[1].startswith("wide"),
        "entry_inside": entry is not None and not entry[1].startswith("wide"),
        "entry_pass": entry is not None and entry[0] == "pass",
        "entry_carry": entry is not None and entry[0] == "carry",
        "switch": any(e["pass"].get("switch") and "outcome" not in e["pass"] for e in passes),
        "cross": any(e["pass"].get("cross") for e in open_passes),
        "cutback": any(e["pass"].get("cut_back") for e in passes),
        "through_ball": any(is_through_ball(e["pass"]) for e in passes),
        "fast_attack": first_x < HALFWAY_X and bool(reach) and min(reach) - start <= FAST_SECONDS,
        "long_ball": any(is_long_pass(e) for e in open_passes),
        "h_switch_under_pressure": any(
            e["pass"].get("switch") and "outcome" not in e["pass"] and e.get("under_pressure") and e["location"][0] < FINAL_THIRD_X
            for e in passes
        ),
        "h_direct_after_short": direct,
        "h_far_post_cross": bool(far),
        "h_overload_far_post": any(has_overload(match_id, e) for e in far),
    }


def feature_table() -> pd.DataFrame:
    base = load_possessions()
    base = base[base["owned"]].reset_index(drop=True)
    style = pd.read_csv(POSSESSIONS_FILE)[KEYS + ["open_play_regain", "n_passes"]]
    base = base.merge(style, on=KEYS, how="left", validate="one_to_one")
    rows = []
    for match_id in all_match_ids():
        grouped: dict[tuple[str, int, int], list[dict]] = {}
        for event in sorted(load_match(match_id), key=lambda e: e["index"]):
            grouped.setdefault((event["possession_team"]["name"], event["period"], event["possession"]), []).append(event)
        for (team, period, possession), events in grouped.items():
            if period not in REGULAR_PERIODS:
                continue
            owner = [e for e in events if e["team"]["name"] == team]
            row = {"match_id": match_id, "team": team, "period": period, "possession": possession}
            rows.append(row | possession_features(match_id, owner, event_seconds(events[0])))
    table = base.merge(pd.DataFrame(rows), on=KEYS, how="left", validate="one_to_one")
    for name in [c for c in FEATURES | HYPOTHESES if c in table.columns]:
        table[name] = table[name].fillna(False).astype(bool)
    table["recovery_start"] = table["open_play_regain"].fillna(False).astype(bool)
    table["long_possession"] = table["n_passes"] >= LONG_POSSESSION_PASSES
    for limit in LONG_POSSESSION_SENSITIVITY:
        table[f"long_possession_{limit}"] = table["n_passes"] >= limit
    return table


def metric_rows(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    sets: dict[str, str] = {}
    frames = []
    groups = (("main", FEATURES), ("sensitivity", SENSITIVITY), ("hypothesis", HYPOTHESES))
    for group, features in groups:
        for name in features:
            data = table.assign(
                flag=table[name].astype(float),
                flag_xg=100 * table["np_xg"] * table[name],
                flag_shot=(table["ends_in_shot"] & table[name]).astype(float),
            )
            for metric, numerator, denominator, label in (
                (f"freq_{name}", "flag", None, group),
                (f"npxg100_{name}", "flag_xg", None, group),
                (f"yield_{name}", "flag_shot", "flag", "base_rate"),
            ):
                frames.append(per_match(data, metric, numerator, HIGHER, denominator))
                sets[metric] = label
    totals = table.assign(
        shot=table["ends_in_shot"].astype(float), xg100=100 * table["np_xg"], final=table["reaches_final_third"].astype(float)
    )
    for metric, numerator in zip(TOTALS, ("shot", "xg100", "final")):
        frames.append(per_match(totals, metric, numerator, HIGHER))
        sets[metric] = "main"
    return pd.concat(frames, ignore_index=True), sets


def leave_one_out(comparison: pd.DataFrame) -> pd.DataFrame:
    out = []
    for metric, data in comparison.groupby("metric", sort=False):
        values = data.set_index("rival")["difference"].dropna()
        means = {rival: values.drop(rival).mean() for rival in values.index}
        sign = values.mean() > 0
        out.append(
            {
                "metric": metric,
                "loo_mean_min": min(means.values()),
                "loo_mean_max": max(means.values()),
                "flips_without": "|".join(r for r, v in means.items() if (v > 0) != sign),
            }
        )
    return pd.DataFrame(out)


def recovery_yield(rows: pd.DataFrame) -> pd.DataFrame:
    data = rows[rows["team"].isin(RIVAL_NAMES)]
    england = data["match_id"] == data["team"].map({r: i.match_id for r, i in RIVALS.items()})
    data = data.assign(sample=england.map({True: "vs_england", False: "other"}))
    out = []
    for rival in (*RIVAL_NAMES, "pooled"):
        part = data if rival == "pooled" else data[data["team"] == rival]
        for sample in ("vs_england", "other"):
            totals = part[part["sample"] == sample].groupby("metric")["numerator"].sum()
            recoveries = totals["freq_recovery_start"]
            shots = totals["yield_recovery_start"]
            xg100 = totals["npxg100_recovery_start"]
            out.append(
                {
                    "rival": rival,
                    "sample": sample,
                    "recovery_possessions": int(recoveries),
                    "ending_in_shot": int(shots),
                    "np_xg": xg100 / 100,
                    "shot_share": shots / recoveries if recoveries else None,
                    "np_xg_per_100_recoveries": xg100 / recoveries if recoveries else None,
                    "status": "post-hoc",
                }
            )
    return pd.DataFrame(out)


def definitions(table: pd.DataFrame) -> pd.DataFrame:
    england = table[[m == RIVALS[t].match_id if t in RIVALS else False for m, t in zip(table["match_id"], table["team"])]]
    out = []
    for group, features in (("main", FEATURES), ("sensitivity", SENSITIVITY), ("hypothesis", HYPOTHESES)):
        for name, text in features.items():
            part = england[england[name]]
            shots = int(part["ends_in_shot"].sum())
            out.append(
                {
                    "feature": name,
                    "set": group,
                    "direction": HIGHER,
                    "definition": text,
                    "vs_england_possessions": len(part),
                    "vs_england_with_shot": shots,
                    "vs_england_without_shot": len(part) - shots,
                    "vs_england_share_without_shot": 1 - shots / len(part) if len(part) else None,
                    "vs_england_np_xg": part["np_xg"].sum(),
                }
            )
    for name, text in TOTALS.items():
        out.append({"feature": name, "set": "main", "direction": HIGHER, "definition": text, "vs_england_possessions": len(england)})
    clear = "StatsBomb Clear Shots: 'Shots generated when only the opponent's goalkeeper was in between shot-taker and goal. (Within a cone between the shot-taker and the goalposts.)' Computed from shot.freeze_frame."
    out.append({"feature": "clear_shot", "set": "list", "definition": clear})
    last = f"Flags in the {int(LOOKBACK_SECONDS)} s before the shot, same possession; last_action is the latest of them."
    out.append({"feature": "last_action", "set": "list", "definition": last})
    return pd.DataFrame(out)


def in_cone(point: list[float], shot: list[float]) -> bool:
    x, y = point[:2]
    sx, sy = shot[:2]
    corners = ((sx, sy), (GOAL_X, FAR_POST_Y[0]), (GOAL_X, FAR_POST_Y[1]))
    signs = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        signs.append((bx - ax) * (y - ay) - (by - ay) * (x - ax))
    return all(s >= 0 for s in signs) or all(s <= 0 for s in signs)


def clear_shot(event: dict) -> bool | None:
    frame = event["shot"].get("freeze_frame")
    if frame is None:
        return None
    blockers = [p for p in frame if not p["teammate"] and in_cone(p["location"], event["location"])]
    return len(blockers) == 1 and blockers[0]["position"]["name"] == "Goalkeeper"


def last_actions(shot: dict, chain: list[dict], team: str) -> tuple[str, list[str]]:
    now = event_seconds(shot)
    window = [e for e in chain if e["index"] < shot["index"] and now - event_seconds(e) <= LOOKBACK_SECONDS]
    hits: list[str] = []
    for event in window:
        kind = event["type"]["name"]
        if event["team"]["name"] != team:
            continue
        if kind == "Pass":
            details = event["pass"]
            for flag, label in (("cross", "cross"), ("cut_back", "cutback"), ("switch", "switch")):
                if details.get(flag):
                    hits.append(label)
            if is_through_ball(details):
                hits.append("through_ball")
        elif kind == "Carry" and event["carry"]["end_location"][0] - event["location"][0] >= 0:
            hits.append("carry")
        elif kind == "Shot":
            hits.append("rebound")
        elif kind in ("Ball Recovery", "Interception") or (kind == "Duel" and event.get("duel", {}).get("type", {}).get("name") == "Tackle"):
            hits.append("recovery")
    return (hits[-1] if hits else "none"), sorted(set(hits))


def lost_by(events: list[dict], start_index: int) -> str | None:
    previous = [e for e in events if e["index"] < start_index and e["team"]["name"] == TEAM and e["type"]["name"] in ("Pass", "Miscontrol", "Dispossessed", "Dribble", "Carry", "Ball Receipt*")]
    if not previous:
        return None
    event = previous[-1]
    kind = event["type"]["name"]
    failed = (
        kind in ("Miscontrol", "Dispossessed")
        or (kind == "Pass" and "outcome" in event["pass"])
        or (kind == "Dribble" and event["dribble"]["outcome"]["name"] == "Incomplete")
    )
    return f"{event['player']['name']} ({kind})" if failed else None


def shot_list() -> pd.DataFrame:
    shots = pd.read_csv(SHOTS_FILE)
    shots = shots[(shots["opponent"] == TEAM) & ~shots["penalty"] & shots["team"].isin(RIVAL_NAMES)]
    style = pd.read_csv(POSSESSIONS_FILE)
    out = []
    for shot in shots.itertuples():
        events = sorted(load_match(shot.match_id), key=lambda e: e["index"])
        event = next(e for e in events if e["index"] == shot.index)
        chain = [e for e in events if e["possession"] == shot.possession and e["period"] == shot.period]
        owner_name = chain[0]["possession_team"]["name"]
        owner = [e for e in chain if e["team"]["name"] == shot.team]
        entry = first_entry([e for e in owner if e["index"] <= shot.index])
        goals = goal_events(load_match(shot.match_id), shot.team)
        row = style[(style["match_id"] == shot.match_id) & (style["team"] == shot.team) & (style["period"] == shot.period) & (style["possession"] == shot.possession)]
        regain = bool(row["open_play_regain"].iloc[0]) if len(row) else False
        last, flags = last_actions(event, chain, shot.team)
        lane = entry[1] if entry else "no_entry"
        opening = chain[0]
        beaten = sorted({e["player"]["name"] for e in chain if e["type"]["name"] == "Dribbled Past" and e["team"]["name"] == TEAM and e["index"] <= shot.index})
        out.append(
            {
                "rival": shot.team,
                "match_id": shot.match_id,
                "period": shot.period,
                "extra_time": shot.extra_time,
                "minute": event["minute"],
                "second": event["second"],
                "score_state": state_of(goal_diff_before(goals, event["index"])),
                "xg": shot.xg,
                "outcome": shot.outcome,
                "goal": shot.goal,
                "body_part": shot.body_part,
                "x": shot.x,
                "y": shot.y,
                "clear_shot": clear_shot(event),
                "set_piece_owned": shot.play_pattern in SET_PIECE_PATTERNS,
                "play_pattern": shot.play_pattern,
                "possession_of": owner_name,
                "start_event": opening["type"]["name"],
                "start_team": opening["team"]["name"],
                "start_zone": row["start_third"].iloc[0] if len(row) else None,
                "open_play_regain": regain,
                "seconds_in_possession": round(event_seconds(event) - event_seconds(opening), 1),
                "passes_in_possession": sum(e["type"]["name"] == "Pass" and e["index"] < shot.index for e in owner),
                "entry_method": entry[0] if entry else None,
                "entry_lane_attacker": lane,
                "entry_side_england": {"wide_left": "England right", "half_space_left": "England right half-space", "centre": "centre", "half_space_right": "England left half-space", "wide_right": "England left"}.get(lane),
                "last_action_10s": last,
                "actions_10s": "|".join(flags),
                "shooter": shot.player,
                "assister": shot.assister,
                "assist_type": shot.assist_type,
                "england_lost_ball_before": lost_by(events, opening["index"]) if regain else None,
                "england_dribbled_past": "|".join(beaten) or None,
                "index": shot.index,
            }
        )
    table = pd.DataFrame(out)
    table["rank_in_rival_regulation"] = table[~table["extra_time"]].groupby("rival")["xg"].rank(ascending=False, method="first")
    totals = table[~table["extra_time"]].groupby("rival")["xg"].sum()
    table["share_of_rival_np_xg_regulation"] = (table["xg"] / table["rival"].map(totals)).where(~table["extra_time"])
    return table.sort_values(["extra_time", "xg"], ascending=[True, False], ignore_index=True)


def open_play_regulation(shots: pd.DataFrame) -> pd.DataFrame:
    return shots[~shots["extra_time"] & ~shots["set_piece_owned"]]


def concentration(shots: pd.DataFrame) -> pd.DataFrame:
    out = []
    for scope, part in (("all_shots", shots[~shots["extra_time"]]), ("open_play", open_play_regulation(shots))):
        groups = [(r, part[part["rival"] == r]) for r in RIVAL_NAMES]
        groups.append(("Spain+Denmark", part[part["rival"].isin(("Spain", "Denmark"))]))
        groups.append(("all seven", part))
        groups += [(f"without {r}", part[part["rival"] != r]) for r in RIVAL_NAMES]
        for name, data in groups:
            total = data["xg"].sum()
            out.append(
                {
                    "scope": scope,
                    "group": name,
                    "shots": len(data),
                    "np_xg": total,
                    "best_xg": data["xg"].max() if len(data) else None,
                    "best_share": data["xg"].max() / total if total else None,
                    "top6_share": data["xg"].nlargest(TOP_CHANCES).sum() / total if total else None,
                }
            )
    return pd.DataFrame(out)


def draw(shots: pd.DataFrame) -> None:
    data = open_play_regulation(shots)
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pad_bottom=6, line_color="#444444")
    fig, ax = pitch.draw(figsize=(11, 10))
    labels = {
        "wide_left": "Entry wide, attacker's left",
        "half_space_left": "Entry left half-space",
        "centre": "Entry central",
        "half_space_right": "Entry right half-space",
        "wide_right": "Entry wide, attacker's right",
        "no_entry": "No entry (won in final third / restart)",
    }
    for lane, label in labels.items():
        part = data[data["entry_lane_attacker"] == lane]
        pitch.scatter(part["x"], part["y"], s=40 + 1400 * part["xg"], color=LANE_COLOURS[lane], alpha=0.75, edgecolors="black", ax=ax, label=f"{label} ({len(part)})")
    best = data.head(TOP_CHANCES).reset_index(drop=True)
    notes = []
    for number, shot in enumerate(best.itertuples(), start=1):
        pitch.annotate(str(number), xy=(shot.x, shot.y), ax=ax, ha="center", va="center", fontsize=11, fontweight="bold", color="white")
        notes.append(f"{number}. {shot.rival} {shot.minute + 1}', xG {shot.xg:.2f}{', goal' if shot.goal else ''}")
    left_out = shots[~shots["extra_time"] & shots["set_piece_owned"]]
    top = left_out.iloc[0]
    notes.append(
        f"Not shown: {len(left_out)} shots StatsBomb tags as from corner/free kick, incl. {top.rival} {top.minute + 1}' "
        f"(xG {top.xg:.2f}, {top.seconds_in_possession:.0f} s into the possession)"
    )
    ax.text(0.5, -0.01, "\n".join(notes), transform=ax.transAxes, ha="center", va="top", fontsize=10)
    legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=9, frameon=False)
    for handle in legend.legend_handles:
        handle.set_sizes([80])
    ax.set_title(f"Opponents' open-play shots vs England, regulation time (n={len(data)})\nSize = xG, colour = lane of first final-third entry, numbers = six best chances", fontsize=12)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_FILE, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    assert len(match_teams()) == 51
    shots = shot_list()
    shots.to_csv(LIST_FILE, index=False)
    table = feature_table()
    rows, sets = metric_rows(table)
    comparison = compare_rivals(rows)
    comparison.insert(1, "set", comparison["metric"].map(sets))
    comparison.to_csv(COMPARISON_FILE, index=False)
    result = verdict(comparison, rows).merge(leave_one_out(comparison), on="metric")
    result.insert(1, "set", result["metric"].map(sets))
    result.to_csv(VERDICT_FILE, index=False)
    chance = block_chance(rows[rows["metric"].map(sets) == "main"]).assign(table="block_chance")
    pd.concat([chance, concentration(shots).assign(table="concentration")]).to_csv(CHANCE_FILE, index=False)
    definitions(table).to_csv(DEFINITIONS_FILE, index=False)
    recovery_yield(rows).to_csv(RECOVERY_FILE, index=False)
    draw(shots)


if __name__ == "__main__":
    main()
