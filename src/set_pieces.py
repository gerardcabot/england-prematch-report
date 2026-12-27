from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from attacking_transition_extras import ON_BALL_ACTIONS
from build_up import FINAL_THIRD_X, OWN_THIRD_X, PROCESSED_DIR, load_match, match_teams, timestamp_seconds
from defensive_transition import break_of
from download_data import all_match_ids
from england_positions import TEAM
from possession_style import STOPPAGE_TYPES

STARTS_FILE = PROCESSED_DIR / "set_piece_starts.csv"
HAZARD_FILE = PROCESSED_DIR / "set_piece_shot_hazard.csv"
SENSITIVITY_FILE = PROCESSED_DIR / "set_piece_sensitivity.csv"
CHART_FILE = PROCESSED_DIR.parent.parent / "output" / "checks" / "set_piece_shot_hazard.png"

HALF_X = 60.0
PITCH_LENGTH = 120.0
BOX_X = 102.0
BOX_Y = (18.0, 62.0)
LONG_THROW_YARDS = 21.87
QUICK_SECONDS = 12.0
REACH_SECONDS = 5.0
MAX_BAND = 40
SMOOTH_SECONDS = 5
MIN_BAND_EXPOSURE = 60.0
RESAMPLES = 2000
SEED = 0
CAPS = (8.0, 14.0, 15.0, 20.0)
SET_PIECE_PATTERNS = {"corner": "From Corner", "free_kick": "From Free Kick", "throw_in": "From Throw In"}
OPEN_PATTERNS = frozenset({"Regular Play", "From Counter", "From Goal Kick", "From Keeper", "From Kick Off"})
PASS_STARTS = {"Corner": "corner", "Free Kick": "free_kick", "Throw-in": "throw_in"}
KEEPER_CONTROL = frozenset({"Collected", "Keeper Sweeper", "Smother"})
CURVES = (
    ("corners", "Corners"),
    ("attacking_free_kicks", "Attacking free kicks"),
    ("throws_final_third", "Throw-ins reaching final third"),
    ("throw_ins", "All throw-ins"),
    ("corners_and_attacking_fk", "Corners + attacking free kicks"),
)
TYPES = (
    ("corners", "Corners"),
    ("free_kicks", "All free kicks"),
    ("attacking_free_kicks", "Attacking free kicks"),
    ("throw_ins", "All throw-ins"),
    ("throws_final_third", "Throw-ins reaching final third"),
    ("long_throws_box", "Long throws into box"),
    ("corners_and_attacking_fk", "Corners + attacking free kicks"),
)


def type_mask(starts: pd.DataFrame, key: str) -> pd.Series:
    kind = starts["set_piece"]
    attacking = kind.eq("free_kick") & starts["is_attacking_free_kick"]
    masks = {
        "corners": kind.eq("corner"),
        "free_kicks": kind.eq("free_kick"),
        "attacking_free_kicks": attacking,
        "throw_ins": kind.eq("throw_in"),
        "throws_final_third": kind.eq("throw_in") & starts["reaches_final_third_5s"],
        "long_throws_box": kind.eq("throw_in") & starts["long_throw_box"],
        "corners_and_attacking_fk": kind.eq("corner") | attacking,
    }
    return masks[key]


def set_piece_kind(event: dict) -> str | None:
    if event["type"]["name"] == "Pass":
        return PASS_STARTS.get(event["pass"].get("type", {}).get("name"))
    if event["type"]["name"] == "Shot" and event["shot"]["type"]["name"] == "Free Kick":
        return "free_kick"
    return None


def end_point(event: dict) -> list[float] | None:
    for key in ("pass", "carry", "shot"):
        if key in event and "end_location" in event[key]:
            return event[key]["end_location"][:2]
    return None


def ball_points(event: dict, team: str) -> list[tuple[float, float]]:
    points = [p for p in (event.get("location"), end_point(event)) if p is not None]
    if event["team"]["name"] == team:
        return [(p[0], p[1]) for p in points]
    return [(PITCH_LENGTH - p[0], p[1]) for p in points]


def event_end(event: dict) -> float:
    return timestamp_seconds(event) + event.get("duration", 0.0)


def award_gap(events: list[dict], position: int) -> float | None:
    start = events[position]
    team = start["team"]["name"]
    for event in reversed(events[:position]):
        if event["period"] != start["period"]:
            return None
        kind = event["type"]["name"]
        own = event["team"]["name"] == team
        foul = (kind == "Foul Committed" and not own) or (kind == "Foul Won" and own)
        offside = not own and (
            kind == "Offside" or (kind == "Pass" and event["pass"].get("outcome", {}).get("name") == "Pass Offside")
        )
        if foul or offside:
            return timestamp_seconds(start) - timestamp_seconds(event)
        if set_piece_kind(event) is not None or (kind == "Shot"):
            return None
    return None


def reaches(events: list[dict], position: int, x: float) -> bool:
    start = events[position]
    team, origin = start["team"]["name"], timestamp_seconds(start)
    for offset, event in enumerate(events[position:]):
        if event["period"] != start["period"] or timestamp_seconds(event) - origin > REACH_SECONDS:
            return False
        if offset and break_of(event) is not None:
            return False
        if event["type"]["name"] == "Pressure":
            continue
        if any(point[0] >= x for point in ball_points(event, team)):
            return True
    return False


def opponent_controls(event: dict, team: str) -> bool:
    if event["team"]["name"] == team or event["possession_team"]["name"] == team:
        return False
    kind = event["type"]["name"]
    if kind == "Goal Keeper":
        keeper = event["goalkeeper"]
        action = keeper.get("type", {}).get("name")
        outcome = keeper.get("outcome", {}).get("name")
        return action in KEEPER_CONTROL and outcome not in ("Fail", "Clear")
    return kind in ON_BALL_ACTIONS and kind != "Clearance"


def phase_of(events: list[dict], position: int) -> tuple[str, float, list[dict]]:
    start = events[position]
    team, origin = start["team"]["name"], timestamp_seconds(start)
    crossed = any(point[0] >= HALF_X for point in ball_points(start, team))
    alive = event_end(start)
    shots = [start] if start["type"]["name"] == "Shot" else []
    for event in events[position + 1 :]:
        if event["period"] != start["period"]:
            break
        reason = break_of(event)
        if reason is not None:
            dead = min(alive, timestamp_seconds(event))
            return reason, max(dead - origin, 0.0), shots
        now = timestamp_seconds(event)
        if opponent_controls(event, team):
            return "opponent_control", now - origin, shots
        own = event["team"]["name"] == team
        if own and crossed and event["type"]["name"] in ON_BALL_ACTIONS and event.get("location", [PITCH_LENGTH])[0] < HALF_X:
            return "back_in_own_half", now - origin, shots
        if event["type"]["name"] not in STOPPAGE_TYPES:
            alive = max(alive, event_end(event))
        if own and event["type"]["name"] == "Shot":
            shots.append(event)
        crossed = crossed or any(point[0] >= HALF_X for point in ball_points(event, team))
        if event["type"]["name"] == "Own Goal For" or (
            event["type"]["name"] == "Shot" and event["shot"]["outcome"]["name"] == "Goal"
        ):
            return "goal", alive - origin, shots
    return "period_end", max(alive - origin, 0.0), shots


def start_row(match_id: int, events: list[dict], position: int, teams: tuple[str, str]) -> dict:
    event = events[position]
    kind = set_piece_kind(event)
    team = event["team"]["name"]
    origin = timestamp_seconds(event)
    x, y = event["location"][:2]
    reason, seconds, shots = phase_of(events, position)
    is_shot = event["type"]["name"] == "Shot"
    detail = event.get("pass", {})
    end = end_point(event)
    free_kick = kind == "free_kick"
    throw = kind == "throw_in"
    gap = award_gap(events, position) if free_kick else None
    out_of_third = free_kick and x >= OWN_THIRD_X
    not_quick = free_kick and (gap is None or gap >= QUICK_SECONDS)
    reaches_half = free_kick and reaches(events, position, HALF_X)
    shot_times = [round(timestamp_seconds(s) - origin, 3) for s in shots]
    return {
        "match_id": match_id,
        "team": team,
        "opponent": teams[1] if team == teams[0] else teams[0],
        "period": event["period"],
        "set_piece": kind,
        "direct_shot": is_shot,
        "event_id": event["id"],
        "index": event["index"],
        "possession": event["possession"],
        "clock": f"{event['minute']}:{event['second']:02d}",
        "x": x,
        "y": y,
        "outside_own_third": out_of_third,
        "award_gap_seconds": gap,
        "award_found": free_kick and gap is not None,
        "not_quick": not_quick,
        "reaches_half_5s": reaches_half,
        "is_attacking_free_kick": out_of_third and not_quick and reaches_half,
        "reaches_final_third_5s": throw and reaches(events, position, FINAL_THIRD_X),
        "long_throw_box": bool(
            throw
            and detail["length"] >= LONG_THROW_YARDS
            and end[0] >= BOX_X
            and BOX_Y[0] <= end[1] <= BOX_Y[1]
        ),
        "end_reason": reason,
        "end_seconds": round(seconds, 3),
        "shot_seconds": ";".join(f"{t:.3f}" for t in shot_times),
        "shot_goals": ";".join(str(int(s["shot"]["outcome"]["name"] == "Goal")) for s in shots),
        "shot_xg": ";".join(f"{s['shot']['statsbomb_xg']:.6f}" for s in shots),
        "shot_direct": ";".join(str(int(s["id"] == event["id"])) for s in shots),
        "shots_in_opponent_possession": sum(s["possession_team"]["name"] != team for s in shots),
    }


def baseline_rows(match_id: int, events: list[dict]) -> list[dict]:
    chains: dict[tuple[int, int], list[dict]] = {}
    for event in events:
        chains.setdefault((event["possession"], event["period"]), []).append(event)
    rows = []
    for chain in chains.values():
        pattern = chain[0]["play_pattern"]["name"]
        if pattern not in OPEN_PATTERNS:
            continue
        team = chain[0]["possession_team"]["name"]
        located = [e for e in chain if "location" in e and e["type"]["name"] not in STOPPAGE_TYPES]
        seconds = {"half": 0.0, "third": 0.0}
        for position, event in enumerate(located):
            following = located[position + 1] if position + 1 < len(located) else None
            span = timestamp_seconds(following) - timestamp_seconds(event) if following else event.get("duration", 0.0)
            points = ball_points(event, team)
            x = sum(p[0] for p in points) / len(points)
            seconds["half"] += max(span, 0.0) if x >= HALF_X else 0.0
            seconds["third"] += max(span, 0.0) if x >= FINAL_THIRD_X else 0.0
        shots = [
            e for e in chain
            if e["type"]["name"] == "Shot" and e["team"]["name"] == team and e["shot"]["type"]["name"] == "Open Play"
        ]
        rows.append(
            {
                "match_id": match_id,
                "team": team,
                "pattern": pattern,
                "half_shots": sum(s["location"][0] >= HALF_X for s in shots),
                "half_seconds": seconds["half"],
                "third_shots": sum(s["location"][0] >= FINAL_THIRD_X for s in shots),
                "third_seconds": seconds["third"],
            }
        )
    return rows


def possession_shots(match_id: int, events: list[dict]) -> list[dict]:
    return [
        {
            "match_id": match_id,
            "team": e["team"]["name"],
            "opponent_of": e["team"]["name"],
            "pattern": e["play_pattern"]["name"],
            "possession": e["possession"],
            "own_possession": e["possession_team"]["name"] == e["team"]["name"],
            "goal": int(e["shot"]["outcome"]["name"] == "Goal"),
            "xg": e["shot"]["statsbomb_xg"],
        }
        for e in events
        if e["type"]["name"] == "Shot" and e["shot"]["type"]["name"] != "Penalty"
    ]


def build() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    starts, baseline, shots = [], [], []
    for match_id in all_match_ids():
        events = load_match(match_id)
        starts += [
            start_row(match_id, events, position, teams[match_id])
            for position, event in enumerate(events)
            if set_piece_kind(event) is not None
        ]
        baseline += baseline_rows(match_id, events)
        for shot in possession_shots(match_id, events):
            home, away = teams[match_id]
            shot["opponent_of"] = away if shot["team"] == home else home
            shots.append(shot)
    return pd.DataFrame(starts), pd.DataFrame(baseline), pd.DataFrame(shots)


def split_floats(text: str) -> list[float]:
    return [float(v) for v in text.split(";")] if text else []


def shot_table(starts: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"row": row.Index, "t": t, "goal": int(g), "xg": xg, "direct": int(d)}
        for row in starts.itertuples()
        for t, g, xg, d in zip(
            split_floats(row.shot_seconds),
            split_floats(row.shot_goals),
            split_floats(row.shot_xg),
            split_floats(row.shot_direct),
        )
    ]
    return pd.DataFrame(rows)


def per_match_bands(starts: pd.DataFrame, shots: pd.DataFrame, matches: list[int]) -> tuple[np.ndarray, np.ndarray]:
    bands = np.arange(MAX_BAND)
    exposure = np.clip(starts["end_seconds"].to_numpy()[:, None] - bands, 0.0, 1.0)
    exposure = pd.DataFrame(exposure, index=starts.index).groupby(starts["match_id"]).sum()
    live = shots[shots["row"].isin(starts.index) & shots["direct"].eq(0) & shots["t"].lt(MAX_BAND)]
    counts = np.zeros((len(starts), MAX_BAND))
    positions = starts.index.get_indexer(live["row"])
    np.add.at(counts, (positions, np.floor(live["t"].to_numpy()).astype(int)), 1)
    counts = pd.DataFrame(counts, index=starts.index).groupby(starts["match_id"]).sum()
    return (
        counts.reindex(matches, fill_value=0.0).to_numpy(),
        exposure.reindex(matches, fill_value=0.0).to_numpy(),
    )


def rolling_sum(values: np.ndarray) -> np.ndarray:
    half = SMOOTH_SECONDS // 2
    padded = np.concatenate([np.zeros((*values.shape[:-1], 1)), values.cumsum(axis=-1)], axis=-1)
    upper = np.minimum(np.arange(MAX_BAND) + half + 1, MAX_BAND)
    lower = np.maximum(np.arange(MAX_BAND) - half, 0)
    return padded[..., upper] - padded[..., lower]


def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.divide(top, bottom, out=np.full(np.shape(top), np.nan), where=np.asarray(bottom) > 0)


def interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.nanpercentile(values, 2.5, axis=0), np.nanpercentile(values, 97.5, axis=0)


def baselines(baseline: pd.DataFrame, matches: list[int], weights: np.ndarray) -> dict[str, tuple[float, float, float]]:
    result = {}
    subsets = (
        ("half", baseline, "half"),
        ("third", baseline, "third"),
        ("half_regular_play", baseline[baseline["pattern"] == "Regular Play"], "half"),
    )
    for name, frame, zone in subsets:
        grouped = frame.groupby("match_id")[[f"{zone}_shots", f"{zone}_seconds"]].sum().reindex(matches, fill_value=0.0)
        shots, seconds = grouped.to_numpy().T
        draws = ratio(weights @ shots, weights @ seconds)
        low, high = interval(draws)
        result[name] = (shots.sum() / seconds.sum(), float(low), float(high))
    return result


def data_cut(smooth: np.ndarray, low: np.ndarray, exposure: np.ndarray, baseline: float) -> tuple[int | None, int | None, int]:
    usable = int(np.argmax(exposure < MIN_BAND_EXPOSURE)) if (exposure < MIN_BAND_EXPOSURE).any() else MAX_BAND
    above = smooth[:usable] > baseline
    if not (low[:usable] > baseline).any():
        return None, None, usable
    first_above = int(np.argmax(above))
    crossing = next((s for s in range(first_above + 1, usable) if not above[s]), None)
    last = int(np.where(above)[0].max())
    stays = last + 1 if last + 1 < usable else None
    return crossing, stays, usable


def hazard(starts: pd.DataFrame, shots: pd.DataFrame, baseline: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    matches = all_match_ids()
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(matches), np.full(len(matches), 1 / len(matches)), size=RESAMPLES).astype(float)
    others = starts[starts["team"] != TEAM]
    base = baselines(baseline[baseline["team"] != TEAM], matches, weights)
    frames, cuts = [], {}
    for key, label in CURVES:
        subset = others[type_mask(others, key)]
        counts, exposure = per_match_bands(subset, shots, matches)
        total_counts, total_exposure = counts.sum(axis=0), exposure.sum(axis=0)
        smooth = ratio(rolling_sum(total_counts), rolling_sum(total_exposure))
        low, high = interval(ratio(weights @ counts, weights @ exposure))
        smooth_low, smooth_high = interval(
            ratio(rolling_sum(weights @ counts), rolling_sum(weights @ exposure))
        )
        crossing, stays, usable = data_cut(smooth, smooth_low, total_exposure, base["half"][0])
        third_crossing, third_stays, _ = data_cut(smooth, smooth_low, total_exposure, base["third"][0])
        cuts[key] = {
            "label": label,
            "n_set_pieces": len(subset),
            "first_crossing": crossing,
            "stays_below_from": stays,
            "vs_third_first_crossing": third_crossing,
            "vs_third_stays_below_from": third_stays,
            "usable_bands": usable,
        }
        frames.append(
            pd.DataFrame(
                {
                    "set_piece_type": key,
                    "second": np.arange(MAX_BAND),
                    "shots": total_counts.astype(int),
                    "alive_seconds": total_exposure.round(1),
                    "rate": ratio(total_counts, total_exposure),
                    "rate_low": low,
                    "rate_high": high,
                    "smooth_rate": smooth,
                    "smooth_low": smooth_low,
                    "smooth_high": smooth_high,
                    "baseline_opp_half": base["half"][0],
                    "baseline_final_third": base["third"][0],
                    "usable": np.arange(MAX_BAND) < usable,
                }
            )
        )
    return pd.concat(frames, ignore_index=True), cuts, base


def sensitivity(
    starts: pd.DataFrame, shots: pd.DataFrame, possession: pd.DataFrame, cuts: dict
) -> pd.DataFrame:
    scopes = (
        ("others_23", starts["team"] != TEAM, None),
        ("england_for", starts["team"] == TEAM, "team"),
        ("england_against", starts["opponent"] == TEAM, "opponent_of"),
    )
    rows = []
    for scope, scope_mask, column in scopes:
        for key, _ in TYPES:
            subset = starts[scope_mask & type_mask(starts, key)]
            own = shots[shots["row"].isin(subset.index)]
            cut_info = cuts.get(key)
            data = cut_info["stays_below_from"] if cut_info else None
            limits = {f"cap_{int(c)}": own[own["t"] <= c] for c in CAPS}
            if data is not None:
                limits[f"data_cut_{data}"] = own[own["t"] < data]
            limits["no_cap"] = own
            for name, chosen in limits.items():
                rows.append((scope, key, name, len(subset), len(chosen), chosen["goal"].sum(), chosen["xg"].sum()))
            pattern = SET_PIECE_PATTERNS.get({"corners": "corner", "free_kicks": "free_kick", "throw_ins": "throw_in"}.get(key, ""))
            if pattern:
                whole = possession[(possession["pattern"] == pattern) & possession["own_possession"]]
                if column is None:
                    whole = whole[whole["team"] != TEAM]
                else:
                    whole = whole[whole[column] == TEAM]
                label = "whole_play_pattern"
            else:
                keys = set(zip(subset["match_id"], subset["possession"], subset["team"]))
                whole = possession[[k in keys for k in zip(possession["match_id"], possession["possession"], possession["team"])]]
                label = "whole_possession_of_start"
            rows.append((scope, key, label, len(subset), len(whole), whole["goal"].sum(), whole["xg"].sum()))
    return pd.DataFrame(rows, columns=["scope", "type", "limit", "set_pieces", "shots", "goals", "xg"])


def plot(curves: pd.DataFrame, cuts: dict) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(14, 13), sharex=True)
    for axis, (key, label) in zip(axes.flat, CURVES):
        data = curves[(curves["set_piece_type"] == key) & curves["usable"]]
        x = data["second"] + 0.5
        axis.fill_between(x, data["smooth_low"] * 100, data["smooth_high"] * 100, color="#1f77b4", alpha=0.2)
        axis.plot(x, data["smooth_rate"] * 100, color="#1f77b4", linewidth=2)
        axis.scatter(x, data["rate"] * 100, color="#1f77b4", s=10, alpha=0.6)
        axis.axhline(data["baseline_opp_half"].iloc[0] * 100, color="black", linewidth=1.2)
        axis.axhline(data["baseline_final_third"].iloc[0] * 100, color="black", linewidth=1.2, linestyle=":")
        for cap in (14, 15, 20):
            axis.axvline(cap, color="grey", linewidth=0.8, linestyle="--")
        cut = cuts[key]["stays_below_from"]
        if cut is not None:
            axis.axvline(cut, color="#d62728", linewidth=1.8)
        note = f"data cut: {cut} s" if cut is not None else "data cut: none"
        axis.set_title(f"{label} (n={cuts[key]['n_set_pieces']}), {note}", fontsize=11)
        axis.set_xlim(0, MAX_BAND)
        upper = np.nanmax(data["smooth_high"]) * 100
        axis.set_ylim(0, upper * 1.1)
        axis.tick_params(labelbottom=True)
        axis.set_xlabel("Seconds after the set piece")
        axis.set_ylabel("Shots per 100 alive seconds")
    legend = axes.flat[-1]
    legend.axis("off")
    handles = [
        plt.Line2D([], [], color="#1f77b4", linewidth=2, label=f"Shot rate, {SMOOTH_SECONDS} s window (95% band)"),
        plt.Line2D([], [], color="#1f77b4", marker="o", linestyle="", markersize=4, label="1 s band"),
        plt.Line2D([], [], color="black", label="Open play, ball in opposition half"),
        plt.Line2D([], [], color="black", linestyle=":", label="Open play, ball in final third"),
        plt.Line2D([], [], color="grey", linestyle="--", label="14, 15 and 20 s"),
    ]
    if any(info["stays_below_from"] is not None for info in cuts.values()):
        handles.append(plt.Line2D([], [], color="#d62728", linewidth=1.8, label="Data cut (stays at or below opposition-half rate)"))
    legend.legend(handles=handles, loc="center", frameon=False, fontsize=11)
    figure.suptitle("Shot rate after a set piece, 23 teams (England excluded), Euro 2024", fontsize=14)
    figure.tight_layout()
    CHART_FILE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(CHART_FILE, dpi=130)
    plt.close(figure)


def report_checks(starts: pd.DataFrame, shots: pd.DataFrame, possession: pd.DataFrame) -> None:
    england = starts[starts["team"] == TEAM]
    against = starts[starts["opponent"] == TEAM]
    print("starts for", Counter(england["set_piece"]), "against", Counter(against["set_piece"]))
    for name, pattern in SET_PIECE_PATTERNS.items():
        own = possession[(possession["pattern"] == pattern) & possession["own_possession"]]
        any_team = possession[possession["pattern"] == pattern]
        print(
            "whole possession shots", name,
            "for", (own["team"] == TEAM).sum(), "against", (own["opponent_of"] == TEAM).sum(),
            "| any shooting team", (any_team["team"] == TEAM).sum(), (any_team["opponent_of"] == TEAM).sum(),
        )
    others = starts[starts["team"] != TEAM]
    for key, _ in TYPES:
        print("end reasons", key, dict(Counter(others[type_mask(others, key)]["end_reason"]).most_common()))
    free = others[others["set_piece"] == "free_kick"]
    print(
        "free kicks", len(free), "outside own third", free["outside_own_third"].sum(),
        "award not found", (~free["award_found"]).sum(), "quick", (~free["not_quick"]).sum(),
        "reach half", free["reaches_half_5s"].sum(), "attacking", free["is_attacking_free_kick"].sum(),
    )
    print("median award gap", free["award_gap_seconds"].median(), "direct FK shots", int(free["direct_shot"].sum()))
    print("shots in opponent possession kept", starts["shots_in_opponent_possession"].sum(), "shots in phases", len(shots))


def main() -> None:
    starts, baseline, possession = build()
    shots = shot_table(starts)
    curves, cuts, base = hazard(starts, shots, baseline)
    table = sensitivity(starts, shots, possession, cuts)
    STARTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    starts.to_csv(STARTS_FILE, index=False)
    curves.to_csv(HAZARD_FILE, index=False)
    plot(curves, cuts)
    report_checks(starts, shots, possession)
    print("baselines per 100 s", {k: tuple(round(v * 100, 3) for v in values) for k, values in base.items()})
    for key, info in cuts.items():
        print(key, info)
    for key, _ in CURVES:
        data = curves[curves["set_piece_type"] == key]
        print(key, "smooth/100s", [round(v * 100, 1) for v in data["smooth_rate"].iloc[:30]])
        print(key, "shots", data["shots"].iloc[:30].tolist(), "alive", [int(v) for v in data["alive_seconds"].iloc[::5]])
    table["xg"] = table["xg"].round(2)
    table.to_csv(SENSITIVITY_FILE, index=False)
    with pd.option_context("display.width", 200):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
