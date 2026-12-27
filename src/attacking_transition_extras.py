import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from attacking_transition import (
    FIRST_DECISION_SECONDS,
    MAIN_WINDOW,
    OUTCOMES,
    RECOVERIES_FILE,
    live_elapsed,
    match_labels,
    match_parts,
    split_specs,
)
from build_up import LANES, PROCESSED_DIR, load_match, match_teams, stage_of, timestamp_seconds
from download_data import MATCHES_FILE, all_match_ids
from england_positions import TEAM, display_names
from final_third_attack import xt_value
from possession_style import REGULAR_PERIODS, RESTART_PASS_TYPES, add_reference, state_minutes
from match_timeline import goal_events

OUTPUT_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
FLAGS_FILE = PROCESSED_DIR / "attacking_transition_extras_recoveries.csv"
SUMMARY_FILE = PROCESSED_DIR / "attacking_transition_extras_summary.csv"
PLAYERS_FILE = PROCESSED_DIR / "attacking_transition_extras_players.csv"
RELIABILITY_FILE = PROCESSED_DIR / "attacking_transition_extras_reliability.csv"

PRESS_WINDOW = 5.0
LONG_PRESS_WINDOW = 10.0
MAIN_RETENTION = "10s"
SENSITIVITY_RETENTION = ("5s", "15s")
ON_BALL_ACTIONS = frozenset({"Pass", "Carry", "Dribble", "Shot", "Miscontrol", "Dispossessed", "Clearance"})
REGAIN_PASS_TYPES = frozenset({"Recovery", "Interception"})
CHALLENGE_TYPES = frozenset({"Interception", "Block", "50/50", "Dribbled Past"})
CONTESTED_WINS = frozenset({"Duel", "Interception", "Block", "50/50"})
PRESS_VERSIONS = ("a", "b", "cp", "b10", "cp10")
FORCED_VERSIONS = ("forced", "forced_broad")
RED_CARDS = frozenset({"Red Card", "Second Yellow"})
RESAMPLES = 2000
SPLITS = 500
SEED = 20261221
MIN_SHRINK_R = 0.10
MAX_SHRINK_R = 0.95
KEY_RATES = (
    "kept_10s",
    "lost_in_play_10s",
    "kept_5s",
    "lost_in_play_5s",
    "kept_15s",
    "lost_in_play_15s",
    "final_third_15s",
    "box_15s",
    "shot_15s",
    "xt_15s",
    "first_pass_forward",
    "pressed_a",
    "pressed_b",
    "forced",
)


def is_challenge(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Duel":
        return event["duel"].get("type", {}).get("name") == "Tackle"
    return kind in CHALLENGE_TYPES


def is_winning_event(event: dict) -> bool:
    return event["type"]["name"] != "Pass" or event["pass"].get("type", {}).get("name") in REGAIN_PASS_TYPES


def first_action(part: dict, elapsed: dict[str, float]) -> dict | None:
    first = part["first_owner"]
    skip = is_winning_event(first)
    for event in part["owner_events"]:
        if event["index"] < first["index"] or (skip and event["id"] == first["id"]):
            continue
        if event["type"]["name"] in ON_BALL_ACTIONS and elapsed[event["id"]] <= FIRST_DECISION_SECONDS:
            return event
    return None


def opponent_pressures(part: dict, elapsed: dict[str, float], window: float) -> list[dict]:
    first = part["first_owner"]
    return [
        e
        for e in part["ordered"]
        if e["type"]["name"] == "Pressure"
        and e["team"]["name"] != part["owner"]
        and e["index"] > first["index"]
        and elapsed[e["id"]] <= window
        and first["id"] not in e.get("related_events", [])
    ]


def forced_events(previous: dict, part: dict) -> list[dict]:
    first = part["first_owner"]
    joined = sorted(previous["ordered"] + part["ordered"], key=lambda e: e["index"])
    elapsed = live_elapsed(joined, first)
    return [
        e
        for e in previous["ordered"]
        if e["team"]["name"] == part["owner"] and e["index"] < first["index"] and -PRESS_WINDOW <= elapsed[e["id"]] <= 0
    ]


def xt_of(event: dict) -> float:
    kind = event["type"]["name"]
    if kind == "Pass":
        details = event["pass"]
        if "outcome" in details or details.get("type", {}).get("name") in RESTART_PASS_TYPES:
            return 0.0
    elif kind == "Carry":
        details = event["carry"]
    else:
        return 0.0
    return xt_value(*details["end_location"][:2]) - xt_value(*event["location"][:2])


def extra_row(previous: dict, part: dict) -> tuple[dict, list[tuple[str, float]]]:
    elapsed = live_elapsed(part["ordered"], part["first_owner"])
    action = first_action(part, elapsed)
    pressures = opponent_pressures(part, elapsed, PRESS_WINDOW)
    long_pressures = opponent_pressures(part, elapsed, LONG_PRESS_WINDOW)
    before = forced_events(previous, part)
    main = [e for e in part["owner_events"] if elapsed[e["id"]] <= MAIN_WINDOW]
    contributions = [(e["player"]["name"], xt_of(e)) for e in main if e["type"]["name"] in ("Pass", "Carry")]
    pressure = any(e["type"]["name"] == "Pressure" for e in before)
    broad = pressure or any(is_challenge(e) for e in before)
    row = {
        "first_event_id": part["first_owner"]["id"],
        "first_index": part["first_owner"]["index"],
        "action_event_id": action["id"] if action else None,
        "pressed_a": float(bool(action.get("under_pressure", False))) if action else np.nan,
        "pressed_b": float(bool(pressures)),
        "pressed_cp": float(any(e.get("counterpress", False) for e in pressures)),
        "pressed_b10": float(bool(long_pressures)),
        "pressed_cp10": float(any(e.get("counterpress", False) for e in long_pressures)),
        "forced": float(pressure),
        "forced_broad": float(broad),
        "forced_incl_win": float(broad or part["first_owner"]["type"]["name"] in CONTESTED_WINS),
        "xt_15s": sum(v for _, v in contributions),
    }
    return row, contributions


def pitch_states(events: list[dict], team: str) -> tuple[list[tuple[int, frozenset[int]]], dict[int, str], dict[int, float]]:
    on: set[int] = set()
    names: dict[int, str] = {}
    states: list[tuple[int, frozenset[int]]] = []
    seconds: dict[int, float] = {}
    last: float | None = None
    period = 0
    for event in sorted(events, key=lambda e: e["index"]):
        if event["period"] not in REGULAR_PERIODS:
            continue
        now = timestamp_seconds(event)
        if event["period"] != period:
            period, last = event["period"], now
        for player in on:
            seconds[player] = seconds.get(player, 0.0) + max(now - last, 0.0)
        last = max(now, last)
        if event["team"]["name"] != team:
            continue
        kind = event["type"]["name"]
        before = frozenset(on)
        if kind == "Starting XI":
            for entry in event["tactics"]["lineup"]:
                on.add(entry["player"]["id"])
                names[entry["player"]["id"]] = entry["player"]["name"]
        elif kind == "Substitution":
            replacement = event["substitution"]["replacement"]
            on.discard(event["player"]["id"])
            on.add(replacement["id"])
            names[replacement["id"]] = replacement["name"]
        elif kind == "Player Off":
            on.discard(event["player"]["id"])
        elif kind == "Player On":
            on.add(event["player"]["id"])
        card = (event.get("foul_committed") or event.get("bad_behaviour") or {}).get("card", {}).get("name")
        if card in RED_CARDS:
            on.discard(event["player"]["id"])
        if before != frozenset(on):
            states.append((event["index"], frozenset(on)))
    return states, names, seconds


def on_pitch_at(states: list[tuple[int, frozenset[int]]], index: int) -> frozenset[int]:
    current = states[0][1]
    for start, players in states:
        if start > index:
            break
        current = players
    return current


def build_flags() -> tuple[pd.DataFrame, dict[tuple[int, str], list], pd.DataFrame]:
    base = pd.read_csv(RECOVERIES_FILE)
    rows: list[dict] = []
    contributions: dict[tuple[int, str], list] = {}
    minute_rows: list[dict] = []
    teams = match_teams()
    stages = stage_of()
    for match_id in all_match_ids():
        events = load_match(match_id)
        parts = match_parts(events)
        wanted = set(base.loc[base["match_id"] == match_id, "first_event_id"])
        for position, part in enumerate(parts):
            event_id = part["first_owner"]["id"]
            if event_id in wanted and position > 0:
                row, player_values = extra_row(parts[position - 1], part)
                rows.append(row)
                contributions[(match_id, event_id)] = player_values
        for team, opponent in zip(teams[match_id], reversed(teams[match_id])):
            for row in state_minutes(events, goal_events(events, team)):
                minute_rows.append(
                    {"match_id": match_id, "team": team, "opponent": opponent, "stage": stages[match_id], **row}
                )
    flags = base.merge(pd.DataFrame(rows), on="first_event_id", how="left", validate="one_to_one")
    assert flags["pressed_b"].notna().all()
    return flags, contributions, pd.DataFrame(minute_rows)


def rate_columns(data: pd.DataFrame) -> pd.DataFrame:
    has_pass = data["has_first_pass_5s"].astype(bool)
    frame = pd.DataFrame(index=data.index)
    for window in (MAIN_RETENTION, *SENSITIVITY_RETENTION):
        frame[f"kept_{window}"] = (data[f"outcome_{window}"] == "kept").astype(float)
        frame[f"lost_in_play_{window}"] = (data[f"outcome_{window}"] == "lost_in_play").astype(float)
    frame["final_third_15s"] = data["reach_final_third_15s"].astype(float).where(data["start_x"] < 80.0)
    frame["box_15s"] = data["reach_box_15s"].astype(float).where(~data["start_in_box"].astype(bool))
    frame["shot_15s"] = data["shot_15s"].astype(float)
    frame["xt_15s"] = data["xt_15s"]
    frame["first_pass_forward"] = (data["first_pass_direction"] == "forward").astype(float).where(has_pass)
    for column in ("pressed_a", "pressed_b", "forced"):
        frame[column] = data[column]
    return frame


def mean_of(series: pd.Series) -> tuple[float, int]:
    values = series.dropna().astype(float)
    return (float(values.mean()) if len(values) else np.nan, len(values))


def outcome_metrics(data: pd.DataFrame, suffix: str) -> dict[str, tuple[float, int]]:
    outcome = data[f"outcome_{MAIN_RETENTION}"]
    out = {f"retention_{o}{suffix}": mean_of(outcome == o) for o in OUTCOMES}
    for window in SENSITIVITY_RETENTION:
        for name in ("kept", "lost_in_play"):
            out[f"retention_{name}_{window}{suffix}"] = mean_of(data[f"outcome_{window}"] == name)
    passed = data[data["has_first_pass_5s"].astype(bool)]
    out[f"first_pass_forward{suffix}"] = mean_of(passed["first_pass_direction"] == "forward")
    out[f"first_pass_completion{suffix}"] = mean_of(passed["first_pass_completed"])
    outside = data[data["start_x"] < 80.0]
    out[f"final_third_15s{suffix}"] = mean_of(outside["reach_final_third_15s"])
    out[f"box_15s{suffix}"] = mean_of(data.loc[~data["start_in_box"].astype(bool), "reach_box_15s"])
    out[f"shot_15s{suffix}"] = mean_of(data["shot_15s"])
    out[f"np_xg_15s{suffix}"] = mean_of(data["np_xg_15s"])
    lost = data[outcome == "lost_in_play"]
    out[f"opp_np_xg_per_loss{suffix}"] = mean_of(lost[f"opp_next_np_xg_{MAIN_RETENTION}"])
    out[f"opp_np_xg_per_recovery{suffix}"] = mean_of(data[f"opp_next_np_xg_{MAIN_RETENTION}"].fillna(0.0))
    return out


def team_metrics(data: pd.DataFrame) -> dict[str, tuple[float, int]]:
    if not len(data):
        return {}
    out = {name: mean_of(column) for name, column in rate_columns(data).items()}
    for column in ("pressed_cp", "pressed_b10", "pressed_cp10"):
        out[column] = mean_of(data[column])
    out["forced_broad"] = mean_of(data["forced_broad"])
    out["forced_incl_win"] = mean_of(data["forced_incl_win"])
    for version in PRESS_VERSIONS:
        column = data[f"pressed_{version}"]
        out.update(outcome_metrics(data[column == 1], f"__pressed_{version}"))
        out.update(outcome_metrics(data[column == 0], f"__unpressed_{version}"))
    for version in FORCED_VERSIONS:
        for value, label in ((1, version), (0, version.replace("forced", "loose"))):
            cell = data[data[version] == value]
            out.update(outcome_metrics(cell, f"__{label}"))
            for third in ("own", "middle", "final"):
                out[f"zone_{third}__{label}"] = mean_of(cell["start_third"] == third)
            out[f"xt_15s__{label}"] = mean_of(cell["xt_15s"])
    for lane in LANES:
        out[f"xt_15s__lane_{lane}"] = mean_of(data.loc[data["start_lane"] == lane, "xt_15s"])
    return out


def build_summary(flags: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    teams = sorted(flags["team"].unique())
    for split_type, split_value, keep, has_minutes in split_specs(all_match_ids()):
        piece = flags[keep(flags)]
        totals = minutes[keep(minutes)].groupby("team")["minutes"].sum() if has_minutes else pd.Series(dtype=float)
        for team in teams:
            own = piece[piece["team"] == team]
            for metric, (value, n) in team_metrics(own).items():
                if not np.isnan(value):
                    rows.append(
                        {
                            "split_type": split_type,
                            "split_value": split_value,
                            "team": team,
                            "metric": metric,
                            "value": value,
                            "n": n,
                            "minutes": float(totals.get(team, np.nan)),
                        }
                    )
    table = add_reference(pd.DataFrame(rows))
    mask = table["split_type"] == "match"
    table.loc[mask, "split_value"] = table.loc[mask, "split_value"].astype(int).map(match_labels())
    table = table[~(mask & (table["team"] != TEAM))].reset_index(drop=True)
    england = table[table["team"] == TEAM]
    overall = england[(england["split_type"] == "all") & (england["split_value"] == "regular_time")].set_index("metric")
    matches = england[england["split_type"] == "match"].join(overall[["value", "mean_24"]].add_suffix("_all"), on="metric")
    same = np.sign(matches["value"] - matches["mean_24_all"]) == np.sign(matches["value_all"] - matches["mean_24_all"])
    counts = matches.assign(same=same).groupby("metric")["same"].agg(["sum", "size"])
    main = (table["team"] == TEAM) & (table["split_type"] == "all") & (table["split_value"] == "regular_time")
    table.loc[main, "matches_same_side"] = table.loc[main, "metric"].map(counts["sum"])
    table.loc[main, "matches_with_value"] = table.loc[main, "metric"].map(counts["size"])
    return table


def build_players(flags: pd.DataFrame, contributions: dict[tuple[int, str], list]) -> pd.DataFrame:
    names = display_names()
    england = flags[(flags["team"] == TEAM) & flags["period"].isin(REGULAR_PERIODS)]
    totals: dict[str, dict[str, float]] = {}
    seconds: dict[str, float] = {}
    measures = ("recoveries", "first_pass_receptions", "progressive_actions", "xt_15s")
    for match_id, piece in england.groupby("match_id"):
        states, players, played = pitch_states(load_match(match_id), TEAM)
        for player_id, value in played.items():
            seconds[players[player_id]] = seconds.get(players[player_id], 0.0) + value
        for row in piece.itertuples():
            on = [players[i] for i in on_pitch_at(states, row.first_index)]
            progressive = str(row.progressive_15s_players).split("|") if isinstance(row.progressive_15s_players, str) else []
            values = contributions[(match_id, row.first_event_id)]
            received = row.first_pass_receiver if isinstance(row.first_pass_receiver, str) else None
            team_values = {
                "recoveries": 1.0,
                "first_pass_receptions": 1.0 if received else 0.0,
                "progressive_actions": float(len(progressive)),
                "xt_15s": row.xt_15s,
            }
            for player in on:
                record = totals.setdefault(player, {f"{m}_{s}": 0.0 for m in measures for s in ("num", "den")})
                own = {
                    "recoveries": float(row.first_player == player),
                    "first_pass_receptions": float(received == player),
                    "progressive_actions": float(progressive.count(player)),
                    "xt_15s": sum(v for p, v in values if p == player),
                }
                for measure in measures:
                    record[f"{measure}_num"] += own[measure]
                    record[f"{measure}_den"] += team_values[measure]
    rows = []
    for player, record in totals.items():
        minutes = seconds.get(player, 0.0) / 60
        for measure in measures:
            num, den = record[f"{measure}_num"], record[f"{measure}_den"]
            rows.append(
                {
                    "player": player,
                    "display_name": names.get(player, player.split()[-1]),
                    "measure": measure,
                    "numerator": num,
                    "denominator": den,
                    "share": num / den if den else np.nan,
                    "minutes": minutes,
                    "under_90_minutes": minutes < 90,
                }
            )
    return pd.DataFrame(rows).sort_values(["measure", "share"], ascending=[True, False])


def spearman_brown(r: float) -> float:
    return 2 * r / (1 + r)


def spearman(a: pd.Series, b: pd.Series) -> float:
    valid = a.notna() & b.notna()
    return float(a[valid].rank().corr(b[valid].rank()))


def build_reliability(flags: pd.DataFrame) -> pd.DataFrame:
    regular = flags[flags["period"].isin(REGULAR_PERIODS)].reset_index(drop=True)
    rates = rate_columns(regular)
    dates = {m["match_id"]: m["match_date"] for m in json.loads(MATCHES_FILE.read_text(encoding="utf-8"))}
    teams = sorted(regular["team"].unique())
    order: dict[tuple[str, int], int] = {}
    for team in teams:
        ids = sorted(regular.loc[regular["team"] == team, "match_id"].unique(), key=dates.get)
        order.update({(team, m): i % 2 for i, m in enumerate(ids)})
    parity = np.array([order[(t, m)] for t, m in zip(regular["team"], regular["match_id"])])
    rng = np.random.default_rng(SEED)
    rows = []
    for metric in KEY_RATES:
        values = rates[metric]
        valid = values.notna()
        data = pd.DataFrame({"team": regular["team"], "match_id": regular["match_id"], "value": values, "parity": parity})[valid]
        halves = data.groupby(["team", "parity"])["value"].mean().unstack()
        r_parity = spearman(halves[0], halves[1])
        groups = [g.to_numpy() for _, g in data.groupby("team")["value"]]
        random_r = []
        for _ in range(SPLITS):
            first, second = [], []
            for group in groups:
                shuffled = rng.permutation(group)
                half = len(shuffled) // 2
                first.append(shuffled[:half].mean())
                second.append(shuffled[half:].mean())
            random_r.append(spearman(pd.Series(first), pd.Series(second)))
        random_r = np.array(random_r)
        team_stats = data.groupby("team")["value"].agg(["mean", "size"])
        mean_24 = float(team_stats["mean"].mean())
        england = data[data["team"] == TEAM]
        per_match = england.groupby("match_id")["value"].agg(["sum", "size"]).to_numpy()
        picks = rng.integers(0, len(per_match), size=(RESAMPLES, len(per_match)))
        boot = per_match[picks, 0].sum(axis=1) / per_match[picks, 1].sum(axis=1)
        low, high = np.percentile(boot, [5, 95])
        row = {
            "metric": metric,
            "england": float(england["value"].mean()),
            "mean_24": mean_24,
            "median_24": float(team_stats["mean"].median()),
            "rank": float(team_stats["mean"].rank(ascending=False, method="min")[TEAM]),
            "n": len(england),
            "r_odd_even": r_parity,
            "sb_odd_even": spearman_brown(r_parity),
            "r_random": float(random_r.mean()),
            "sb_random": float(spearman_brown(random_r).mean()),
            "boot_low_90": float(low),
            "boot_high_90": float(high),
            "mean_inside_90": bool(low <= mean_24 <= high),
        }
        if r_parity > MIN_SHRINK_R:
            r = min(r_parity, MAX_SHRINK_R)
            m_half = float(data.groupby(["team", "parity"]).size().median())
            k = m_half * (1 - r) / r
            pooled = float(data["value"].mean())
            shrunk = (team_stats["size"] * team_stats["mean"] + k * pooled) / (team_stats["size"] + k)
            row.update(
                {
                    "shrink_k": k,
                    "england_shrunk": float(shrunk[TEAM]),
                    "rank_shrunk": float(shrunk.rank(ascending=False, method="min")[TEAM]),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def xt_agreement(flags: pd.DataFrame) -> pd.DataFrame:
    regular = flags[flags["period"].isin(REGULAR_PERIODS)]
    rates = rate_columns(regular).assign(team=regular["team"], np_xg_15s=regular["np_xg_15s"])
    teams = rates.groupby("team")[["xt_15s", "final_third_15s", "np_xg_15s", "shot_15s"]].mean()
    return pd.DataFrame(
        [{"against": m, "spearman": spearman(teams["xt_15s"], teams[m])} for m in ("final_third_15s", "np_xg_15s", "shot_15s")]
    )


def main_values(summary: pd.DataFrame) -> pd.DataFrame:
    rows = summary[(summary["split_type"] == "all") & (summary["split_value"] == "regular_time")]
    return rows[rows["team"] == TEAM].set_index("metric")


def plot_split(summary: pd.DataFrame, groups: list[tuple[str, str, str]], name: str, title: str) -> None:
    values = main_values(summary)
    metrics = (
        ("retention_kept", "Kept at 10 s"),
        ("retention_lost_in_play", "Lost in play within 10 s"),
        ("first_pass_forward", "First pass forward"),
        ("first_pass_completion", "First pass completed"),
        ("final_third_15s", "Final third in 15 s"),
        ("shot_15s", "Shot in 15 s"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for axis, (metric, label) in zip(axes.flat, metrics):
        ticks = []
        for position, (first, second, tick) in enumerate(groups):
            for offset, suffix, colour in ((-0.18, first, "#c0392b"), (0.18, second, "#2c3e50")):
                row = values.loc[f"{metric}__{suffix}"]
                x = position + offset
                axis.bar(x, row["value"], width=0.32, color=colour)
                axis.plot([x - 0.16, x + 0.16], [row["mean_24"]] * 2, color="#f1c40f", linewidth=2.5)
                axis.annotate(
                    f"{row['value']:.0%}\nn={int(row['n'])}",
                    (x, max(row["value"], row["mean_24"])),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
            ticks.append(tick)
        axis.set_xticks(range(len(groups)), ticks, fontsize=9)
        axis.set_title(label, fontsize=10)
        axis.set_ylim(0, axis.get_ylim()[1] * 1.28)
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(title, fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(OUTPUT_DIR / name, dpi=130)
    plt.close(figure)


def plot_reliability(reliability: pd.DataFrame) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)
    positions = np.arange(len(reliability))[::-1]
    left.barh(positions + 0.18, reliability["sb_random"], height=0.34, color="#7f8c8d", label="random split")
    left.barh(positions - 0.18, reliability["sb_odd_even"], height=0.34, color="#2c3e50", label="odd v even matches")
    left.axvline(0.7, color="#c0392b", linestyle="--", linewidth=1)
    left.set_yticks(positions, reliability["metric"])
    left.set_title("Split-half reliability, 24 teams (Spearman-Brown)", fontsize=10)
    left.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    for position, row in zip(positions, reliability.itertuples()):
        scale = row.mean_24
        right.plot([row.boot_low_90 / scale, row.boot_high_90 / scale], [position] * 2, color="#2c3e50", linewidth=2)
        right.plot(row.england / scale, position, "o", color="#c0392b")
    right.axvline(1.0, color="#f1c40f", linewidth=2)
    right.set_title("England / 24-team mean, 90% match bootstrap", fontsize=10)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "attacking_transition_extras_reliability.png", dpi=130)
    plt.close(figure)


def export() -> None:
    flags, contributions, minutes = build_flags()
    summary = build_summary(flags, minutes)
    reliability = build_reliability(flags)
    columns = ["match_id", "period", "team", "first_event_id", "first_index", "action_event_id", "pressed_a", "pressed_b"]
    flags[columns + ["pressed_cp", "pressed_b10", "pressed_cp10", "forced", "forced_broad", "forced_incl_win", "xt_15s"]].to_csv(FLAGS_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    build_players(flags, contributions).to_csv(PLAYERS_FILE, index=False)
    reliability.to_csv(RELIABILITY_FILE, index=False)
    plot_split(
        summary,
        [
            ("pressed_a", "unpressed_a", "(a) first action"),
            ("pressed_b", "unpressed_b", "(b) pressure in 5 s"),
            ("pressed_b10", "unpressed_b10", "(b) in 10 s"),
        ],
        "attacking_transition_extras_pressure.png",
        "England after a recovery: pressed (red) v not pressed (dark); yellow = 24-team mean",
    )
    plot_split(
        summary,
        [("forced", "loose", "own pressure"), ("forced_broad", "loose_broad", "pressure or challenge")],
        "attacking_transition_extras_forced.png",
        "England recoveries: forced (red) v loose (dark); yellow = 24-team mean",
    )
    plot_reliability(reliability)
    print(reliability.round(3).to_string(index=False))
    print(xt_agreement(flags).round(3).to_string(index=False))


if __name__ == "__main__":
    export()
