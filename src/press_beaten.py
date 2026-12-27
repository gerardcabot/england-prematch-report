import numpy as np
import pandas as pd

import defensive_block as db
import rivals_common as rc
from attacking_transition import match_parts
from build_up import FINAL_THIRD_X, HALFWAY_X, PROCESSED_DIR, lane_of, load_frames, load_match, match_teams
from download_data import all_match_ids
from england_positions import TEAM, surname
from final_third_attack import in_box, is_penalty
from possession_style import REGULAR_PERIODS, controlled_point
from rivals_pressing import HIGH_TURNOVER_METRES, HIGH_X, PITCH_LENGTH

POSSESSIONS_FILE = PROCESSED_DIR / "press_beaten_possessions.csv"
SUMMARY_FILE = PROCESSED_DIR / "press_beaten_summary.csv"
FRAMES_FILE = PROCESSED_DIR / "press_beaten_360_coverage.csv"
CONCLUSION_FILE = PROCESSED_DIR / "press_beaten_conclusion.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "press_beaten_definitions.csv"

ZONE_EDGE = PITCH_LENGTH - HIGH_X
OUTFIELD = 10
MAIN_METRICS = ("beaten", "final_third", "shot", "np_xg")
OTHER_METRICS = ("halfway", "box", "opponent_shot_next", "opponent_np_xg_next")
DEFINITIONS = (
    ("possession pressed high", f"Possession with an opponent pressure within {HIGH_TURNOVER_METRES:.0f} m of the goal of the team on the ball, before the ball has been in the final third. Regular time; possessions from corners and free kicks left out.", "zone: Opta high turnover; rule ours (src/rivals_pressing.py)"),
    ("beaten", f"After the first high pressure and in the same possession, a controlled ball (completed pass, carry, receipt, dribble or shot) beyond that zone (x > {ZONE_EDGE:.2f} yards).", "ours; no provider defines it"),
    ("halfway", f"The same with x >= {HALFWAY_X:.0f}.", "ours"),
    ("final_third", f"The same with x >= {FINAL_THIRD_X:.0f}.", "ours"),
    ("box", "The same inside the opponent's box.", "ours"),
    ("shot, np_xg, goal", "Shots without penalties in the rest of the same possession, their StatsBomb xG and goals.", "StatsBomb"),
    ("opponent_*_next", "The same for the pressing team in the next possession, if it is theirs and in the same half.", "ours"),
    ("other teams", "Mean of the 23 other teams, from matches without England.", "ours (src/rivals_common.py)"),
    ("same opponents elsewhere", "England's seven opponents when they press other teams.", "ours"),
    ("direction", "higher or lower only if at least 6 of the 7 match differences with the same opponents elsewhere agree and it survives leaving out any one match. Otherwise none.", "ours (src/rivals_common.py, judge_side)"),
    ("p_chance", "Share of all relabellings of which match of each opponent was the England one with a mean difference at least as large.", "ours (src/rivals_common.py)"),
    ("10_opponents_visible", "The ten outfield players of the pressing team are in the 360 frame. With fewer, the last man may be out of shot and the space behind cannot be read.", "ours"),
)


def pressing_players_visible(event: dict | None, frames: dict[str, dict], attacking: str) -> int | None:
    frame = frames.get(event["id"]) if event is not None else None
    if frame is None:
        return None
    own_view = event["team"]["name"] == attacking
    return sum(not p["keeper"] and p["teammate"] != own_view for p in frame["freeze_frame"])


def shot_fields(events: list[dict], team: str) -> tuple[int, float, int]:
    shots = [e for e in events if e["type"]["name"] == "Shot" and e["team"]["name"] == team and not is_penalty(e)]
    return len(shots), float(sum(e["shot"]["statsbomb_xg"] for e in shots)), sum(e["shot"]["outcome"]["name"] == "Goal" for e in shots)


def first_high_pressure(part: dict, pressing: str) -> dict | None:
    pressure = next(
        (e for e in part["ordered"] if e["type"]["name"] == "Pressure" and e["team"]["name"] == pressing and e["location"][0] >= HIGH_X), None
    )
    if pressure is None:
        return None
    already_final = any(e["index"] < pressure["index"] and "location" in e and e["location"][0] >= FINAL_THIRD_X for e in part["owner_events"])
    return None if already_final else pressure


def pressed_row(match_id: int, part: dict, following: dict | None, pressing: str, frames: dict[str, dict]) -> dict | None:
    pressure = first_high_pressure(part, pressing)
    if pressure is None:
        return None
    attacking = part["owner"]
    after = [e for e in part["owner_events"] if e["index"] > pressure["index"]]
    points = [(e, p) for e in after if (p := controlled_point(e)) is not None]
    way_out = next(((e, p) for e, p in points if p[0] > ZONE_EDGE), None)
    shots, xg, goals = shot_fields(after, attacking)
    same_half = following is not None and following["period"] == part["period"]
    next_owner = following["owner"] if same_half else None
    replies = shot_fields(following["ordered"], pressing) if next_owner == pressing else (0, 0.0, 0)
    return {
        "match_id": match_id,
        "team": pressing,
        "attacking": attacking,
        "period": part["period"],
        "possession": part["possession"],
        "clock": f"{pressure['minute']}:{pressure['second']:02d}",
        "presser": pressure["player"]["name"],
        "beaten": way_out is not None,
        "exit_type": way_out[0]["type"]["name"] if way_out else None,
        "exit_player": way_out[0]["player"]["name"] if way_out else None,
        "exit_lane": lane_of(way_out[1][1]) if way_out else None,
        "halfway": any(p[0] >= HALFWAY_X for _, p in points),
        "final_third": any(p[0] >= FINAL_THIRD_X for _, p in points),
        "box": any(in_box(p) for _, p in points),
        "shot": shots > 0,
        "shots": shots,
        "np_xg": xg,
        "goals": goals,
        "next_possession": next_owner,
        "opponent_shot_next": replies[0] > 0,
        "opponent_np_xg_next": replies[1],
        "opponent_goals_next": replies[2],
        "opponents_visible_at_pressure": pressing_players_visible(pressure, frames, attacking),
        "opponents_visible_at_exit": pressing_players_visible(way_out[0] if way_out else None, frames, attacking),
        "pressure_event_id": pressure["id"],
        "exit_event_id": way_out[0]["id"] if way_out else None,
    }


def pressed_possessions(match_ids: list[int] | None = None) -> pd.DataFrame:
    teams = match_teams()
    rows = []
    for match_id in match_ids if match_ids is not None else all_match_ids():
        home, away = teams[match_id]
        other = {home: away, away: home}
        frames = load_frames(match_id)
        parts = match_parts([e for e in load_match(match_id) if e["period"] in REGULAR_PERIODS])
        for position, part in enumerate(parts):
            if part["play_pattern"] in db.SET_PIECE_PATTERNS:
                continue
            following = parts[position + 1] if position + 1 < len(parts) else None
            row = pressed_row(match_id, part, following, other[part["owner"]], frames)
            if row is not None:
                rows.append(row)
    table = pd.DataFrame(rows)
    counts = ["opponents_visible_at_pressure", "opponents_visible_at_exit"]
    return table.astype({name: "Int64" for name in counts})


def direction_of(differences: np.ndarray) -> str:
    for sign, name in ((1, "higher"), (-1, "lower")):
        if rc.judge_side(sign * differences[None, :])[0][0]:
            return name
    return "none"


def outside_england(table: pd.DataFrame) -> pd.DataFrame:
    return table[~table["match_id"].isin([info.match_id for info in rc.RIVALS.values()])]


def summary_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for base, sample in (("pressed", table), ("beaten", table[table["beaten"]])):
        england = sample[sample["attacking"] == TEAM]
        elsewhere = sample[sample["team"].isin(rc.RIVAL_NAMES) & (sample["attacking"] != TEAM)]
        field = outside_england(sample)
        for metric in (*MAIN_METRICS, *OTHER_METRICS):
            if metric == base:
                continue
            long = rc.per_match(sample.assign(owned=True), metric, metric, rc.LOWER)
            differences = rc.labelled_differences(long, rc.observed_labelling())[0]
            by_team = field.groupby("attacking")[metric].mean()
            valid = differences[~np.isnan(differences)]
            rows.append(
                {
                    "metric": metric, "base": base, "main": base == "pressed" and metric in MAIN_METRICS, "england_count": england[metric].sum(), "england_n": len(england),
                    "england": england[metric].mean(), "other_23_mean": by_team.mean(), "same_opponents_elsewhere": elsewhere[metric].mean(), "elsewhere_n": len(elsewhere),
                    "matches_higher": int((valid > rc.TOLERANCE).sum()), "matches_lower": int((valid < -rc.TOLERANCE).sum()), "matches": len(valid),
                    "p_chance": rc.chance_p(long), "direction": direction_of(differences),
                }
            )
    return pd.DataFrame(rows)


def coverage_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    samples = {TEAM: table[table["attacking"] == TEAM], "other 23 teams": outside_england(table)}
    for moment, column in (("first high pressure", "opponents_visible_at_pressure"), ("action that beats it", "opponents_visible_at_exit")):
        for name, sample in samples.items():
            base = sample if moment == "first high pressure" else sample[sample["beaten"]]
            framed = base[column].dropna()
            full = int((framed >= OUTFIELD).sum())
            rows.append({"moment": moment, "sample": name, "moments": len(base), "with_frame": len(framed), "10_opponents_visible": full, "share": full / len(base), "mean_visible": framed.astype(float).mean()})
    return pd.DataFrame(rows)


def conclusion_table(summary: pd.DataFrame, coverage: pd.DataFrame, england: pd.DataFrame) -> pd.DataFrame:
    main = summary[summary["main"]]
    if (main["direction"] != "none").any():
        raise ValueError("a main metric has a direction: the null conclusion no longer holds")
    beaten = main[main["metric"] == "beaten"].iloc[0]
    seen = coverage[(coverage["moment"] == "first high pressure") & (coverage["sample"] == TEAM)].iloc[0]
    n = len(england)
    texts = (
        ("result", f"Null result. None of the {len(main)} main measures (press beaten, final third reached, shot, xG) sets England apart when they are pressed high."),
        ("press beaten", f"England got out of a high press in {int(beaten['england_count'])} of {n} possessions ({beaten['england']:.0%}). The other 23 teams average {beaten['other_23_mean']:.0%}."),
        ("what followed", f"The {n} pressed possessions led to {int(england['shots'].sum())} shots, {england['np_xg'].sum():.2f} xG without penalties and {int(england['goals'].sum())} goals."),
        ("cannot be measured", f"The space behind the press cannot be measured: all ten outfield players of the pressing team are in the 360 frame in only {int(seen['10_opponents_visible'])} of {n} moments."),
        ("cannot be answered", "These data cannot say whether pressing England high pays off: the opponent chooses when to press, and score and minute are not controlled."),
    )
    return pd.DataFrame(texts, columns=["item", "text"])


def main() -> None:
    table = pressed_possessions()
    england = table[table["attacking"] == TEAM].reset_index(drop=True)
    summary, coverage = summary_table(table), coverage_table(table)
    listed = england.rename(columns={"team": "opponent"}).drop(columns="attacking")
    outputs = {
        POSSESSIONS_FILE: listed.assign(exit_player=listed["exit_player"].map(surname, na_action="ignore")).round(4),
        SUMMARY_FILE: summary.round(4),
        FRAMES_FILE: coverage.round(4),
        CONCLUSION_FILE: conclusion_table(summary, coverage, england),
        DEFINITIONS_FILE: pd.DataFrame(DEFINITIONS, columns=["term", "definition", "source"]),
    }
    for path, data in outputs.items():
        data.to_csv(path, index=False)
        print(f"{path.name}: {len(data)} rows")


if __name__ == "__main__":
    main()
