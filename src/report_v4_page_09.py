import math

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from england_positions import TEAM
from lanes_profile import RIGHT, SIDES
from report_data import LEAD, england_rank, label_of, label_row, read, single
from report_v4_parts_b import LANE_CENTRES, LANE_NAMES, LANE_WIDTHS, percent
from report_v4_parts_c import (
    RIVAL,
    RIVAL_SCALE,
    TopFigure,
    arrow_note,
    checked_scope,
    figure_row,
    fitted_heading,
    part_pitch,
    ranked,
    rival_to_england_view,
)
from report_v4_style import (
    BACKGROUND,
    BODY_SIZE,
    ENGLAND,
    INK,
    LESS_CERTAIN,
    LESS_CERTAIN_KEY,
    MEDIUM,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    WHITE,
    create_page,
    full_pitch,
    publish,
)

PREFIX = "v3_p09"
XG, REACH, FAST = "xg_against_open_play", "rivals_reach_final_third", "losses_rival_reaches_final_third"
BLOCK_BOTTOM, BLOCK_HEIGHT, NOTE_Y = 0.155, 0.42, 0.122
SHOT_RECT = (PAGE_LEFT - 0.003, BLOCK_BOTTOM, 0.25, BLOCK_HEIGHT)
SHOT_X, SHOT_Y = (-0.6, 40), (16, 64)
XG_AREA = 1300
LEGEND_X, LEGEND_TEXT_X = 0.332, 0.356
LEGEND_ROWS = (("goal", 0.1, True, 0.54), ("no goal", 0.1, False, 0.505), ("5% xG", 0.05, False, 0.45), ("50% xG", 0.5, False, 0.4))
LANES_LEFT = 0.45
LANES_RECT = (LANES_LEFT - 0.003, BLOCK_BOTTOM, 0.46, BLOCK_HEIGHT)
FINAL_THIRD_END = 40
NUMBER_X, NAME_X = 31, 122.5


def matches_below(lanes_by_opponent: pd.DataFrame, lane: str) -> tuple[int, int]:
    shares = lanes_by_opponent[lanes_by_opponent["lane"] == lane].pivot(index="opponent", columns="sample", values="value")
    return int((shares["vs_england"] < shares["other"]).sum()), len(shares)


def figures(teams: pd.DataFrame, counts: pd.DataFrame) -> tuple[TopFigure, ...]:
    labels = {XG: "open-play xG against per 90", REACH: "of rival possessions reach final third", FAST: "of lost balls become fast attacks"}
    items = []
    for metric, label in labels.items():
        catalogue = label_row(metric)
        values = teams[teams["metric"] == metric].set_index("team")["value"]
        if abs(values.drop(TEAM).median() - catalogue["median"]) > 1e-9 or abs(values[TEAM] - catalogue["value"]) > 1e-9:
            raise ValueError(f"{metric}: the team table and the label catalogue disagree")
        number = "{:.1f}".format if metric == XG else percent
        items.append(
            ranked(england_rank(values), len(values), number(values[TEAM]), label, number(catalogue["median"]), label_of(metric) == LEAD)
        )
    everything = counts.loc["all"]
    goals = TopFigure(str(everything["goals"]), "conceded", f"from {everything['shots']} shots", "Goals")
    return (*items, goals)


def draw_shots(figure: Figure, shots: pd.DataFrame, counts: pd.DataFrame) -> None:
    box, outside, everything = (counts.loc[group] for group in ("in_box", "outside_box", "all"))
    fitted_heading(
        figure, PAGE_LEFT, 0.625, LANES_LEFT - 0.02, f"{box['shots']} of the {everything['shots']} shots came from inside the box",
        f"Goals: {box['goals']} from inside, {outside['goals']} from outside",
    )
    ax = part_pitch(figure, SHOT_RECT, SHOT_X, SHOT_Y)
    x, y = rival_to_england_view(shots["x"], shots["y"])
    placed = shots.assign(x=x, y=y).sort_values("xg", ascending=False)
    shown = placed[placed["x"].between(0, SHOT_X[1]) & placed["y"].between(*SHOT_Y)]
    hidden = placed.drop(shown.index)
    if len(shots) != everything["shots"] or len(hidden) != 1 or hidden["goal"].any():
        raise ValueError("The note says that one shot, not a goal, is outside the map")
    for goal, order in ((False, 4), (True, 5)):
        part = shown[shown["goal"] == goal]
        ax.scatter(
            part["x"], part["y"], s=XG_AREA * part["xg"], color=RIVAL if goal else OTHERS, alpha=1 if goal else 0.8,
            edgecolors=BACKGROUND, linewidth=0.8, zorder=order,
        )
    for label, xg, goal, height in LEGEND_ROWS:
        figure.add_artist(
            plt.Line2D(
                [LEGEND_X], [height], transform=figure.transFigure, marker="o", markersize=math.sqrt(XG_AREA * xg), linewidth=0,
                markerfacecolor=RIVAL if goal else OTHERS, markeredgecolor=BACKGROUND,
            )
        )
        figure.text(LEGEND_TEXT_X, height, label, fontsize=SMALL, color=SECONDARY, va="center")
    arrow_note(ax, "Rivals attack", 60.4, 6, 1.5)
    figure.text(PAGE_LEFT, NOTE_Y, f"Not shown: 1 shot from {hidden['x'].iloc[0]:.0f} yards out", fontsize=SMALL, color=SECONDARY, va="center")


def draw_lanes(figure: Figure, lanes: pd.DataFrame, lanes_by_opponent: pd.DataFrame, reference: pd.DataFrame) -> None:
    rows = {side: {sample: single(lanes, lane=side, sample=sample) for sample in ("vs_england", "other")} for side in SIDES}
    faced, usual = (rows[RIGHT][sample]["value"] for sample in ("vs_england", "other"))
    below, matches = matches_below(lanes_by_opponent, RIGHT)
    cases = int(rows[RIGHT]["vs_england"]["n"])
    fitted_heading(
        figure, LANES_LEFT, 0.625, PAGE_RIGHT, f"{percent(faced)} came down England's right; usual is {percent(usual)}",
        f"{cases} rival final-third entries · usual: their other matches · {LESS_CERTAIN}",
    )
    shares = reference.loc[reference["metric"] == "final_third_entries", "value"]
    lowest, highest = shares.min(), shares.max()
    ax = full_pitch(figure, LANES_RECT)
    top = 0.0
    for side in SIDES:
        value, other = (rows[side][sample]["value"] for sample in ("vs_england", "other"))
        shade = (value - lowest) / (highest - lowest)
        colour = WHITE if shade > 0.6 else INK
        ax.add_patch(Rectangle((0, top), FINAL_THIRD_END, LANE_WIDTHS[side], facecolor=RIVAL_SCALE(shade), edgecolor=BACKGROUND, linewidth=2, zorder=0.6))
        if side == RIGHT:
            ax.add_patch(
                Rectangle((0.4, top + 0.4), FINAL_THIRD_END - 0.8, LANE_WIDTHS[side] - 0.8, facecolor="none", edgecolor=ENGLAND, linewidth=3, zorder=4)
            )
            colour = ENGLAND
        top += LANE_WIDTHS[side]
        centre = LANE_CENTRES[side]
        ax.text(NUMBER_X, centre - 2.4, percent(value), fontsize=20, fontweight=SEMIBOLD, color=colour, ha="center", va="center", zorder=5)
        ax.text(NUMBER_X, centre + 5.4, f"usual {percent(other)}", fontsize=SMALL, color=colour, ha="center", va="center", zorder=5)
        ax.text(NAME_X, centre - 2.4, LANE_NAMES[side].capitalize(), fontsize=BODY_SIZE + 1, fontweight=MEDIUM, va="center")
        ax.text(NAME_X, centre + 3.4, f"{LANE_WIDTHS[side]:.0f} yards", fontsize=SMALL, color=SECONDARY, va="center")
    arrow_note(ax, "Rivals attack", 75, 74, 50)
    figure.text(LANES_LEFT, NOTE_Y, f"Right: lower than usual in {below} of {matches} matches", fontsize=SMALL, color=SECONDARY, va="center")


def build() -> Figure:
    shots, lanes, lanes_by_opponent, teams = (read(f"{PREFIX}_{name}") for name in ("shots", "lanes", "lanes_by_opponent", "teams"))
    counts = read(f"{PREFIX}_shot_counts").set_index("group").astype("Int64")
    if counts.loc["all", "goals"] != counts.loc["all_goals", "goals"]:
        raise ValueError("The page says that the map shows every goal conceded")
    matches = shots["match_id"].nunique()
    figure = create_page(
        "Opponents arrived less often, and less down England's right",
        "What England concede",
        checked_scope(
            f"{matches} matches, normal time, no penalties. Median: the other {teams['team'].nunique() - 1} teams.",
            f"Rival and score not controlled. {LESS_CERTAIN_KEY}",
        ),
        9,
    )
    figure_row(figure, figures(teams, counts))
    draw_shots(figure, shots, counts)
    draw_lanes(figure, lanes, lanes_by_opponent, read("lanes_profile_teams"))
    return figure


def main() -> None:
    publish(build, 9)


if __name__ == "__main__":
    main()
