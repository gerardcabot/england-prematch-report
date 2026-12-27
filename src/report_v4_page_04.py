from dataclasses import dataclass

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from players_common import MIN_ATTEMPTS, MIN_MINUTES
from report_data import (
    LEAD,
    SOLID,
    check_against_catalogue,
    england_rank,
    ordinal,
    read,
    single,
)
from report_v4_parts_b import cropped_pitch, percent
from report_v4_style import (
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    HEADING_SIZE,
    KEY_RANK_Y,
    LESS_CERTAIN,
    LESS_CERTAIN_KEY,
    LINE,
    MEDIUM,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    KeyFigure,
    create_page,
    heading,
    key_figures,
    leave_uncounted,
    publish,
    text_width,
)
from rivals_pressing import HIGH_TURNOVER_METRES
from v3_p04_after_regain import CATALOGUE_METRIC, LONG_POSSESSIONS, OUTSIDE_FINAL, REACH

FREE, PRESSED = "long_when_not_pressed", "long_when_pressed"
REACH_BY_PRESSURE = ("reach_final_third_not_pressed", "reach_final_third_pressed")
MAP_WIDTH, MAP_BOTTOM, MAP_HEIGHT = 0.315, 0.125, 0.448
MAP_X, MAP_Y = (-0.8, 93), (80.8, -0.8)
SIDE_X = PAGE_LEFT + 3 * COLUMN_STEPS[4]
SIDE_WIDTH = PAGE_RIGHT - SIDE_X
POINTS_PER_SHARE = 30
THIRD_NAMES = {"own": "Won in own third", "middle": "Won in middle third"}


@dataclass(frozen=True)
class PassMap:
    left: float
    pressed: bool
    metric: str
    title: str
    target: str
    long: bool


MAPS = (
    PassMap(PAGE_LEFT, False, FREE, "Not pressed, Pickford often finds Stones", "Stones", False),
    PassMap(PAGE_LEFT + MAP_WIDTH + 0.015, True, PRESSED, "Pressed, he often goes long to Kane", "Kane", True),
)
LABELS = {
    (False, False, "left"): (0, -6, "center"),
    (False, False, "centre"): (1, 8.5, "left"),
    (False, False, "right"): (0, 6, "center"),
    (False, True, "left"): (2, 0, "left"),
    (False, True, "centre"): (2, 0, "left"),
    (False, True, "right"): (0, 6, "center"),
    (True, False, "left"): (2.5, 1, "left"),
    (True, False, "centre"): (2, -2, "left"),
    (True, False, "right"): (0, 6, "center"),
    (True, True, "left"): (-2, -6.5, "center"),
    (True, True, "centre"): (2, 0, "left"),
    (True, True, "right"): (0, 6, "center"),
}


def figures(regains: pd.DataFrame, regain_teams: pd.DataFrame, rule: pd.DataFrame) -> tuple[KeyFigure, ...]:
    long_spells, deep = single(regains, metric=LONG_POSSESSIONS), single(regains, third="own", metric=REACH)
    for row, part in ((long_spells, regain_teams), (deep, regain_teams[regain_teams["third"] == "own"])):
        values = part[part["metric"] == row["metric"]].set_index("team")["value"]
        if england_rank(values) != row["rank"]:
            raise ValueError(f"{row['metric']}: the team table and the summary disagree")
    kicks = {metric: single(read("goalkeeper_summary"), topic="pickford", metric=metric) for metric in (FREE, PRESSED)}
    keeper = [
        KeyFigure(
            percent(row["pct"] / 100), label, percent(row["peer_median_pct"] / 100), int(row["rank_high_to_low"]), int(row["peers"]) + 1,
            single(rule, metric=metric)["rule_result"] != SOLID,
        )
        for (metric, row), label in zip(kicks.items(), ("Pickford long, not pressed", "Pickford long, pressed"), strict=True)
    ]
    return (
        KeyFigure(
            percent(long_spells["value"]), "of possessions last 45+ seconds", percent(long_spells["median"]), int(long_spells["rank"]),
            int(long_spells["teams"]), long_spells["rule_result"] == LEAD,
        ),
        *keeper,
        KeyFigure(
            percent(deep["value"]), "of deep ball wins attack fast", percent(deep["median"]), int(deep["rank"]), int(deep["teams"]),
            deep["rule_result"] == LEAD,
        ),
    )


def name_keepers(figure: Figure, items: tuple[KeyFigure, ...]) -> None:
    for position, item in enumerate(items):
        if item.label.startswith("Pickford"):
            start = PAGE_LEFT + position * COLUMN_STEPS[4] + text_width(f"{ordinal(item.rank)} of {item.teams} ", SMALL, SEMIBOLD)
            figure.text(start, KEY_RANK_Y, "keepers", fontsize=SMALL, fontweight=SEMIBOLD, color=ENGLAND, va="center")


def target_text(group: pd.Series) -> str:
    names = group["top_targets"].split(", ")
    each = " each" if len(names) > 1 else ""
    return f"{', '.join(names)}\n{group['top_target_passes']}{each} of {group['passes']}"


def check_target(pass_map: PassMap, groups: pd.DataFrame) -> None:
    biggest = groups.loc[groups["passes"].idxmax()]
    if biggest["top_targets"] != pass_map.target or biggest["long"] != pass_map.long:
        raise ValueError(f"{pass_map.title}: the biggest group no longer says so")


def draw_map(figure: Figure, pass_map: PassMap, groups: pd.DataFrame) -> None:
    part = groups[groups["pressed"] == pass_map.pressed]
    check_target(pass_map, part)
    if part["passes"].sum() != part["n"].iloc[0]:
        raise ValueError(f"{pass_map.title}: the groups do not hold every pass")
    heading(figure, pass_map.left, 0.625, pass_map.title, f"{part['n'].iloc[0]} passes")
    ax = cropped_pitch(figure, (pass_map.left, MAP_BOTTOM, MAP_WIDTH, MAP_HEIGHT), MAP_X, MAP_Y)
    for _, group in part.sort_values("long").iterrows():
        colour, text_colour = (ENGLAND, ENGLAND) if group["long"] else (OTHERS, SECONDARY)
        width = POINTS_PER_SHARE * group["passes"] / group["n"]
        ax.add_patch(
            FancyArrowPatch(
                (group["x"], group["y"]), (group["end_x"], group["end_y"]), color=colour, linewidth=0, zorder=4 + group["long"], shrinkA=0, shrinkB=0,
                arrowstyle=f"simple,tail_width={width},head_width={width + 7},head_length={width + 5}",
            )
        )
        right, down, align = LABELS[group["pressed"], group["long"], group["end_lane_england_view"]]
        label = ax.text(
            group["end_x"] + right, group["end_y"] + down, target_text(group), fontsize=SMALL, fontweight=MEDIUM, color=text_colour, ha=align,
            va="center", linespacing=0.7, zorder=7,
        )
        leave_uncounted(label)


def draw_key(figure: Figure) -> None:
    y = 0.15
    for x, name, colour in ((PAGE_LEFT, "long pass", ENGLAND), (PAGE_LEFT + 0.09, "short pass", OTHERS)):
        figure.add_artist(Line2D((x, x + 0.016), (y, y), color=colour, linewidth=4, solid_capstyle="butt"))
        figure.text(x + 0.021, y, name, fontsize=SMALL, color=SECONDARY, va="center")
    figure.text(PAGE_LEFT + 0.19, y, "Arrow: average. Name: main receiver.", fontsize=SMALL, color=SECONDARY, va="center")


def draw_regains(figure: Figure, regains: pd.DataFrame) -> None:
    rows = {third: single(regains, third=third, metric=REACH) for third in (*THIRD_NAMES, "final")}
    if any(rows[third]["value"] >= rows[third]["median"] or rows[third]["rule_result"] != LEAD for third in THIRD_NAMES):
        raise ValueError("The heading says England attack fast less often: both thirds must be below the median and less certain")
    figure.text(SIDE_X, 0.6115, "After winning the ball,\nEngland attack fast less often", fontsize=HEADING_SIZE, fontweight=SEMIBOLD, va="center", linespacing=0.75)
    figure.text(
        SIDE_X, 0.556, f"ball wins that reach the final third\nwithin 15 s · {LESS_CERTAIN}", fontsize=SMALL, color=SECONDARY, va="center", linespacing=0.75
    )
    ax = figure.add_axes((SIDE_X, 0.334, SIDE_WIDTH, 0.189))
    ax.axis("off")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(2.05, -0.1)
    for y, (third, name) in enumerate(THIRD_NAMES.items()):
        row = rows[third]
        ax.text(0, y + 0.12, name, fontsize=BODY_SIZE, va="center")
        ax.text(0.5, y + 0.12, percent(row["value"]), fontsize=HEADING_SIZE, fontweight=SEMIBOLD, color=ENGLAND, ha="right", va="center")
        ax.barh(y + 0.4, 0.5, height=0.13, color=LINE, alpha=0.5)
        ax.barh(y + 0.4, row["value"], height=0.13, color=ENGLAND)
        ax.plot([row["median"]] * 2, [y + 0.28, y + 0.52], color=SECONDARY, linewidth=1.4)
        ax.text(0, y + 0.68, f"{int(row['total'])} of {int(row['n'])}", fontsize=SMALL, color=SECONDARY, va="center")
        ax.text(0.5, y + 0.68, f"median {percent(row['median'])}", fontsize=SMALL, color=SECONDARY, ha="right", va="center")
    figure.text(SIDE_X, 0.331, f"Won in final third: {int(rows['final']['n'])}, too few to compare", fontsize=SMALL, color=SECONDARY, va="center")


def draw_not_found(figure: Figure, outcomes: pd.DataFrame) -> None:
    counts, total = outcomes.set_index("outcome")["count"], int(outcomes["n"].iloc[0])
    figure.text(SIDE_X, 0.265, "Not found: that pressing\nEngland high pays", fontsize=HEADING_SIZE, fontweight=SEMIBOLD, va="center", linespacing=0.75)
    figure.text(SIDE_X, 0.219, f"{total} high-pressed possessions", fontsize=SMALL, color=SECONDARY, va="center")
    for y, name, text, colour in ((0.175, "england_shot", "England shots", ENGLAND), (0.13, "rival_shot_next", "rival shots next", SECONDARY)):
        figure.text(SIDE_X, y, str(counts[name]), fontsize=18, fontweight=SEMIBOLD, color=colour, va="center")
        figure.text(SIDE_X + 0.022, y - 0.001, text, fontsize=BODY_SIZE, va="center")


def build() -> Figure:
    summary, groups, rule, outcomes, regains, regain_teams = (
        read(f"v3_p04_{name}") for name in ("summary", "pickford_groups", "pickford_rule", "press_outcomes", "regain_summary", "regain_teams")
    )
    check_against_catalogue(
        {metric: single(summary, metric=metric) for metric in REACH_BY_PRESSURE}
        | {CATALOGUE_METRIC: single(regains, third=OUTSIDE_FINAL, metric=REACH)}
    )
    top = single(read("goalkeeper_summary"), topic="pickford", metric="pressed_in_top_3_matches")
    figure = create_page(
        "England build slowly and keep the ball",
        "How England start their attacks",
        (
            f"7 matches, normal time. Median: the other teams. High: \u2264{HIGH_TURNOVER_METRES:.0f} m from England's goal.",
            f"Keepers ranked: {MIN_MINUTES}+ minutes and {MIN_ATTEMPTS}+ passes of that kind. {top['count']:.0f} of {top['n']:.0f} pressed passes: 3 matches. {LESS_CERTAIN_KEY}",
        ),
        4,
    )
    items = figures(regains, regain_teams, rule)
    key_figures(figure, items)
    name_keepers(figure, items)
    for pass_map in MAPS:
        draw_map(figure, pass_map, groups)
    draw_key(figure)
    draw_regains(figure, regains)
    draw_not_found(figure, outcomes)
    return figure


def main() -> None:
    publish(build, 4, max_words=162)


if __name__ == "__main__":
    main()
