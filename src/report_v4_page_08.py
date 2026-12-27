from dataclasses import dataclass

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from england_positions import TEAM
from report_data import (
    LEAD,
    check_against_catalogue,
    england_rank,
    label_of,
    read,
    single,
)
from report_v4_parts_b import percent
from report_v4_parts_c import (
    DotKey,
    TopFigure,
    arrow_note,
    checked_scope,
    dot_legend,
    figure_row,
    fitted_heading,
    part_pitch,
    ranked,
)
from report_v4_style import (
    BACKGROUND,
    COLUMN_STEPS,
    ENGLAND,
    LESS_CERTAIN,
    LESS_CERTAIN_KEY,
    LINE,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    create_page,
    publish,
)

PREFIX = "v3_p08"
OTHER_TEAMS = "other 23"
TACKLES, CHALLENGED, MIDDLE = "tackles_v_dribbled_past", "short_build_ups_challenged", "pressures_middle"
PITCH_WIDTH_SHARE, PITCH_TOP, PITCH_HEIGHT = 0.262, 0.577, 0.40
PITCH_X = (-0.5, 80.5)
BALL_ZONE = (40, 80)
RIGHT_COLUMN = PAGE_LEFT + 2 * COLUMN_STEPS[3]
SHOWN_PLAYERS = 8
NAMES_WIDTH, VALUES_WIDTH = 0.075, 0.035


@dataclass(frozen=True)
class Shape:
    back: str
    formation: str
    line_size: int
    column: int
    less_certain: bool


SHAPES = (Shape("back four", "4-2-3-1", 4, 0, False), Shape("back three", "3-4-2-1", 5, 1, True))


def checked_row(metric: str, summary: pd.DataFrame, teams: pd.DataFrame) -> pd.Series:
    row = single(summary, metric=metric)
    values = teams[teams["metric"] == metric].set_index("team")["value"]
    if abs(values.drop(TEAM).median() - row["median"]) > 1e-9 or england_rank(values) != row["rank"]:
        raise ValueError(f"{metric}: the team table and the summary disagree")
    return row


def figures(summary: pd.DataFrame, teams: pd.DataFrame) -> tuple[TopFigure, ...]:
    labels = {
        TACKLES: ("tackle attempted, not dribbled past", label_of(TACKLES)),
        CHALLENGED: ("of rival short build-ups challenged", label_of(CHALLENGED)),
        MIDDLE: ("of pressures are in the middle third", single(summary, metric=MIDDLE)["rule_result"]),
    }
    rows = {metric: checked_row(metric, summary, teams) for metric in labels}
    return tuple(
        ranked(
            int(row["rank"]), int(row["teams"]), percent(row["value"]), labels[metric][0], percent(row["median"]),
            labels[metric][1] == LEAD, f"{int(row['total'])} of {int(row['n'])}",
        )
        for metric, row in rows.items()
    )


def draw_shape(figure: Figure, roles: pd.DataFrame, shape: Shape) -> None:
    left = PAGE_LEFT + shape.column * COLUMN_STEPS[3]
    part = roles[roles["back"] == shape.back].sort_values("depth_order")
    own, others = part[part["scope"] == TEAM], part[part["scope"] == OTHER_TEAMS]
    detail = f"{own['frames'].iloc[0]} frames{f' · {LESS_CERTAIN}' if shape.less_certain else ''}"
    fitted_heading(figure, left, 0.625, left + PITCH_WIDTH_SHARE, f"{shape.formation} in {own['matches'].iloc[0]} matches", detail)
    ax = part_pitch(figure, (left - 0.002, PITCH_TOP - PITCH_HEIGHT, PITCH_WIDTH_SHARE, PITCH_HEIGHT), PITCH_X)
    ax.add_patch(Rectangle((BALL_ZONE[0], 0), BALL_ZONE[1] - BALL_ZONE[0], 80, facecolor=LINE, alpha=0.35, edgecolor="none", zorder=0.5))
    ax.text(78, 4.5, "ball here", fontsize=SMALL, color=SECONDARY, ha="right", va="center")
    line = own.head(shape.line_size).sort_values("y")
    ax.plot(line["x"], line["y"], color=ENGLAND, linewidth=1.4, zorder=4)
    ax.scatter(others["x"], others["y"], s=95, color=OTHERS, edgecolors=BACKGROUND, linewidth=0.8, zorder=3)
    ax.scatter(own["x"], own["y"], s=125, color=ENGLAND, edgecolors=BACKGROUND, linewidth=1, zorder=5)
    if shape.column == 0:
        arrow_note(ax, "England attack", 75.5, 26, 37)


def draw_players(figure: Figure, players: pd.DataFrame) -> None:
    if players["value"].idxmax() != 0:
        raise ValueError("The first player of the table is not the one who presses most")
    shown = players.head(SHOWN_PLAYERS)
    fitted_heading(
        figure, RIGHT_COLUMN, 0.625, PAGE_RIGHT, f"{shown['player'].iloc[0].split()[-1]} presses most",
        f"% of team pressures while on the pitch · {LESS_CERTAIN}",
    )
    width = PAGE_RIGHT - RIGHT_COLUMN - NAMES_WIDTH - VALUES_WIDTH
    ax = figure.add_axes((RIGHT_COLUMN + NAMES_WIDTH, PITCH_TOP - PITCH_HEIGHT, width, PITCH_HEIGHT))
    ax.axis("off")
    ax.set_xlim(0, shown["value"].max())
    ax.set_ylim(len(shown) - 0.6, -1)
    for y, player in enumerate(shown.itertuples()):
        ax.barh(y, player.value, height=0.36, color=ENGLAND, zorder=2)
        ax.plot([player.median] * 2, [y - 0.32, y + 0.32], color=BACKGROUND, linewidth=5, solid_capstyle="butt", zorder=3)
        ax.plot([player.median] * 2, [y - 0.32, y + 0.32], color=SECONDARY, linewidth=1.8, solid_capstyle="butt", zorder=4)
        ax.text(-NAMES_WIDTH / width, y, player.player.split()[-1], transform=ax.get_yaxis_transform(), fontsize=SMALL, va="center")
        ax.text(
            1 + VALUES_WIDTH / width, y, percent(player.value), transform=ax.get_yaxis_transform(),
            fontsize=SMALL, fontweight=SEMIBOLD, color=ENGLAND, ha="right", va="center",
        )
    ax.text(shown["median"].iloc[0], -0.62, "median for position", fontsize=SMALL, color=SECONDARY, ha="center", va="center")


def build() -> Figure:
    summary, teams, coverage, roles, players = (read(f"{PREFIX}_{name}") for name in ("summary", "teams", "shape_coverage", "shape_roles", "players"))
    check_against_catalogue({metric: single(summary, metric=metric) for metric in (CHALLENGED, TACKLES)})
    frames = single(coverage, scope=TEAM)
    if roles[roles["scope"] == TEAM].drop_duplicates("back")["frames"].sum() != frames["complete"]:
        raise ValueError("The shapes and the coverage table count different frames")
    others = int(summary["teams"].iloc[0]) - 1
    figure = create_page(
        "England are hard to dribble past",
        "Shape and pressing without the ball",
        checked_scope(
            f"Normal time, no rival corners or free kicks. Median: the other {others} teams. {LESS_CERTAIN_KEY}",
            f"Shape: 360 frames showing all ten outfielders ({int(frames['complete'])} of {int(frames['opponent_passes']):,}). Dots: average positions by role.",
        ),
        8,
    )
    figure_row(figure, figures(summary, teams))
    for shape in SHAPES:
        draw_shape(figure, roles, shape)
    dot_legend(figure, PAGE_LEFT, 0.14, (DotKey("England", ENGLAND), DotKey(f"other {others}, same back line", OTHERS)))
    draw_players(figure, players)
    return figure


def main() -> None:
    publish(build, 8)


if __name__ == "__main__":
    main()
