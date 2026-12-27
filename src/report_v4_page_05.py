from dataclasses import dataclass

import pandas as pd
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from lanes_profile import CENTRE, LEFT, RATE_METRIC, RIGHT, SIDES
from report_data import check_against_catalogue, england_rank, read, single
from report_v4_parts_b import LANE_CENTRES, LANE_NAMES, LANE_WIDTHS, percent
from report_v4_style import (
    BACKGROUND,
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    ENGLAND_SCALE,
    LESS_CERTAIN_KEY,
    LINE,
    MEDIUM,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    WHITE,
    KeyFigure,
    clear_axes,
    create_page,
    full_pitch,
    heading,
    key_figures,
    publish,
)

ENTRIES, BOX_ENTRIES = "final_third_entries", "box_entries"
FINAL_THIRD_START, PITCH_LENGTH = 80, 120
PITCH_RECT = (PAGE_LEFT - 0.003, 0.115, 0.52, 0.46)
NUMBER_X, NAME_X = 90.5, 122.5
RIGHT_COLUMN = PAGE_LEFT + 2 * COLUMN_STEPS[3]
RIGHT_COLUMN_WIDTH = PAGE_RIGHT - RIGHT_COLUMN
NAMES_WIDTH = 0.085
LIGHTEST, LANE_GAMMA = 0.1, 1.5
MATCH_ORDER = ("Serbia", "Denmark", "Slovenia", "Slovakia", "Switzerland", "Netherlands", "Spain")
CATALOGUE_METRICS = {"entries_end_wide_right": ENTRIES, "box_entries_wide_right": BOX_ENTRIES}


@dataclass(frozen=True)
class Role:
    metric: str
    role: str
    player: str
    action: str
    cases: str


ROLES = (
    Role(ENTRIES, "made", "Kyle Walker", "makes", "entries"),
    Role(ENTRIES, "received", "Bukayo Saka", "receives", "entry passes"),
    Role(BOX_ENTRIES, "made", "Bukayo Saka", "makes", "box entries"),
)


def check_ranks(summary: pd.DataFrame, teams: pd.DataFrame) -> None:
    for metric in (ENTRIES, BOX_ENTRIES, RATE_METRIC):
        for side in SIDES:
            values = teams[(teams["metric"] == metric) & (teams["side"] == side)].set_index("team")["value"]
            if england_rank(values) != single(summary, metric=metric, side=side)["rank"]:
                raise ValueError(f"{metric}, {side}: the team table and the summary disagree")


def figures(summary: pd.DataFrame) -> tuple[KeyFigure, ...]:
    entries = single(summary, metric=ENTRIES, side=RIGHT)
    box = single(summary, metric=BOX_ENTRIES, side=LEFT)
    shots = single(summary, metric=RATE_METRIC, side=LEFT)
    return (
        KeyFigure(percent(entries["value"]), "of final-third entries end in the right lane", percent(entries["median"]), int(entries["rank"]), int(entries["teams"]), True),
        KeyFigure(percent(box["value"]), "of box entries start in the left lane", percent(box["median"]), int(box["rank"]), int(box["teams"]), True),
        KeyFigure(
            f"{int(shots['total'])} of {int(shots['n'])}", f"left entries were the last before a shot ({percent(shots['value'])})", percent(shots["median"]),
            int(shots["rank"]), int(shots["teams"]), True,
        ),
    )


def draw_lanes(figure: Figure, summary: pd.DataFrame) -> None:
    shares = summary.loc[summary["metric"] == ENTRIES, "value"]
    scale = PowerNorm(LANE_GAMMA, shares.min(), shares.max())
    ax = full_pitch(figure, PITCH_RECT)
    top = 0.0
    for side in SIDES:
        row = single(summary, metric=ENTRIES, side=side)
        shade = LIGHTEST + (1 - LIGHTEST) * float(scale(row["value"]))
        text_colour = WHITE if shade > 0.55 else ENGLAND
        ax.add_patch(
            Rectangle((FINAL_THIRD_START, top), PITCH_LENGTH - FINAL_THIRD_START, LANE_WIDTHS[side], facecolor=ENGLAND_SCALE(shade), edgecolor=BACKGROUND, linewidth=2, zorder=0.6)
        )
        top += LANE_WIDTHS[side]
        centre = LANE_CENTRES[side]
        ax.text(NUMBER_X, centre - 2, percent(row["value"]), fontsize=25, fontweight=SEMIBOLD, color=text_colour, ha="center", va="center", zorder=5)
        ax.text(NUMBER_X, centre + 5.2, f"median {percent(row['median'])}", fontsize=SMALL, color=text_colour, ha="center", va="center", zorder=5)
        ax.text(NAME_X, centre - 2, LANE_NAMES[side].capitalize(), fontsize=BODY_SIZE + 1, fontweight=MEDIUM, va="center")
        ax.text(NAME_X, centre + 2.4, f"{LANE_WIDTHS[side]:.0f} yards", fontsize=SMALL, color=SECONDARY, va="center")
    ax.annotate("", (44, 76), (22, 76), arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 1})
    ax.text(20.5, 76, "England attack", fontsize=SMALL, color=SECONDARY, ha="right", va="center")


def draw_matches(figure: Figure, matches: pd.DataFrame) -> None:
    entries = matches[matches["metric"] == ENTRIES].pivot(index="opponent", columns="side", values="value").loc[list(MATCH_ORDER)] * 100
    ahead = int((entries[RIGHT] > entries[LEFT]).sum())
    heading(figure, RIGHT_COLUMN, 0.625, f"Right beats left in {ahead} of {len(entries)} matches", "% of entries")
    ax = figure.add_axes((RIGHT_COLUMN + NAMES_WIDTH, 0.342, RIGHT_COLUMN_WIDTH - NAMES_WIDTH, 0.235))
    clear_axes(ax)
    for y, (left, right) in enumerate(zip(entries[LEFT], entries[RIGHT])):
        ax.plot([left, right], [y, y], color=LINE, linewidth=2, zorder=1)
        ax.scatter([left], [y], s=48, color=OTHERS, zorder=2)
        ax.scatter([right], [y], s=48, color=ENGLAND, zorder=3)
        for value, other, colour in ((left, right, SECONDARY), (right, left, ENGLAND)):
            ax.text(value + (2 if value > other else -2), y, f"{value:.0f}", fontsize=SMALL, color=colour, ha="left" if value > other else "right", va="center")
    ax.text(entries[LEFT].iloc[0], -0.85, "left", fontsize=SMALL, color=SECONDARY, ha="center", va="center")
    ax.text(entries[RIGHT].iloc[0], -0.85, "right", fontsize=SMALL, color=ENGLAND, fontweight=SEMIBOLD, ha="center", va="center")
    ax.set_xlim(8, 54)
    ax.set_ylim(len(entries) - 0.5, -1.2)
    ax.set_xticks([])
    ax.set_yticks([])
    for y, opponent in enumerate(entries.index):
        ax.text(-NAMES_WIDTH / (RIGHT_COLUMN_WIDTH - NAMES_WIDTH), y, opponent, transform=ax.get_yaxis_transform(), fontsize=SMALL, va="center")


def draw_roles(figure: Figure, players: pd.DataFrame) -> None:
    heading(figure, RIGHT_COLUMN, 0.29, "Walker and Saka lead the right")
    ax = figure.add_axes((RIGHT_COLUMN, 0.105, RIGHT_COLUMN_WIDTH, 0.155))
    ax.axis("off")
    for y, role in enumerate(ROLES):
        row = single(players, metric=role.metric, role=role.role, player=role.player)
        ax.barh(y + 0.22, 1, height=0.16, color=LINE)
        ax.barh(y + 0.22, row["total"] / row["n"], height=0.16, color=ENGLAND)
        ax.text(0, y - 0.13, f"{role.player.split()[-1]} {role.action}", fontsize=SMALL, va="center")
        ax.text(1, y - 0.13, f"{int(row['total'])} of {int(row['n'])} {role.cases}", fontsize=SMALL, color=SECONDARY, ha="right", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(len(ROLES) - 0.6, -0.4)


def build() -> Figure:
    summary, teams, matches, players = (read(f"lanes_profile_{name}") for name in ("summary", "teams", "matches", "players"))
    check_against_catalogue({label: single(summary, metric=metric, side=RIGHT) for label, metric in CATALOGUE_METRICS.items()})
    check_ranks(summary, teams)
    figure = create_page(
        "England arrive down their right; their left creates little",
        "Where England enter the final third",
        (
            f"{matches['opponent'].nunique()} matches, normal time. Median: the other {int(summary['teams'].iloc[0]) - 1} teams.",
            f"Rival and score not controlled. {LESS_CERTAIN_KEY}",
        ),
        5,
    )
    key_figures(figure, figures(summary))
    cases = int(single(summary, metric=ENTRIES, side=CENTRE)["n"])
    heading(figure, PAGE_LEFT, 0.625, "England's right lane gets the most entries", f"{cases} final-third entries")
    draw_lanes(figure, summary)
    draw_matches(figure, matches)
    draw_roles(figure, players)
    return figure


def main() -> None:
    publish(build, 5)


if __name__ == "__main__":
    main()
