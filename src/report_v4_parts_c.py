from dataclasses import dataclass

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mplsoccer import Pitch

from report_data import ordinal
from report_v4_style import (
    BACKGROUND,
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    FIGURE_SIZE,
    HEADING_SIZE,
    KEY_LABEL_Y,
    KEY_RANK_Y,
    KEY_TYPICAL_Y,
    KEY_VALUE_Y,
    LESS_CERTAIN,
    OTHERS,
    PAGE_LEFT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    SOURCE,
    check_fits,
    heading,
    text_width,
)

RIVAL = "#4A4A4A"
RIVAL_SCALE = LinearSegmentedColormap.from_list("rival", [BACKGROUND, RIVAL])
LOGO_LEFT = 0.81
FOOTER_SIZE = 8.5
KEY_GAP = 0.012
PITCH_LENGTH, PITCH_WIDTH = 120, 80


@dataclass(frozen=True)
class TopFigure:
    value: str
    label: str
    note: str
    top: str
    ranked: bool = False


@dataclass(frozen=True)
class DotKey:
    label: str
    face: str
    edge: str = BACKGROUND


def ranked(
    rank: int, teams: int, value: str, label: str, typical: str, less_certain: bool, cases: str | None = None, unit: str | None = None
) -> TopFigure:
    notes = [*([unit] if unit else []), f"median {typical}", *([cases] if cases else []), *([LESS_CERTAIN] if less_certain else [])]
    return TopFigure(value, label, " · ".join(notes), f"{ordinal(rank)} of {teams}", True)


def figure_row(figure: Figure, items: tuple[TopFigure, ...]) -> None:
    step = COLUMN_STEPS[len(items)]
    for position, item in enumerate(items):
        x = PAGE_LEFT + position * step
        check_fits(item.label, BODY_SIZE, x, x + step - 0.008)
        check_fits(item.note, SMALL, x, x + step - 0.008)
        figure.text(x, KEY_RANK_Y, item.top, fontsize=SMALL, fontweight=SEMIBOLD, color=ENGLAND if item.ranked else SECONDARY, va="center")
        figure.text(x, KEY_VALUE_Y, item.value, fontsize=FIGURE_SIZE, fontweight=SEMIBOLD, va="center")
        figure.text(x, KEY_LABEL_Y, item.label, fontsize=BODY_SIZE, va="center")
        figure.text(x, KEY_TYPICAL_Y, item.note, fontsize=SMALL, color=SECONDARY, va="center")


def fitted_heading(figure: Figure, x: float, y: float, end: float, title: str, detail: str = "") -> None:
    check_fits(title, HEADING_SIZE, x, end, SEMIBOLD)
    check_fits(detail, SMALL, x, end)
    heading(figure, x, y, title, detail)


def checked_scope(*lines: str) -> tuple[str, ...]:
    for line in (f"{SOURCE}. {lines[0]}", *lines[1:]):
        check_fits(line, FOOTER_SIZE, PAGE_LEFT, LOGO_LEFT)
    return lines


def part_pitch(
    figure: Figure, rect: tuple[float, float, float, float], x_range: tuple[float, float], y_range: tuple[float, float] = (-0.5, 80.5)
) -> Axes:
    pitch = Pitch(pitch_type="statsbomb", pitch_color="none", line_color=OTHERS, linewidth=0.9)
    ax = figure.add_axes(rect)
    pitch.draw(ax=ax)
    ax.set_xlim(*x_range)
    ax.set_ylim(y_range[1], y_range[0])
    ax.set_anchor("NW")
    ax.apply_aspect()
    return ax


def rival_to_england_view(x: pd.Series, y: pd.Series) -> tuple[pd.Series, pd.Series]:
    return PITCH_LENGTH - x, PITCH_WIDTH - y


def arrow_note(ax: Axes, text: str, y: float, start: float, end: float) -> None:
    ax.annotate("", (end, y), (start, y), arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 1})
    right = end > start
    ax.text(start - 1.5 if right else start + 1.5, y, text, fontsize=SMALL, color=SECONDARY, ha="right" if right else "left", va="center")


def dot_legend(figure: Figure, x: float, y: float, keys: tuple[DotKey, ...]) -> None:
    for key in keys:
        figure.add_artist(
            Line2D(
                [x + 0.004], [y], transform=figure.transFigure, marker="o", markersize=8, linewidth=0,
                markerfacecolor=key.face, markeredgecolor=key.edge, markeredgewidth=1.3,
            )
        )
        figure.text(x + KEY_GAP, y, key.label, fontsize=SMALL, color=SECONDARY, va="center")
        x += KEY_GAP + text_width(key.label, SMALL) + 0.02
