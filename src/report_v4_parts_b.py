from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lanes_profile import CENTRE, LEFT, RIGHT
from possession_style_extras import LANE_EDGES_Y
from report_v4_style import SECONDARY, SMALL, full_pitch

PITCH_WIDTH = 80
LANE_CENTRES = {
    LEFT: LANE_EDGES_Y[0] / 2,
    CENTRE: PITCH_WIDTH / 2,
    RIGHT: (LANE_EDGES_Y[-1] + PITCH_WIDTH) / 2,
}
LANE_NAMES = {LEFT: "LEFT", CENTRE: "CENTRE", RIGHT: "RIGHT"}
LANE_WIDTHS = {LEFT: LANE_EDGES_Y[0], CENTRE: LANE_EDGES_Y[-1] - LANE_EDGES_Y[0], RIGHT: PITCH_WIDTH - LANE_EDGES_Y[-1]}


def percent(share: float) -> str:
    return f"{int(share * 100 + 0.5)}%"


def cropped_pitch(figure: Figure, rect: tuple[float, float, float, float], x_range: tuple[float, float], y_range: tuple[float, float]) -> Axes:
    if x_range[0] >= x_range[1] or y_range[0] <= y_range[1]:
        raise ValueError("England attack to the right with their left at the top: x goes up, y goes down")
    ax = full_pitch(figure, rect)
    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.apply_aspect()
    return ax


def attack_arrow(ax: Axes, x: float, y: float, length: float) -> None:
    ax.annotate("", (x + length, y), (x, y), arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 1})
    ax.text(x - 1.5, y, "England attack", fontsize=SMALL, color=SECONDARY, ha="right", va="center")
