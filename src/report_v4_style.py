import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.image import imread
from matplotlib.text import Text
from matplotlib.textpath import text_to_path
from mplsoccer import Pitch

from build_up import PROCESSED_DIR
from england_positions import TEAM
from report_data import ordinal

PAGE_SIZE = (11.69, 8.27)
OUTPUT_DIR = PROCESSED_DIR.parents[1] / "output" / "report"
SOURCE = "Source: StatsBomb open data, Euro 2024"
LOGO_FILE = PROCESSED_DIR.parents[1] / "assets" / "statsbomb_logo.png"
LOGO_HEIGHT, LOGO_RIGHT = 0.022, 0.915
LESS_CERTAIN = "less certain"
LESS_CERTAIN_KEY = "Less certain: few cases, or one match can change it."

MAX_WORDS = 150
UNCOUNTED = "uncounted"
ORDINAL = re.compile(r"\d+(st|nd|rd|th)\W*")
OVERVIEW, THE_TEAM, WITH_BALL, WITHOUT_BALL, SET_PIECES = "OVERVIEW", "THE TEAM", "WITH THE BALL", "WITHOUT THE BALL", "SET PIECES"
PAGE_SECTIONS = {
    1: OVERVIEW,
    2: THE_TEAM,
    3: THE_TEAM,
    4: WITH_BALL,
    5: WITH_BALL,
    6: WITH_BALL,
    7: WITH_BALL,
    8: WITHOUT_BALL,
    9: WITHOUT_BALL,
    10: SET_PIECES,
}

BACKGROUND = "#FAF9F6"
INK = "#1A1A1A"
SECONDARY = "#6B6B6B"
OTHERS = "#BDBBB5"
LINE = "#D3D1CA"
ENGLAND = "#1D3557"
WHITE = "#FFFFFF"

PREFERRED_FONT, FALLBACK_FONT = "Mukta Mahee", "DejaVu Sans"
MEDIUM, SEMIBOLD, BOLD = 500, 600, 700
FONT_DIR = LOGO_FILE.parent / "fonts"
FONT_FILES = ("MuktaMahee-Regular.ttf", "MuktaMahee-Medium.ttf", "MuktaMahee-SemiBold.ttf", "MuktaMahee-Bold.ttf")
TITLE_SIZE, SUBTITLE_SIZE, HEADING_SIZE, BODY_SIZE, SMALL = 23, 12.5, 13, 10.5, 9.5
FIGURE_SIZE = 30

PREVIEW_DIR = OUTPUT_DIR / "preview_v4"
DPI = 300
PAGE_LEFT, PAGE_RIGHT = 0.06, 0.95
TITLE_Y, SUBTITLE_Y = 0.928, 0.884
COLUMN_STEPS = {3: 0.295, 4: 0.2275}
KEY_RANK_Y, KEY_VALUE_Y, KEY_LABEL_Y, KEY_TYPICAL_Y = 0.808, 0.762, 0.717, 0.693
FOOTER_LINE_Y, FOOTER_Y = 0.074, 0.042

ENGLAND_SCALE = LinearSegmentedColormap.from_list("england", [BACKGROUND, ENGLAND])

plt.rcParams.update({"pdf.fonttype": 42, "font.family": FALLBACK_FONT, "savefig.dpi": 300})


@dataclass(frozen=True)
class KeyFigure:
    value: str
    label: str
    typical: str
    rank: int
    teams: int
    less_certain: bool = False


@dataclass(frozen=True)
class PlainFigure:
    value: str
    label: str
    detail: str = ""


def register_fonts() -> None:
    fontManager.ttflist = [entry for entry in fontManager.ttflist if entry.name != PREFERRED_FONT]
    for name in FONT_FILES:
        fontManager.addfont(FONT_DIR / name)


register_fonts()


def font_family() -> str:
    return PREFERRED_FONT if PREFERRED_FONT in fontManager.get_font_names() else FALLBACK_FONT


def page_fonts() -> AbstractContextManager[None]:
    return plt.rc_context({"font.family": font_family(), "text.color": INK, "text.hinting": "none", "text.hinting_factor": 1})


def text_width(text: str, size: float, weight: int = 400) -> float:
    font = FontProperties(family=font_family(), size=size, weight=weight)
    return text_to_path.get_text_width_height_descent(text, font, False)[0] / 72 / PAGE_SIZE[0]


def check_fits(text: str, size: float, start: float, end: float, weight: int = 400) -> None:
    if start + text_width(text, size, weight) > end:
        raise ValueError(f"The text does not fit before {end}: {text!r}")


def leave_uncounted(text: Text) -> Text:
    text.set_gid(UNCOUNTED)
    return text


def word_count(figure: Figure) -> int:
    axis_marks: set[Artist] = {
        text for ax in figure.axes for axis in (ax.xaxis, ax.yaxis) for text in axis.get_ticklabels(which="both")
    }
    texts = {text for text in figure.findobj(Text) if text.get_visible() and text.get_gid() != UNCOUNTED} - axis_marks
    words = [word for text in texts for word in text.get_text().split()]
    return sum(any(letter.isalpha() for letter in word) and not ORDINAL.fullmatch(word) for word in words)


def add_logo(figure: Figure) -> None:
    logo = imread(LOGO_FILE)
    width = LOGO_HEIGHT * PAGE_SIZE[1] * logo.shape[1] / logo.shape[0] / PAGE_SIZE[0]
    ax = figure.add_axes((LOGO_RIGHT - width, FOOTER_Y - LOGO_HEIGHT / 2, width, LOGO_HEIGHT))
    ax.imshow(logo)
    ax.axis("off")


def create_page(title: str, subtitle: str, scope: tuple[str, ...], page_number: int) -> Figure:
    if len(scope) > 2:
        raise ValueError("The footer has at most two lines")
    figure = plt.figure(figsize=PAGE_SIZE, facecolor=BACKGROUND)
    section = PAGE_SECTIONS[page_number]
    check_fits(title, TITLE_SIZE, PAGE_LEFT, PAGE_RIGHT - text_width(section, SMALL, SEMIBOLD) - 0.02, BOLD)
    figure.text(PAGE_LEFT, TITLE_Y, title, fontsize=TITLE_SIZE, fontweight=BOLD, va="center")
    figure.text(PAGE_LEFT, SUBTITLE_Y, subtitle, fontsize=SUBTITLE_SIZE, color=SECONDARY, va="center")
    leave_uncounted(figure.text(PAGE_RIGHT, TITLE_Y, section, fontsize=SMALL, fontweight=SEMIBOLD, color=ENGLAND, ha="right", va="center"))
    figure.add_artist(plt.Line2D((PAGE_LEFT, PAGE_RIGHT), (FOOTER_LINE_Y, FOOTER_LINE_Y), color=LINE, linewidth=0.7))
    figure.text(PAGE_LEFT, FOOTER_Y, "\n".join((f"{SOURCE}. {scope[0]}", *scope[1:])), fontsize=8.5, color=SECONDARY, va="center", linespacing=0.9)
    figure.text(PAGE_RIGHT, FOOTER_Y, str(page_number), fontsize=SMALL, color=SECONDARY, ha="right", va="center")
    add_logo(figure)
    return figure


def key_figures(figure: Figure, items: tuple[KeyFigure, ...]) -> None:
    step = COLUMN_STEPS[len(items)]
    for position, item in enumerate(items):
        x = PAGE_LEFT + position * step
        check_fits(item.label, BODY_SIZE, x, x + step)
        figure.text(x, KEY_RANK_Y, f"{ordinal(item.rank)} of {item.teams}", fontsize=SMALL, fontweight=SEMIBOLD, color=ENGLAND, va="center")
        figure.text(x, KEY_VALUE_Y, item.value, fontsize=FIGURE_SIZE, fontweight=SEMIBOLD, va="center")
        figure.text(x, KEY_LABEL_Y, item.label, fontsize=BODY_SIZE, va="center")
        note = f" · {LESS_CERTAIN}" if item.less_certain else ""
        figure.text(x, KEY_TYPICAL_Y, f"median {item.typical}{note}", fontsize=SMALL, color=SECONDARY, va="center")


def plain_figures(figure: Figure, items: tuple[PlainFigure, ...]) -> None:
    step = COLUMN_STEPS[len(items)]
    for position, item in enumerate(items):
        x = PAGE_LEFT + position * step
        check_fits(item.label, BODY_SIZE, x, x + step)
        figure.text(x, KEY_VALUE_Y, item.value, fontsize=FIGURE_SIZE, fontweight=SEMIBOLD, va="center")
        figure.text(x, KEY_LABEL_Y, item.label, fontsize=BODY_SIZE, va="center")
        if item.detail:
            figure.text(x, KEY_TYPICAL_Y, item.detail, fontsize=SMALL, color=SECONDARY, va="center")


def dot_strip(ax: Axes, values: pd.Series, typical: float, margin: float = 1.06) -> None:
    span = (values - typical).abs().max() * margin
    ax.axis("off")
    ax.set_xlim(typical - span, typical + span)
    ax.set_ylim(-1, 1)
    ax.axhline(0, color=LINE, linewidth=0.8, zorder=1)
    ax.scatter(values.drop(TEAM), [0] * (len(values) - 1), s=16, color=OTHERS, edgecolors=BACKGROUND, linewidth=0.5, zorder=2)
    ax.plot([typical, typical], [-0.9, 0.9], color=SECONDARY, linewidth=1.2, zorder=3)
    ax.scatter([values[TEAM]], [0], s=75, color=ENGLAND, edgecolors=BACKGROUND, linewidth=1, zorder=4)


def heading(figure: Figure, x: float, y: float, title: str, detail: str = "") -> None:
    figure.text(x, y, title, fontsize=HEADING_SIZE, fontweight=SEMIBOLD, va="center")
    if detail:
        figure.text(x, y - 0.027, detail, fontsize=SMALL, color=SECONDARY, va="center")


def clear_axes(ax: Axes) -> None:
    ax.set_facecolor("none")
    ax.tick_params(length=0, colors=SECONDARY, labelsize=SMALL)
    for spine in ax.spines.values():
        spine.set_visible(False)


def full_pitch(figure: Figure, rect: tuple[float, float, float, float]) -> Axes:
    pitch = Pitch(pitch_type="statsbomb", pitch_color="none", line_color=OTHERS, linewidth=0.9, pad_left=0.5, pad_right=0.5, pad_top=0.5, pad_bottom=0.5)
    ax = figure.add_axes(rect)
    pitch.draw(ax=ax)
    ax.set_anchor("NW")
    ax.apply_aspect()
    return ax


def publish(build: Callable[[], Figure], page_number: int, max_words: int = MAX_WORDS) -> None:
    with page_fonts():
        figure = build()
        words = word_count(figure)
        if words > max_words:
            raise ValueError(f"Page {page_number} has {words} words, at most {max_words} are allowed")
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        output = PREVIEW_DIR / f"page_{page_number:02d}.png"
        figure.savefig(output, dpi=DPI, facecolor=BACKGROUND)
        plt.close(figure)
    print(f"{output.name}: {words} words, {font_family()}")
