"""Academic plotting style shared by all experiments (white background, low-saturation blue palette)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 主色：黑、灰、低饱和度蓝（与 PPT 配色统一）
BLUE = "#2E5C8A"
LIGHT_BLUE = "#8FAAC4"
DARK_BLUE = "#1B3853"
GRAY = "#7F7F7F"
LIGHT_GRAY = "#C9C9C9"
RED = "#A63A3A"
GREEN = "#4F7942"

PALETTE = [BLUE, GRAY, LIGHT_BLUE, "#4F6D8F", DARK_BLUE, LIGHT_GRAY]

_CJK_CANDIDATES = [
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simsun.ttc"),
]


def configure_style() -> str | None:
    """Apply a clean academic style and register an available CJK font."""
    font_name = None
    for candidate in _CJK_CANDIDATES:
        if candidate.exists():
            try:
                font_manager.fontManager.addfont(str(candidate))
                font_name = font_manager.FontProperties(fname=str(candidate)).get_name()
                break
            except Exception:  # pragma: no cover - font issues must not break experiments
                continue
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E3E3E3",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "lines.linewidth": 1.6,
            "font.family": "sans-serif",
        }
    )
    if font_name:
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    return font_name


def save_figure(fig: plt.Figure, path: str | Path, close: bool = True) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return target


def annotate_bars(ax, fmt: str = "{:.1%}", fontsize: int = 8, color: str = "#333333") -> None:
    for patch in ax.patches:
        height = patch.get_height()
        if height == height and height != 0:
            ax.annotate(
                fmt.format(height),
                (patch.get_x() + patch.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                color=color,
            )
