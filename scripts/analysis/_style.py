"""Shared figure style: validated categorical order, one-hue sequential, blue-gray-red diverging."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f5a3a3", "#c42b2c"])
GRAY = "gray"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": "#b3b3b3", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.titlesize": 9.5, "axes.titleweight": "regular", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "lines.linewidth": 2.0, "legend.frameon": False,
        "image.interpolation": "nearest",
    })


def mark(ax, x, y, label, color="#191919", marker="+", **kw):
    """A reference point with a 2px surface ring so it reads on any heat-map value."""
    ax.plot([x], [y], marker=marker, color="white", ms=13, mew=4.0, ls="none")
    ax.plot([x], [y], marker=marker, color=color, ms=11, mew=2.0, ls="none", label=label, **kw)
