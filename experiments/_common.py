"""Shared helpers for the experiment scripts: output handling and plot style."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Figure style: drawn at the final size for a two-column paper's full page
# width, with text at 9 / 8 / 7 pt (titles and labels / legends and notes /
# ticks), an open frame and frameless legends.
# ---------------------------------------------------------------------------
PAGE_WIDTH = 7.2  # inches
SIZE_LABEL, SIZE_NOTE, SIZE_TICK = 9, 8, 7

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "font.size": SIZE_LABEL,
        "axes.titlesize": SIZE_LABEL,
        "axes.titlelocation": "left",
        "axes.titleweight": "normal",
        "axes.labelsize": SIZE_LABEL,
        "legend.fontsize": SIZE_NOTE,
        "legend.title_fontsize": SIZE_NOTE,
        "legend.frameon": False,
        "xtick.labelsize": SIZE_TICK,
        "ytick.labelsize": SIZE_TICK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "errorbar.capsize": 2,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# One colour and marker per method in every figure (Okabe-Ito colours, which
# stay distinguishable under the common forms of colour-vision deficiency, and
# a distinct marker as a second cue). BaM-SVGD, the method studied, is the
# focal series: saturated, thicker and drawn on top.
FOCAL = "BaM-SVGD"
METHOD_STYLE = {
    "SVGD": {"color": "#E69F00", "marker": "o"},
    "SVGD-AdaGrad": {"color": "#CC79A7", "marker": "s"},
    "SVGD-empirical": {"color": "#A6761D", "marker": "v"},
    "Hessian-SVGD": {"color": "#000000", "marker": "D"},
    "BaM": {"color": "#009E73", "marker": "^"},
    "BaM-init-only-SVGD": {"color": "#56B4E9", "marker": "P"},
    "ADVI": {"color": "#8C8C8C", "marker": "X"},
    "BaM-SVGD": {"color": "#0072B2", "marker": "o"},
}
REFERENCE_COLOR = "#555555"


def line_style(method: str) -> dict:
    """Keyword arguments for ``plot`` / ``errorbar`` of one method's series."""
    st = METHOD_STYLE[method]
    focal = method == FOCAL
    return {
        "color": st["color"],
        "marker": st["marker"],
        "lw": 2.0 if focal else 1.1,
        "ms": 4.5 if focal else 3.5,
        "zorder": 5 if focal else 3,
        "label": method,
    }


def panel_letters(fig, axes, letters: str = "abcdefgh") -> None:
    """Bold panel letters at the top-left corner of each panel, outside its labels.

    Call after the layout is final: each letter goes just above the top-left
    corner of the panel's bounding box (axis labels and title included).
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, letter in zip(axes, letters):
        corners = inv.transform(ax.get_tightbbox(renderer).corners())
        fig.text(
            corners[:, 0].min(),
            corners[:, 1].max() + 0.01,
            letter,
            fontsize=SIZE_LABEL + 1,
            fontweight="bold",
            ha="left",
            va="bottom",
        )


class Tee:
    """Duplicate everything printed to stdout into a log file."""

    def __init__(self, path: Path):
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, text: str) -> None:
        self._stdout.write(text)
        self._file.write(text)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def output_dir(name: str, override: str | None = None) -> Path:
    """Create and return ``results/<name>`` (or ``override``)."""
    out = Path(override) if override else REPO_ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def display_path(path: Path) -> str:
    """Path relative to the repository root when possible (keeps logs machine-independent)."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def start_log(out: Path, name: str = "log.txt") -> Tee:
    tee = Tee(out / name)
    sys.stdout = tee
    return tee


def stop_log(tee: Tee) -> None:
    sys.stdout = tee._stdout
    tee.close()


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save_json(obj, path: Path) -> None:
    """Write ``obj`` as JSON; NaN/inf become ``null``."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=2)
        f.write("\n")


def suptitle_above(
    fig, text: str, pad: float = 0.012, x: float = 0.5, ha: str = "center", **kw
) -> None:
    """Lay the figure out, then put ``text`` just above the panels and their titles.

    ``fig.suptitle`` at a fixed height leaves a gap above panels whose aspect is
    fixed (``set_aspect("equal")``); this places the title from the drawn layout.
    """
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    top = max(inv.transform(ax.get_tightbbox(renderer).corners())[:, 1].max() for ax in fig.axes)
    fig.suptitle(text, x=x, y=top + pad, va="bottom", ha=ha, fontsize=SIZE_LABEL, **kw)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Optional callable ``(fig, path)`` run after each save and before the figure is
# closed, e.g. a layout check; None in normal use.
SAVE_HOOK = None


def savefig(fig, path: Path) -> None:
    fig.savefig(path)
    if SAVE_HOOK is not None:
        SAVE_HOOK(fig, path)
    plt.close(fig)


def environment() -> dict:
    """Python, NumPy and BLAS versions and the machine, for reporting timings."""
    import platform

    import numpy as np

    blas = "unknown"
    try:
        from threadpoolctl import threadpool_info

        info = [i for i in threadpool_info() if i.get("user_api") == "blas"]
        if info:
            blas = (
                f"{info[0].get('internal_api')} {info[0].get('version')}, "
                f"{info[0].get('num_threads')} thread(s)"
            )
    except ImportError:
        pass
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "blas": blas,
    }
