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

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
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


def suptitle_above(fig, text: str, pad: float = 0.012, **kw) -> None:
    """Lay the figure out, then put ``text`` just above the panels and their titles.

    ``fig.suptitle`` at a fixed height leaves a gap above panels whose aspect is
    fixed (``set_aspect("equal")``); this places the title from the drawn layout.
    """
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    top = max(inv.transform(ax.get_tightbbox(renderer).corners())[:, 1].max() for ax in fig.axes)
    fig.suptitle(text, y=top + pad, va="bottom", **kw)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def savefig(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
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
