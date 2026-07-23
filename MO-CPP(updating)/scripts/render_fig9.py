from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from _common import PAPER_ROOT, as_bool, read_csv_rows
import mo_cpp_experiment_runner as runner


CONFIG_PATH = PAPER_ROOT / "configs" / "figure_cases.csv"
OUT_PATH = PAPER_ROOT / "figures" / "fig9" / "fig9_representative_scenarios.png"
METHODS = ("PSC + A*", "MO-CPP")


def _setup_grid_axis(ax, grid: np.ndarray) -> None:
    h, w = grid.shape
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(-0.5, h - 0.5)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks(range(w))
    ax.set_yticks(range(h))
    ax.grid(True, linestyle="-", linewidth=0.45, color="gray", alpha=0.22)
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)


def _draw_base_grid(ax, grid: np.ndarray) -> None:
    for r, c in np.argwhere(grid == 1):
        ax.add_patch(
            patches.Rectangle(
                (c - 0.5, r - 0.5),
                1,
                1,
                linewidth=0.8,
                edgecolor="black",
                facecolor="dimgray",
                alpha=0.9,
                zorder=2,
            )
        )

    for r, c in np.argwhere(grid == 8):
        ax.add_patch(
            patches.Circle(
                (c, r),
                0.34,
                linewidth=1.0,
                edgecolor="darkblue",
                facecolor="lightskyblue",
                alpha=0.95,
                zorder=4,
            )
        )

    starts = np.argwhere(grid == 2)
    if len(starts):
        sr, sc = starts[0]
        ax.add_patch(
            patches.Circle(
                (sc, sr),
                0.36,
                linewidth=1.3,
                edgecolor="darkgreen",
                facecolor="lightgreen",
                alpha=0.95,
                zorder=5,
            )
        )
        ax.text(sc, sr, "S", ha="center", va="center", fontsize=9, fontweight="bold", color="darkgreen", zorder=6)


def _draw_scenario(ax, grid: np.ndarray, title: str) -> None:
    _setup_grid_axis(ax, grid)
    _draw_base_grid(ax, grid)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)


def _draw_result(ax, run, title: str) -> None:
    grid = run.final_grid
    _setup_grid_axis(ax, grid)

    if run.covered_mask is not None:
        overlay = np.zeros((*grid.shape, 4), dtype=float)
        overlay[run.covered_mask] = (0.17, 0.62, 0.98, 0.20)
        ax.imshow(overlay, origin="upper", interpolation="nearest", zorder=0)

    _draw_base_grid(ax, grid)

    xs = [step[2] for step in run.trajectory]
    ys = [step[1] for step in run.trajectory]
    if len(xs) >= 2:
        ax.plot(xs, ys, linewidth=1.8, color="#1f77b4", zorder=3)

    for (rs, cs), (rd, cd) in runner._extract_push_transitions(run.trajectory):
        ax.add_patch(
            patches.Circle(
                (cs, rs),
                0.18,
                linewidth=1.2,
                edgecolor="darkorange",
                facecolor="none",
                linestyle="--",
                alpha=0.95,
                zorder=6,
            )
        )
        ax.add_patch(
            patches.FancyArrowPatch(
                (cs, rs),
                (cd, rd),
                arrowstyle="->",
                mutation_scale=10,
                linewidth=1.4,
                color="darkorange",
                alpha=0.9,
                zorder=6,
            )
        )

    ax.set_title(
        f"{title}\nstatus={run.status}, cov={run.coverage:.2%}, pushes={run.pushes}",
        fontsize=9,
    )


def _method_runs(bundle) -> dict[str, object]:
    out = {}
    for result, internal in zip(bundle["results"], bundle["_internal"]):
        if result["method"] in METHODS:
            out[result["method"]] = internal
    missing = [method for method in METHODS if method not in out]
    if missing:
        raise RuntimeError(f"Missing required Fig. 9 method(s): {missing}")
    return out


def main(
    config_path: Path = CONFIG_PATH,
    out_path: Path = OUT_PATH,
) -> Path:
    selected = [row for row in read_csv_rows(config_path) if as_bool(row["used_in_fig9"])]
    if not selected:
        raise RuntimeError(f"No cases marked with used_in_fig9 in {config_path}")

    catalog = runner.get_map_catalog()
    fig, axes = plt.subplots(len(selected), 3, figsize=(14.5, 4.3 * len(selected)), constrained_layout=True)
    if len(selected) == 1:
        axes = np.asarray([axes])

    for row_idx, row in enumerate(selected):
        map_id = row["map_id"]
        scenario_label = row["scenario_label"]
        if map_id not in catalog:
            raise KeyError(f"Case `{map_id}` is not available in runner.get_map_catalog()")

        grid = catalog[map_id]
        bundle = runner.run_all_methods_for_map(map_id, grid, mo_mode=runner.DEFAULT_MO_MODE)
        runs = _method_runs(bundle)

        prefix = f"({chr(97 + row_idx)}) {scenario_label}"
        _draw_scenario(axes[row_idx, 0], grid, f"{prefix}\nScenario")
        _draw_result(axes[row_idx, 1], runs["PSC + A*"], "PSC + A*")
        _draw_result(axes[row_idx, 2], runs["MO-CPP"], "MO-CPP")

    handles = [
        patches.Patch(facecolor="dimgray", edgecolor="black", label="Static obstacle"),
        patches.Circle((0, 0), 0.2, facecolor="lightskyblue", edgecolor="darkblue", label="Movable obstacle"),
        patches.Circle((0, 0), 0.2, facecolor="lightgreen", edgecolor="darkgreen", label="Start"),
        patches.Patch(facecolor=(0.17, 0.62, 0.98, 0.20), edgecolor="none", label="Covered swath"),
        patches.FancyArrowPatch((0, 0), (1, 0), arrowstyle="->", color="darkorange", label="Push direction"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Representative synthetic blockage scenarios", fontsize=13, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=220,
        bbox_inches="tight",
        metadata={"Software": None},
    )
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    written = main()
    print(f"Fig. 9 written to: {written}")
