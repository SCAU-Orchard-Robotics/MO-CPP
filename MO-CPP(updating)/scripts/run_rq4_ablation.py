from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

from _common import PAPER_ROOT, as_bool, read_csv_rows
import mo_cpp_experiment_runner as runner


CONFIG_PATH = PAPER_ROOT / "configs" / "figure_cases.csv"
FIGURE_DIR = PAPER_ROOT / "figures" / "fig10" / "rq4_ablation"
CASE_IDS = ("A2", "A3", "A5")


def _full_mo_params() -> Dict[str, object]:
    return dict(runner.MO_MODE_PRESETS[runner.DEFAULT_MO_MODE])


def _variant_specs() -> Iterable[Tuple[str, bool, Dict[str, object]]]:
    full = _full_mo_params()
    yield (
        "PSC + fixed-map A*",
        False,
        full,
    )
    yield (
        "MO-CPP without closed-loop state synchronization",
        True,
        {**full, "ma_apply_push_updates": False, "ma_stop_after_unsynchronized_push": True},
    )
    yield (
        "MO-CPP without risk-aware push evaluation",
        True,
        {**full, "ma_beta": 0.0},
    )
    yield (
        "MO-CPP without push-pruning constraints",
        True,
        {
            **full,
            "ma_prune_reverse_push": False,
            "ma_repeat_push_penalty": 0.0,
            "ma_max_repush_on_covered": 999,
            "ma_stable_park_degree_min": 99,
        },
    )
    yield (
        "MO-CPP (full)",
        True,
        full,
    )


def _rescore_run(grid, run):
    covered_mask = runner._trajectory_coverage_mask(
        grid_shape=grid.shape,
        trajectory=run.trajectory,
        robot_length_cells=1,
        robot_width_cells=1,
    )
    run.covered_mask = covered_mask
    run.coverage = runner._coverage_ratio_with_mask(grid, covered_mask)
    if run.coverage >= (1.0 - 1e-12):
        run.status = "FOUND"

    # Keep original walls/start for visualization while displaying the final
    # movable-obstacle positions created by each ablation variant.
    vis_grid = grid.copy()
    vis_grid[vis_grid == 8] = 0
    vis_grid[run.final_grid == 8] = 8
    run.final_grid = vis_grid
    return run


def _run_variant(
    grid,
    variant: str,
    use_ma: bool,
    params: Dict[str, object],
):
    run = runner._run_cpp_with_reconnect(grid, use_ma=use_ma, mo_params=params)
    run = _rescore_run(grid, run)
    run.method = variant
    return run


def _plot_case(case_id: str, runs, figure_dir: Path, scenario_label: str = "") -> Path:
    bundle = {
        "results": [
            {
                "method": run.method,
                "status": run.status,
                "coverage": run.coverage,
                "missed_mowing": 1.0 - run.coverage,
                "steps": run.steps,
                "cost": run.cost,
                "pushes": run.pushes,
            }
            for run in runs
        ],
        "_internal": runs,
        "strip_coverage": {},
    }
    return runner._plot_three_way(
        case_id,
        bundle,
        figure_dir,
        figure_title=f"MO-CPP recovery variants - {scenario_label or case_id}",
        output_name=f"{case_id}_rq4_ablation.png",
    )


def _selected_case_ids(config_path: Path) -> tuple[tuple[str, str], ...]:
    rows = read_csv_rows(config_path)
    selected = [(row["map_id"], row["scenario_label"]) for row in rows if as_bool(row["used_in_fig10"])]
    if not selected:
        raise RuntimeError(f"No cases marked with used_in_fig10 in {config_path}")
    return tuple(selected)


def main(
    figure_dir: Path = FIGURE_DIR,
    *,
    case_ids: Sequence[str] | None = None,
    config_path: Path = CONFIG_PATH,
) -> Tuple[Path, Path, list[Path]]:
    if case_ids is None:
        case_specs = _selected_case_ids(config_path)
    else:
        case_specs = tuple((case_id, case_id) for case_id in case_ids)

    catalog = runner.get_map_catalog()
    missing = [case_id for case_id, _ in case_specs if case_id not in catalog]
    if missing:
        raise KeyError(f"Required ablation case(s) not available in runner.get_map_catalog(): {missing}")

    figure_paths = []
    for case_id, scenario_label in case_specs:
        grid = catalog[case_id]
        case_runs = []
        for variant, use_ma, params in _variant_specs():
            case_runs.append(_run_variant(grid, variant, use_ma, params))
        figure_paths.append(_plot_case(case_id, case_runs, figure_dir, scenario_label=scenario_label))

    return figure_paths


if __name__ == "__main__":
    for figure in main():
        print(f"RQ4 ablation figure written to: {figure}")
