from __future__ import annotations

from typing import List

import numpy as np

import mo_cpp_experiment_runner as runner


def count_turns(trajectory: List[List]) -> int:
    if not trajectory or len(trajectory) < 2:
        return 0

    headings: List[int] = []
    for row in trajectory:
        if len(row) > 3 and isinstance(row[3], (int, np.integer)):
            headings.append(int(row[3]))
    if len(headings) < 2:
        return 0

    turns = 0
    prev = headings[0]
    for heading in headings[1:]:
        if heading != prev:
            turns += 1
        prev = heading
    return turns


def _trajectory_coverage_counts(
    grid_shape: tuple[int, int],
    trajectory: List[List],
    robot_length_cells: int,
    robot_width_cells: int,
) -> np.ndarray:
    h, w = grid_shape
    counts = np.zeros((h, w), dtype=np.int32)
    if not trajectory:
        return counts

    offs_v = list(runner._footprint_offsets_vertical(robot_length_cells, robot_width_cells))
    offs_h = list(runner._footprint_offsets_horizontal(robot_length_cells, robot_width_cells))

    for i, row in enumerate(trajectory):
        rr = int(row[1])
        cc = int(row[2])
        offsets = offs_v if runner._step_is_vertical(trajectory, i) else offs_h
        for dr, dc in offsets:
            r2 = rr + dr
            c2 = cc + dc
            if 0 <= r2 < h and 0 <= c2 < w:
                counts[r2, c2] += 1
    return counts


def repeated_coverage_ratio(
    original_grid: np.ndarray,
    trajectory: List[List],
    robot_length_cells: int = 1,
    robot_width_cells: int = 1,
) -> float:
    targets = original_grid != 1
    total = int(targets.sum())
    if total == 0:
        return 0.0

    counts = _trajectory_coverage_counts(
        grid_shape=original_grid.shape,
        trajectory=trajectory,
        robot_length_cells=int(robot_length_cells),
        robot_width_cells=int(robot_width_cells),
    )
    repeated = int(((counts > 1) & targets).sum())
    return float(repeated) / float(total)
