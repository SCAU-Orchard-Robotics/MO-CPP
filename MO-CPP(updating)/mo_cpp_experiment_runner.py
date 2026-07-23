#!/usr/bin/env python3
"""Unified MO-CPP experiment entry script.

Features:
- Interactive map selection (A-group, B-group, C-group scenarios)
- Runs the paper comparison lineup on the selected map:
  1) Zigzag Sweep Coverage
  2) Zigzag Sweep Coverage + A*
  3) BSA + A*
  4) BCD + A*
  5) STC + A*
  6) PSC + A*
  7) MO-CPP
- Saves a side-by-side visualization figure
- Prints a terminal summary table with key metrics
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
import importlib.util
import sys
from typing import Dict, List, Set, Tuple

import numpy as np

from real_map_builder import choose_start_cell


DEFAULT_MO_MODE = "push-min-first"
MO_MODE_PRESETS = {
    "coverage-first": {
        "ma_lambda": 1.0,
        "ma_beta": 2.0,
        "ma_repeat_push_penalty": 6.0,
        "ma_unanchored_push_penalty": 0.0,
        "ma_max_repush_on_covered": 4,
        "ma_push_to_uncovered_penalty": 4.0,
        "ma_stable_park_degree_min": 2,
    },
    "push-min-first": {
        "ma_lambda": 2.0,
        "ma_beta": 2.0,
        "ma_repeat_push_penalty": 6.0,
        "ma_unanchored_push_penalty": 1.2,
        "ma_max_repush_on_covered": 1,
        "ma_push_to_uncovered_penalty": 8.0,
        "ma_stable_park_degree_min": 2,
    },
}


def _load_module(module_name: str, module_path: Path):
    if not module_path.exists():
        raise FileNotFoundError(f"Cannot find planner module: {module_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create module spec for {module_name}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_coverage_planner_module():
    planner_path = Path(__file__).resolve().parent / "coverage-path-planning-main" / "CCP+MO_Astar" / "coverage_planner_ma_v3.py"
    return _load_module("coverage_planner_ma_v3", planner_path)


def _load_baseline_coverage_planner_module():
    planner_path = Path(__file__).resolve().parent / "coverage-path-planning-main" / "coverage_planner.py"
    return _load_module("coverage_planner_baseline", planner_path)


_CP_MOD = _load_coverage_planner_module()
CoveragePlanner = _CP_MOD.CoveragePlanner
HeuristicType = _CP_MOD.HeuristicType
_BASE_CP_MOD = _load_baseline_coverage_planner_module()
BaselineCoveragePlanner = _BASE_CP_MOD.CoveragePlanner
BaselineHeuristicType = _BASE_CP_MOD.HeuristicType


ASCII_LEGEND = {
    "#": 1,
    ".": 0,
    "S": 2,
    "o": 8,
    "G": 0,
}


def _ascii_to_grid(lines: List[str]) -> np.ndarray:
    width = len(lines[0])
    for row in lines:
        if len(row) != width:
            raise ValueError("Map rows must have equal length")
    grid = []
    for row in lines:
        grid_row = []
        for ch in row:
            if ch not in ASCII_LEGEND:
                raise ValueError(f"Unknown map token: {ch!r}")
            grid_row.append(ASCII_LEGEND[ch])
        grid.append(grid_row)
    return np.array(grid, dtype=int)


def _load_external_layered_catalog() -> Dict[str, np.ndarray]:
    base_dir = Path(__file__).resolve().parent / "custom_maps" / "generated_abc"
    if not base_dir.exists():
        return {}

    catalog: Dict[str, np.ndarray] = {}
    for csv_path in sorted(base_dir.glob("map_*_combined.csv")):
        stem = csv_path.stem
        prefix = "map_"
        suffix = "_combined"
        if not stem.startswith(prefix) or not stem.endswith(suffix):
            continue

        label = stem[len(prefix):-len(suffix)]
        if not label:
            continue

        grid = np.genfromtxt(csv_path, delimiter=",", dtype=int)
        if grid.ndim == 1:
            grid = grid.reshape(1, -1)
        catalog[label] = np.asarray(grid, dtype=int)

    return catalog


def get_map_catalog() -> Dict[str, np.ndarray]:
    maps_ascii = {
        "A1": [
            "#################",
            "#.......#.......#",
            "#.......#.......#",
            "#.......#.......#",
            "#.......#.......#",
            "#.......o.......#",
            "#.......#.......#",
            "#.......#.......#",
            "#.S.....#.......#",
            "#.......#.......#",
            "#################",
        ],
        "A2": [
            "###############",
            "###############",
            "###############",
            "######.########",
            "#S....o.......#",
            "#......######G#",
            "###############",
            "###############",
            "###############",
        ],
        "A3": [
            "###################",
            "#S....#.....#.....#",
            "#.....#.....#.....#",
            "#.....#.....#.....#",
            "#.....#.....oo....#",
            "#.....#.....#.....#",
            "#.....#######.....#",
            "#.................#",
            "###################",
        ],
        "A4": [
            "#################",
            "#...............#",
            "#..........o....#",
            "#...............#",
            "#.o.............#",
            "#.......o.......#",
            "#...............#",
            "#...............#",
            "#.S.....#.......#",
            "#.......#.......#",
            "#################",
        ],
        "A5": [
            "..##.........",
            ".........###o",
            ".........#...",
            ".........#...",
            ".....#...#...",
            ".........#...",
            ".........###o",
            ".............",
            ".............",
            "S............",
        ],
        "A6": [
            "###############",
            "###############",
            "###############",
            "######.########",
            "#.....o.......#",
            "#S.....######G#",
            "###############",
            "###############",
            "###############",
        ],
        "B1": [
            "#########################",
            "#S....#....#....#.......#",
            "#.....#....o....#.......#",
            "#.....#.........#.......#",
            "#.....#####.#####.......#",
            "#.......................#",
            "#.....#####.#####.......#",
            "#.....#.........#.......#",
            "#.....#....o....#.......#",
            "#.....#.........#.......#",
            "#.....#####.#####.......#",
            "#.......................#",
            "#.....#....o....#.......#",
            "#.....#.........#.......#",
            "#########################",
        ],
        "B2": [
            "#########################",
            "#S......................#",
            "#.#######.#####.#######.#",
            "#.....o...#...#...o.....#",
            "#.#######.#.#.#.#######.#",
            "#.........#.#.#.........#",
            "#####.#####.#.#####.#####",
            "#.....#.....#.....#.....#",
            "#.###.#.#########.#.###.#",
            "#...#.#....o......#.#...#",
            "#...#.#.#########.#.#...#",
            "#.......................#",
            "#########################",
        ],
        "B3": [
            "#########################",
            "#S......#...............#",
            "###.###.#.#############.#",
            "#...#...#.......o.......#",
            "#.###.###########.#####.#",
            "#.....#.........#.....#.#",
            "#.#####.#######.#.###.#.#",
            "#.....#...o...#.#...#...#",
            "#####.#######.#.###.###.#",
            "#.............#.....o...#",
            "#########################",
        ],
        "B4": [
            "#########################",
            "#S......................#",
            "#........o..............#",
            "#.......................#",
            "#....######.....######..#",
            "#....#....#.....#....#..#",
            "#.o..#....#..o..#....#..#",
            "#....#....#.....#....#..#",
            "#....######.....######..#",
            "#.......................#",
            "#..............o........#",
            "#.......................#",
            "#########################",
        ],
        "C1": [
            "#########################",
            "#S....o....#....o.......#",
            "#.........##............#",
            "#..######.....######....#",
            "#..#....#.....#....#....#",
            "#..#....#..o..#....#....#",
            "#..######.....######....#",
            "#.......................#",
            "#....o.............o....#",
            "#.......................#",
            "#########################",
        ],
        "C2": [
            "#########################",
            "#S....#.............#...#",
            "#.....#..#########..#...#",
            "#..o..#..#.......#..#...#",
            "#.....#..#..o....#..#...#",
            "#.....#..#.......#..#...#",
            "#.....#..#########..#...#",
            "#.......................#",
            "#...#...............#...#",
            "#...#....o......o...#...#",
            "#...#################...#",
            "#.......................#",
            "#########################",
        ],
        "C3": [
            "#########################",
            "#S......................#",
            "#..o....#####....o......#",
            "#.......#...#...........#",
            "#.......#...#.....#####.#",
            "#...o...#...#.....#.....#",
            "#.......#####.....#..o..#",
            "#.................#.....#",
            "#.#####...........#####.#",
            "#.....#....o............#",
            "#.....#################.#",
            "#.......................#",
            "#########################",
        ],
    }

    catalog = {k: _ascii_to_grid(v) for k, v in maps_ascii.items()}
    catalog.update(_load_external_layered_catalog())
    return catalog


@dataclass
class RunResult:
    method: str
    status: str
    coverage: float
    steps: int
    cost: float
    pushes: int
    trajectory: List[List]
    final_grid: np.ndarray
    covered_mask: np.ndarray | None = None


def _baseline_grid_with_movable_as_static(grid: np.ndarray) -> np.ndarray:
    baseline = np.array(grid, copy=True)
    baseline[baseline == 8] = 1
    return baseline


def _coverage_ratio(original_grid: np.ndarray, trajectory: List[List]) -> float:
    # Treat all non-wall cells (including movable-obstacle cells) as coverage targets.
    # This includes free cells, start cell, and cells currently occupied by movable obstacles.
    targets = set(map(tuple, np.argwhere((original_grid != 1))))
    if not targets:
        return 1.0

    visited = {(row[1], row[2]) for row in trajectory}
    return len(targets & visited) / len(targets)


def _coverage_ratio_with_mask(original_grid: np.ndarray, covered_mask: np.ndarray) -> float:
    # Coverage scoring on swept area: any non-static-obstacle cell can be a valid target.
    targets = (original_grid != 1)
    total = int(targets.sum())
    if total == 0:
        return 1.0

    covered = np.asarray(covered_mask, dtype=bool)
    return float((targets & covered).sum()) / float(total)


def _axis_extents(cells: int) -> Tuple[int, int]:
    if cells < 1:
        raise ValueError("footprint cells must be >= 1")
    neg = (int(cells) - 1) // 2
    pos = int(cells) // 2
    return neg, pos


def _footprint_offsets_vertical(length_cells: int, width_cells: int) -> Set[Tuple[int, int]]:
    ln, lp = _axis_extents(length_cells)
    wn, wp = _axis_extents(width_cells)
    return {(dr, dc) for dr in range(-ln, lp + 1) for dc in range(-wn, wp + 1)}


def _footprint_offsets_horizontal(length_cells: int, width_cells: int) -> Set[Tuple[int, int]]:
    # Horizontal heading swaps length/width axes.
    wn, wp = _axis_extents(width_cells)
    ln, lp = _axis_extents(length_cells)
    return {(dr, dc) for dr in range(-wn, wp + 1) for dc in range(-ln, lp + 1)}


def _dilate_mask_with_offsets(mask: np.ndarray, offsets: Set[Tuple[int, int]]) -> np.ndarray:
    src = np.asarray(mask, dtype=bool)
    h, w = src.shape
    out = np.zeros_like(src)

    for dr, dc in offsets:
        rs0 = max(0, -dr)
        rs1 = min(h, h - dr)
        rd0 = max(0, dr)
        rd1 = min(h, h + dr)

        cs0 = max(0, -dc)
        cs1 = min(w, w - dc)
        cd0 = max(0, dc)
        cd1 = min(w, w + dc)

        out[rd0:rd1, cd0:cd1] |= src[rs0:rs1, cs0:cs1]

    return out


def _build_planning_grid_for_footprint(grid: np.ndarray, robot_length_cells: int, robot_width_cells: int) -> np.ndarray:
    if robot_length_cells <= 1 and robot_width_cells <= 1:
        return grid.copy()

    # Use a conservative union of vertical/horizontal body poses to keep turning feasible.
    offsets_v = _footprint_offsets_vertical(robot_length_cells, robot_width_cells)
    offsets_h = _footprint_offsets_horizontal(robot_length_cells, robot_width_cells)
    offsets = offsets_v | offsets_h

    start_r, start_c = tuple(np.argwhere(grid == 2)[0])
    static_mask = grid == 1
    static_mask[0, :] = True
    static_mask[-1, :] = True
    static_mask[:, 0] = True
    static_mask[:, -1] = True

    inflated_static = _dilate_mask_with_offsets(static_mask, offsets)
    planning = np.zeros_like(grid, dtype=np.int32)
    planning[inflated_static] = 1

    # Keep movable cells where possible (if present in custom real maps).
    movable = (grid == 8) & (~inflated_static)
    planning[movable] = 8

    if 0 <= start_r < planning.shape[0] and 0 <= start_c < planning.shape[1] and planning[start_r, start_c] == 0:
        sr, sc = start_r, start_c
    else:
        sr, sc = choose_start_cell(planning)
    planning[sr, sc] = 2
    return planning


def _step_is_vertical(trajectory: List[List], idx: int) -> bool:
    n = len(trajectory)
    if n <= 1:
        return True

    r = int(trajectory[idx][1])
    c = int(trajectory[idx][2])

    # Prefer geometric direction from adjacent points.
    if idx + 1 < n:
        rn = int(trajectory[idx + 1][1])
        cn = int(trajectory[idx + 1][2])
        dr = rn - r
        dc = cn - c
        if dr != 0 or dc != 0:
            return abs(dr) >= abs(dc)
    if idx - 1 >= 0:
        rp = int(trajectory[idx - 1][1])
        cp = int(trajectory[idx - 1][2])
        dr = r - rp
        dc = c - cp
        if dr != 0 or dc != 0:
            return abs(dr) >= abs(dc)

    # Fallback to planner heading if available: 0/2 vertical, 1/3 horizontal.
    heading = trajectory[idx][3] if len(trajectory[idx]) > 3 else None
    if isinstance(heading, (int, np.integer)):
        return int(heading) % 2 == 0
    return True


def _trajectory_coverage_mask(grid_shape: Tuple[int, int], trajectory: List[List], robot_length_cells: int, robot_width_cells: int) -> np.ndarray:
    h, w = grid_shape
    covered = np.zeros((h, w), dtype=bool)
    if not trajectory:
        return covered

    offs_v = list(_footprint_offsets_vertical(robot_length_cells, robot_width_cells))
    offs_h = list(_footprint_offsets_horizontal(robot_length_cells, robot_width_cells))

    for i, row in enumerate(trajectory):
        rr = int(row[1])
        cc = int(row[2])
        offsets = offs_v if _step_is_vertical(trajectory, i) else offs_h
        for dr, dc in offsets:
            r2 = rr + dr
            c2 = cc + dc
            if 0 <= r2 < h and 0 <= c2 < w:
                covered[r2, c2] = True
    return covered


def _trajectory_line_mask(
    grid_shape: Tuple[int, int],
    trajectory: List[List],
    line_width_cells: int,
) -> np.ndarray:
    h, w = grid_shape
    mask = np.zeros((h, w), dtype=bool)
    if not trajectory:
        return mask

    lw = max(1, int(line_width_cells))
    n, p = _axis_extents(lw)

    for i, row in enumerate(trajectory):
        rr = int(row[1])
        cc = int(row[2])
        vertical = _step_is_vertical(trajectory, i)

        if vertical:
            for dc in range(-n, p + 1):
                c2 = cc + dc
                if 0 <= rr < h and 0 <= c2 < w:
                    mask[rr, c2] = True
        else:
            for dr in range(-n, p + 1):
                r2 = rr + dr
                if 0 <= r2 < h and 0 <= cc < w:
                    mask[r2, cc] = True

    return mask


def _count_pushes(trajectory: List[List]) -> int:
    return sum(1 for row in trajectory if isinstance(row[4], str) and row[4] == "PUSH")


def _extract_push_transitions(trajectory: List[List]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Return obstacle source/destination pairs implied by PUSH actions."""
    pushes: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    if not trajectory or len(trajectory) < 2:
        return pushes

    for i in range(1, len(trajectory)):
        kind = trajectory[i][4]
        if kind != "PUSH":
            continue

        x0, y0 = int(trajectory[i - 1][1]), int(trajectory[i - 1][2])
        x1, y1 = int(trajectory[i][1]), int(trajectory[i][2])
        dx, dy = x1 - x0, y1 - y0

        src = (x1, y1)
        dst = (x1 + dx, y1 + dy)
        pushes.append((src, dst))

    return pushes


def _resolve_mo_params(mo_mode: str, ma_lambda: float | None) -> Dict[str, float]:
    if mo_mode not in MO_MODE_PRESETS:
        valid = ", ".join(sorted(MO_MODE_PRESETS.keys()))
        raise ValueError(f"Unknown mo_mode: {mo_mode}. Valid modes: {valid}")

    params = dict(MO_MODE_PRESETS[mo_mode])
    if ma_lambda is not None:
        params["ma_lambda"] = float(ma_lambda)
    return params


GRID_MOVES: List[Tuple[int, int]] = [(-1, 0), (0, -1), (1, 0), (0, 1)]
ACTION_COSTS: List[float] = [0.2, 0.1, 0.2, 0.4]


def _grid_start_cell(grid: np.ndarray) -> Tuple[int, int]:
    starts = np.argwhere(grid == 2)
    if len(starts) != 1:
        raise ValueError("grid must contain exactly one start cell")
    r, c = starts[0]
    return int(r), int(c)


def _grid_free_cells(grid: np.ndarray) -> Set[Tuple[int, int]]:
    return {tuple(map(int, rc)) for rc in np.argwhere(grid != 1)}


def _free_neighbors(
    grid: np.ndarray,
    cell: Tuple[int, int],
    allowed: Set[Tuple[int, int]] | None = None,
) -> List[Tuple[int, int]]:
    h, w = grid.shape
    out: List[Tuple[int, int]] = []
    r, c = cell
    for dr, dc in GRID_MOVES:
        rr = r + dr
        cc = c + dc
        nxt = (rr, cc)
        if 0 <= rr < h and 0 <= cc < w and grid[rr, cc] != 1:
            if allowed is None or nxt in allowed:
                out.append(nxt)
    return out


def _bfs_path(
    grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    allowed: Set[Tuple[int, int]] | None = None,
) -> List[Tuple[int, int]] | None:
    if start == goal:
        return [start]

    from collections import deque

    q = deque([start])
    parents: Dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}

    while q:
        cur = q.popleft()
        for nxt in _free_neighbors(grid, cur, allowed=allowed):
            if nxt in parents:
                continue
            parents[nxt] = cur
            if nxt == goal:
                path = [goal]
                while path[-1] is not None:
                    prev = parents[path[-1]]
                    if prev is None:
                        break
                    path.append(prev)
                path.reverse()
                return path
            q.append(nxt)
    return None


def _bfs_path_to_any(
    grid: np.ndarray,
    start: Tuple[int, int],
    goals: Set[Tuple[int, int]],
    allowed: Set[Tuple[int, int]] | None = None,
) -> List[Tuple[int, int]] | None:
    if start in goals:
        return [start]

    from collections import deque

    q = deque([start])
    parents: Dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}

    while q:
        cur = q.popleft()
        for nxt in _free_neighbors(grid, cur, allowed=allowed):
            if nxt in parents:
                continue
            parents[nxt] = cur
            if nxt in goals:
                path = [nxt]
                while path[-1] is not None:
                    prev = parents[path[-1]]
                    if prev is None:
                        break
                    path.append(prev)
                path.reverse()
                return path
            q.append(nxt)
    return None


def _append_segment(path: List[Tuple[int, int]], segment: List[Tuple[int, int]] | None) -> None:
    if not segment:
        return
    if not path:
        path.extend(segment)
    else:
        path.extend(segment[1:])


def _heading_from_step(prev: Tuple[int, int], cur: Tuple[int, int]) -> int:
    dr = cur[0] - prev[0]
    dc = cur[1] - prev[1]
    mapping = {(-1, 0): 0, (0, -1): 1, (1, 0): 2, (0, 1): 3}
    try:
        return mapping[(dr, dc)]
    except KeyError as exc:
        raise ValueError(f"non-adjacent step from {prev} to {cur}") from exc


def _action_cost_from_headings(prev_heading: int, next_heading: int) -> Tuple[int, float]:
    action_idx = (next_heading - prev_heading + 1) % 4
    return action_idx, ACTION_COSTS[action_idx]


def _positions_to_trajectory(
    positions: List[Tuple[int, int]],
    final_state: str,
) -> Tuple[List[List], float, int]:
    if not positions:
        return [], 0.0, 0

    heading = 0
    total_cost = 0.0
    r0, c0 = positions[0]
    trajectory: List[List] = [[0.0, r0, c0, heading, None, None, final_state]]

    for prev, cur in zip(positions, positions[1:]):
        next_heading = _heading_from_step(prev, cur)
        action_idx, step_cost = _action_cost_from_headings(heading, next_heading)
        trajectory[-1][5] = action_idx
        total_cost += step_cost
        rr, cc = cur
        trajectory.append([total_cost, rr, cc, next_heading, "MOVE", None, final_state])
        heading = next_heading

    return trajectory, total_cost, len(trajectory) - 1


def _column_intervals(grid: np.ndarray) -> Dict[int, List[Tuple[int, int]]]:
    h, w = grid.shape
    free = grid != 1
    out: Dict[int, List[Tuple[int, int]]] = {}
    for c in range(w):
        intervals: List[Tuple[int, int]] = []
        r = 0
        while r < h:
            while r < h and not free[r, c]:
                r += 1
            start = r
            while r < h and free[r, c]:
                r += 1
            if start < r:
                intervals.append((start, r - 1))
        out[c] = intervals
    return out


def _build_bcd_cells(grid: np.ndarray) -> List[Set[Tuple[int, int]]]:
    intervals_by_col = _column_intervals(grid)
    node_meta: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    adjacency: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}

    for c, intervals in intervals_by_col.items():
        for idx, (r0, r1) in enumerate(intervals):
            node = (c, idx)
            node_meta[node] = (c, r0, r1)
            adjacency[node] = set()

    cols = sorted(intervals_by_col.keys())
    for c0, c1 in zip(cols, cols[1:]):
        for i0, (a0, b0) in enumerate(intervals_by_col[c0]):
            for i1, (a1, b1) in enumerate(intervals_by_col[c1]):
                if not (b0 < a1 or b1 < a0):
                    n0 = (c0, i0)
                    n1 = (c1, i1)
                    adjacency[n0].add(n1)
                    adjacency[n1].add(n0)

    seen: Set[Tuple[int, int]] = set()
    cells: List[Set[Tuple[int, int]]] = []

    for node in adjacency:
        if node in seen:
            continue
        stack = [node]
        comp_nodes: Set[Tuple[int, int]] = set()
        seen.add(node)
        while stack:
            cur = stack.pop()
            comp_nodes.add(cur)
            for nxt in adjacency[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)

        comp_cells: Set[Tuple[int, int]] = set()
        for comp_node in comp_nodes:
            c, r0, r1 = node_meta[comp_node]
            for rr in range(r0, r1 + 1):
                comp_cells.add((rr, c))
        if comp_cells:
            cells.append(comp_cells)

    return cells


def _bcd_cell_order(cell: Set[Tuple[int, int]]) -> List[Tuple[int, int]]:
    by_col: Dict[int, List[int]] = {}
    for r, c in cell:
        by_col.setdefault(c, []).append(r)

    ordered: List[Tuple[int, int]] = []
    for offset, c in enumerate(sorted(by_col.keys())):
        rows = sorted(by_col[c], reverse=bool(offset % 2))
        for r in rows:
            ordered.append((r, c))
    return ordered


def _nearest_cell_index(
    grid: np.ndarray,
    current: Tuple[int, int],
    cells: List[Set[Tuple[int, int]]],
    remaining: Set[int],
) -> Tuple[int | None, List[Tuple[int, int]] | None]:
    best_idx = None
    best_path = None
    for idx in sorted(remaining):
        path = _bfs_path_to_any(grid, current, cells[idx])
        if path is None:
            continue
        if best_path is None or len(path) < len(best_path):
            best_idx = idx
            best_path = path
    return best_idx, best_path


def _run_bcd_with_astar(
    planning_grid: np.ndarray,
    original_grid: np.ndarray,
) -> RunResult:
    start = _grid_start_cell(planning_grid)
    free_cells = _grid_free_cells(planning_grid)
    cells = [cell for cell in _build_bcd_cells(planning_grid) if cell]
    if not cells:
        trajectory, cost, steps = _positions_to_trajectory([start], "NOT_FOUND")
        return RunResult("BCD + A*", "NOT_FOUND", _coverage_ratio(original_grid, trajectory), steps, cost, 0, trajectory, np.array(original_grid, copy=True))

    ordered_indices = list(range(len(cells)))
    current = start
    path_positions: List[Tuple[int, int]] = [start]
    remaining = set(ordered_indices)
    covered_free: Set[Tuple[int, int]] = {start}

    while remaining:
        next_idx, entry_path = _nearest_cell_index(planning_grid, current, cells, remaining)
        if next_idx is None:
            break
        _append_segment(path_positions, entry_path)
        current = path_positions[-1]
        covered_free.update(entry_path or [])

        cell = cells[next_idx]
        order = _bcd_cell_order(cell)
        rank = {pos: idx for idx, pos in enumerate(order)}
        allowed = set(cell)
        allowed.add(current)
        unvisited = {pos for pos in cell if pos not in covered_free}

        while unvisited:
            prev_dir = None
            if len(path_positions) >= 2:
                prev = path_positions[-2]
                prev_dir = (current[0] - prev[0], current[1] - prev[1])

            local_unvisited = [nxt for nxt in _free_neighbors(planning_grid, current, allowed=allowed) if nxt in unvisited]
            if local_unvisited:
                def local_key(nxt: Tuple[int, int]) -> Tuple[int, int, int]:
                    direction = (nxt[0] - current[0], nxt[1] - current[1])
                    vertical_penalty = 0 if direction[1] == 0 else 1
                    turn_penalty = 0 if prev_dir is not None and direction == prev_dir else 1
                    return (vertical_penalty, turn_penalty, rank.get(nxt, 10**9))

                nxt = min(local_unvisited, key=local_key)
                path_positions.append(nxt)
                current = nxt
                covered_free.add(nxt)
                unvisited.discard(nxt)
                continue

            segment = _bfs_path_to_any(planning_grid, current, unvisited, allowed=allowed)
            if segment is None:
                break
            _append_segment(path_positions, segment)
            current = path_positions[-1]
            covered_free.update(segment)
            unvisited -= set(segment)

        remaining.remove(next_idx)

    status = "FOUND" if covered_free >= free_cells else "NOT_FOUND"
    trajectory, cost, steps = _positions_to_trajectory(path_positions, status)
    return RunResult(
        method="BCD + A*",
        status=status,
        coverage=_coverage_ratio(original_grid, trajectory),
        steps=steps,
        cost=cost,
        pushes=0,
        trajectory=trajectory,
        final_grid=np.array(original_grid, copy=True),
    )


def _build_spanning_tree(grid: np.ndarray, start: Tuple[int, int]) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    children: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    visited = {start}

    def run_length(cell: Tuple[int, int], direction: Tuple[int, int]) -> int:
        dr, dc = direction
        r, c = cell
        length = 0
        while True:
            r += dr
            c += dc
            if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]) or grid[r, c] == 1:
                break
            length += 1
        return length

    def ordered_neighbors(node: Tuple[int, int], prev_dir: Tuple[int, int] | None) -> List[Tuple[int, int]]:
        nbrs = _free_neighbors(grid, node)

        def key(nxt: Tuple[int, int]) -> Tuple[int, int, int, int]:
            direction = (nxt[0] - node[0], nxt[1] - node[1])
            same_dir = 0 if prev_dir is not None and direction == prev_dir else 1
            straight_bonus = -run_length(node, direction)
            # Prefer smaller columns first, then smaller rows, to keep a stable order.
            return (same_dir, straight_bonus, nxt[1], nxt[0])

        return sorted(nbrs, key=key)

    children.setdefault(start, [])
    stack: List[Tuple[Tuple[int, int], Tuple[int, int] | None, object]] = [
        (start, None, iter(ordered_neighbors(start, None)))
    ]

    while stack:
        node, prev_dir, nbr_iter = stack[-1]
        try:
            nxt = next(nbr_iter)
        except StopIteration:
            stack.pop()
            continue

        if nxt in visited:
            continue

        visited.add(nxt)
        children[node].append(nxt)
        children.setdefault(nxt, [])
        next_dir = (nxt[0] - node[0], nxt[1] - node[1])
        stack.append((nxt, next_dir, iter(ordered_neighbors(nxt, next_dir))))

    return children


def _tree_visit_order(children: Dict[Tuple[int, int], List[Tuple[int, int]]], root: Tuple[int, int]) -> List[Tuple[int, int]]:
    order: List[Tuple[int, int]] = [root]
    stack: List[Tuple[Tuple[int, int], object]] = [(root, iter(children.get(root, [])))]

    while stack:
        node, child_iter = stack[-1]
        try:
            child = next(child_iter)
        except StopIteration:
            stack.pop()
            continue

        order.append(child)
        stack.append((child, iter(children.get(child, []))))

    return order


def _run_stc_with_astar(
    planning_grid: np.ndarray,
    original_grid: np.ndarray,
) -> RunResult:
    free_cells = _grid_free_cells(planning_grid)
    if not free_cells:
        trajectory, cost, steps = _positions_to_trajectory([], "NOT_FOUND")
        return RunResult("STC + A*", "NOT_FOUND", 0.0, steps, cost, 0, trajectory, np.array(original_grid, copy=True))

    current = _grid_start_cell(planning_grid)
    remaining = set(free_cells)
    path_positions: List[Tuple[int, int]] = [current]
    covered_free: Set[Tuple[int, int]] = {current}

    while remaining:
        if current in remaining:
            remaining.remove(current)

        tree = _build_spanning_tree(planning_grid, current)
        order = _tree_visit_order(tree, current)
        for target in order[1:]:
            if target in covered_free:
                continue
            segment = _bfs_path(planning_grid, current, target)
            if segment is None:
                continue
            _append_segment(path_positions, segment)
            covered_free.update(segment)
            remaining -= set(segment)
            current = path_positions[-1]

        if not remaining:
            break

        reconnect = _bfs_path_to_any(planning_grid, current, remaining)
        if reconnect is None:
            break
        _append_segment(path_positions, reconnect)
        covered_free.update(reconnect)
        current = path_positions[-1]

    status = "FOUND" if covered_free >= free_cells else "NOT_FOUND"
    trajectory, cost, steps = _positions_to_trajectory(path_positions, status)
    return RunResult(
        method="STC + A*",
        status=status,
        coverage=_coverage_ratio(original_grid, trajectory),
        steps=steps,
        cost=cost,
        pushes=0,
        trajectory=trajectory,
        final_grid=np.array(original_grid, copy=True),
    )


def _spiral_priority(prev_dir: Tuple[int, int] | None) -> List[Tuple[int, int]]:
    # Prefer a boundary-following clockwise spiral tendency:
    # right turn -> straight -> left turn -> reverse.
    if prev_dir is None:
        return [(0, 1), (1, 0), (0, -1), (-1, 0)]

    dirs = [( -1, 0), (0, 1), (1, 0), (0, -1)]
    idx = dirs.index(prev_dir)
    right = dirs[(idx + 1) % 4]
    straight = dirs[idx]
    left = dirs[(idx - 1) % 4]
    back = dirs[(idx + 2) % 4]
    return [right, straight, left, back]


def _run_bsa_with_astar(
    planning_grid: np.ndarray,
    original_grid: np.ndarray,
) -> RunResult:
    free_cells = _grid_free_cells(planning_grid)
    if not free_cells:
        trajectory, cost, steps = _positions_to_trajectory([], "NOT_FOUND")
        return RunResult("BSA + A*", "NOT_FOUND", 0.0, steps, cost, 0, trajectory, np.array(original_grid, copy=True))

    current = _grid_start_cell(planning_grid)
    remaining = set(free_cells)
    path_positions: List[Tuple[int, int]] = [current]
    covered_free: Set[Tuple[int, int]] = {current}
    prev_dir: Tuple[int, int] | None = (0, 1)

    while remaining:
        if current in remaining:
            remaining.remove(current)

        local_unvisited = [nxt for nxt in _free_neighbors(planning_grid, current) if nxt in remaining]
        if local_unvisited:
            pref = _spiral_priority(prev_dir)
            rank = {direction: idx for idx, direction in enumerate(pref)}

            def local_key(nxt: Tuple[int, int]) -> Tuple[int, int, int, int]:
                direction = (nxt[0] - current[0], nxt[1] - current[1])
                degree = len(_free_neighbors(planning_grid, nxt))
                return (rank.get(direction, 10**6), degree, nxt[1], nxt[0])

            nxt = min(local_unvisited, key=local_key)
            path_positions.append(nxt)
            covered_free.add(nxt)
            prev_dir = (nxt[0] - current[0], nxt[1] - current[1])
            current = nxt
            continue

        reconnect = _bfs_path_to_any(planning_grid, current, remaining)
        if reconnect is None:
            break
        if len(reconnect) >= 2:
            prev_dir = (reconnect[1][0] - reconnect[0][0], reconnect[1][1] - reconnect[0][1])
        _append_segment(path_positions, reconnect)
        covered_free.update(reconnect)
        current = path_positions[-1]

    status = "FOUND" if covered_free >= free_cells else "NOT_FOUND"
    trajectory, cost, steps = _positions_to_trajectory(path_positions, status)
    return RunResult(
        method="BSA + A*",
        status=status,
        coverage=_coverage_ratio(original_grid, trajectory),
        steps=steps,
        cost=cost,
        pushes=0,
        trajectory=trajectory,
        final_grid=np.array(original_grid, copy=True),
    )


def _run_zigzag_sweep_cpp(
    planning_grid: np.ndarray,
    original_grid: np.ndarray,
) -> RunResult:
    cp = BaselineCoveragePlanner(planning_grid.copy())
    cp.set_debug_level(-1)
    cp.start(
        initial_orientation=0,
        a_star_heuristic=BaselineHeuristicType.MANHATTAN,
        cp_heuristic=BaselineHeuristicType.VERTICAL,
    )

    heuristic = cp.create_heuristic(cp.current_pos, cp.cp_heuristic)
    found, trajectory, _, cost, steps = cp.coverage_search(cp.current_pos, heuristic)

    return RunResult(
        method="Zigzag Sweep Coverage",
        status="FOUND" if found else "BLOCKED",
        coverage=_coverage_ratio(original_grid, trajectory),
        steps=int(steps),
        cost=float(cost),
        pushes=_count_pushes(trajectory),
        trajectory=trajectory,
        final_grid=np.array(original_grid, copy=True),
    )


def _run_zigzag_sweep_cpp_with_astar(
    planning_grid: np.ndarray,
    original_grid: np.ndarray,
) -> RunResult:
    cp = BaselineCoveragePlanner(planning_grid.copy())
    cp.set_debug_level(-1)
    cp.start(
        initial_orientation=0,
        a_star_heuristic=BaselineHeuristicType.MANHATTAN,
        cp_heuristic=BaselineHeuristicType.VERTICAL,
    )

    status = cp.compute()
    _, steps, cost, trajectory, _ = cp.result()

    return RunResult(
        method="Zigzag Sweep Coverage + A*",
        status=status.name,
        coverage=_coverage_ratio(original_grid, trajectory),
        steps=int(steps),
        cost=float(cost),
        pushes=_count_pushes(trajectory),
        trajectory=trajectory,
        final_grid=np.array(original_grid, copy=True),
    )


def _run_cpp_with_reconnect(
    grid: np.ndarray,
    use_ma: bool,
    mo_params: Dict[str, object],
    robot_length_cells: int = 1,
    robot_width_cells: int = 1,
    strip_width_cells: int | None = None,
    strip_axis: str = "col",
) -> RunResult:
    psc_settings = _resolve_psc_quality_settings(
        grid=grid,
        robot_width_cells=int(robot_width_cells),
        strip_width_cells=strip_width_cells,
        strip_axis=strip_axis,
    )
    cp = CoveragePlanner(grid.copy())
    cp.set_robot_footprint(length_cells=int(robot_length_cells), width_cells=int(robot_width_cells))
    cp.set_strip_coverage(
        width_cells=int(psc_settings["strip_width_cells"]),
        axis=str(psc_settings["strip_axis"]),
    )
    cp.coverage_target_mask = (grid != 1)
    cp.coverage_revisit_penalty = float(psc_settings["coverage_revisit_penalty"])
    cp.strip_lateral_move_penalty = float(psc_settings["strip_lateral_move_penalty"])
    cp.set_debug_level(-1)
    cp.start(
        initial_orientation=0,
        a_star_heuristic=HeuristicType.MANHATTAN,
        cp_heuristic=psc_settings["cp_heuristic"],
    )
    cp.use_ma_astar = use_ma
    if use_ma:
        cp.ma_lambda = float(mo_params.get("ma_lambda", cp.ma_lambda))
        cp.ma_beta = float(mo_params.get("ma_beta", cp.ma_beta))
        cp.ma_repeat_push_penalty = float(mo_params.get("ma_repeat_push_penalty", cp.ma_repeat_push_penalty))
        cp.ma_unanchored_push_penalty = float(mo_params.get("ma_unanchored_push_penalty", cp.ma_unanchored_push_penalty))
        cp.ma_max_repush_on_covered = int(mo_params.get("ma_max_repush_on_covered", cp.ma_max_repush_on_covered))
        cp.ma_push_to_uncovered_penalty = float(mo_params.get("ma_push_to_uncovered_penalty", cp.ma_push_to_uncovered_penalty))
        cp.ma_stable_park_degree_min = int(mo_params.get("ma_stable_park_degree_min", cp.ma_stable_park_degree_min))
        cp.ma_prune_reverse_push = bool(mo_params.get("ma_prune_reverse_push", cp.ma_prune_reverse_push))
        cp.ma_apply_push_updates = bool(mo_params.get("ma_apply_push_updates", cp.ma_apply_push_updates))
        cp.ma_stop_after_unsynchronized_push = bool(
            mo_params.get("ma_stop_after_unsynchronized_push", cp.ma_stop_after_unsynchronized_push)
        )

    status = cp.compute()
    _, steps, cost, trajectory, _ = cp.result()

    return RunResult(
        method="MO-CPP" if use_ma else "PSC + A*",
        status=status.name,
        coverage=_coverage_ratio(grid, trajectory),
        steps=int(steps),
        cost=float(cost),
        pushes=_count_pushes(trajectory),
        trajectory=trajectory,
        final_grid=cp.map_grid.copy(),
    )


def _resolve_psc_quality_settings(
    grid: np.ndarray,
    robot_width_cells: int,
    strip_width_cells: int | None,
    strip_axis: str,
) -> Dict[str, object]:
    sw = int(robot_width_cells) if strip_width_cells is None else int(strip_width_cells)
    axis = str(strip_axis)
    heuristic = HeuristicType.VERTICAL
    revisit_penalty = 0.35
    lateral_penalty = 0.8

    # Wide maps benefit from a horizontal sweep preference while keeping the
    # original column-strip transition control. Explicit caller settings still
    # win.
    h, w = np.asarray(grid).shape
    if strip_width_cells is None and int(robot_width_cells) <= 1 and h >= 30 and w >= 60 and w >= 1.2 * h:
        sw = 4
        axis = "col"
        heuristic = HeuristicType.HORIZONTAL
        revisit_penalty = 6.0

    return {
        "strip_width_cells": sw,
        "strip_axis": axis,
        "cp_heuristic": heuristic,
        "coverage_revisit_penalty": revisit_penalty,
        "strip_lateral_move_penalty": lateral_penalty,
    }


def run_all_methods_for_map(
    map_id: str,
    grid: np.ndarray,
    mo_mode: str = DEFAULT_MO_MODE,
    ma_lambda: float | None = None,
    robot_length_cells: int = 1,
    robot_width_cells: int = 1,
    strip_width_cells: int | None = None,
    strip_axis: str = "col",
):
    if robot_length_cells < 1 or robot_width_cells < 1:
        raise ValueError("robot_length_cells and robot_width_cells must be >= 1")

    planning_grid = _build_planning_grid_for_footprint(
        grid,
        robot_length_cells=int(robot_length_cells),
        robot_width_cells=int(robot_width_cells),
    )
    baseline_grid = _baseline_grid_with_movable_as_static(planning_grid)
    psc_settings = _resolve_psc_quality_settings(
        grid=planning_grid,
        robot_width_cells=int(robot_width_cells),
        strip_width_cells=strip_width_cells,
        strip_axis=strip_axis,
    )

    mo_params = _resolve_mo_params(mo_mode, ma_lambda)
    rows = [
        _run_zigzag_sweep_cpp(baseline_grid, grid),
        _run_zigzag_sweep_cpp_with_astar(baseline_grid, grid),
        _run_bsa_with_astar(baseline_grid, grid),
        _run_bcd_with_astar(baseline_grid, grid),
        _run_stc_with_astar(baseline_grid, grid),
        _run_cpp_with_reconnect(
            planning_grid,
            use_ma=False,
            mo_params=mo_params,
            robot_length_cells=int(robot_length_cells),
            robot_width_cells=int(robot_width_cells),
            strip_width_cells=strip_width_cells,
            strip_axis=strip_axis,
        ),
        _run_cpp_with_reconnect(
            planning_grid,
            use_ma=True,
            mo_params=mo_params,
            robot_length_cells=int(robot_length_cells),
            robot_width_cells=int(robot_width_cells),
            strip_width_cells=strip_width_cells,
            strip_axis=strip_axis,
        ),
    ]

    # Re-score coverage in the original map using footprint-swept area.
    for run in rows:
        covered_mask = _trajectory_coverage_mask(
            grid_shape=grid.shape,
            trajectory=run.trajectory,
            robot_length_cells=int(robot_length_cells),
            robot_width_cells=int(robot_width_cells),
        )
        run.covered_mask = covered_mask
        run.coverage = _coverage_ratio_with_mask(grid, covered_mask)
        # Keep the original map appearance for visualization, but preserve
        # the final movable-obstacle positions produced during execution.
        vis_grid = np.array(grid, copy=True)
        vis_grid[vis_grid == 8] = 0
        vis_grid[np.asarray(run.final_grid) == 8] = 8
        run.final_grid = vis_grid
        if run.coverage >= (1.0 - 1e-12):
            run.status = "FOUND"

    return {
        "map_id": map_id,
        "mo_mode": mo_mode,
        "robot_footprint_cells": {
            "length": int(robot_length_cells),
            "width": int(robot_width_cells),
        },
        "strip_coverage": {
            "enabled": bool(int(psc_settings["strip_width_cells"]) > 1),
            "width_cells": int(psc_settings["strip_width_cells"]),
            "axis": str(psc_settings["strip_axis"]),
        },
        "results": [
            {
                "method": r.method,
                "status": r.status,
                "coverage": r.coverage,
                "missed_mowing": 1.0 - r.coverage,
                "steps": r.steps,
                "cost": r.cost,
                "pushes": r.pushes,
            }
            for r in rows
        ],
        "_internal": rows,
    }


def _plot_three_way(
    map_id: str,
    result_bundle,
    out_dir: Path,
    path_line_width_cells: int = 1,
    figure_title: str | None = None,
    output_name: str | None = None,
) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    rows: List[RunResult] = result_bundle["_internal"]
    strip_cfg = result_bundle.get("strip_coverage", {})
    cols = len(rows)
    fig, axes = plt.subplots(1, cols, figsize=(6 * cols, 6))
    if cols == 1:
        axes = [axes]

    for ax, run in zip(axes, rows):
        grid = run.final_grid
        h, w = grid.shape

        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(-0.5, h - 0.5)
        ax.set_xticks(range(w))
        ax.set_yticks(range(h))
        ax.grid(True, linestyle="-", linewidth=0.5, color="gray", alpha=0.2)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)

        # Static obstacles
        for r, c in np.argwhere(grid == 1):
            rect = patches.Rectangle((c - 0.5, r - 0.5), 1, 1, linewidth=1, edgecolor="black", facecolor="darkgray", alpha=0.9)
            ax.add_patch(rect)

        # Movable obstacles
        for r, c in np.argwhere(grid == 8):
            circ = patches.Circle((c, r), 0.32, linewidth=1, edgecolor="darkblue", facecolor="lightskyblue", alpha=0.9)
            ax.add_patch(circ)

        # Push annotations: hollow source markers and arrows to the parked positions.
        push_moves = _extract_push_transitions(run.trajectory)
        for (rs, cs), (rd, cd) in push_moves:
            src_mark = patches.Circle(
                (cs, rs),
                0.18,
                linewidth=1.2,
                edgecolor="darkorange",
                facecolor="none",
                linestyle="--",
                alpha=0.95,
                zorder=6,
            )
            ax.add_patch(src_mark)
            arr = patches.FancyArrowPatch(
                (cs, rs),
                (cd, rd),
                arrowstyle="->",
                mutation_scale=10,
                linewidth=1.4,
                color="darkorange",
                alpha=0.9,
                zorder=6,
            )
            ax.add_patch(arr)

        # Start
        starts = np.argwhere(grid == 2)
        if len(starts):
            sr, sc = starts[0]
            scirc = patches.Circle((sc, sr), 0.36, linewidth=1.5, edgecolor="green", facecolor="lightgreen", alpha=0.95)
            ax.add_patch(scirc)
            ax.text(sc, sr, "S", ha="center", va="center", fontsize=10, fontweight="bold", color="darkgreen")

        # Draw strip-group guides so lane bundles are visually explicit.
        if bool(strip_cfg.get("enabled", False)):
            sw = max(1, int(strip_cfg.get("width_cells", 1)))
            sax = str(strip_cfg.get("axis", "col"))
            if sw > 1:
                if sax == "col":
                    anchor_right = False
                    if len(starts):
                        anchor_right = int(starts[0][1]) >= (w / 2.0)
                    b = sw
                    while b < w:
                        xline = (w - b - 0.5) if anchor_right else (b - 0.5)
                        ax.axvline(x=xline, color="#3b78a8", linestyle="--", linewidth=0.7, alpha=0.35, zorder=1)
                        b += sw
                else:
                    anchor_bottom = False
                    if len(starts):
                        anchor_bottom = int(starts[0][0]) >= (h / 2.0)
                    b = sw
                    while b < h:
                        yline = (h - b - 0.5) if anchor_bottom else (b - 0.5)
                        ax.axhline(y=yline, color="#3b78a8", linestyle="--", linewidth=0.7, alpha=0.35, zorder=1)
                        b += sw

        # Covered swath overlay (useful for large robot footprint).
        if run.covered_mask is not None:
            overlay = np.zeros((h, w, 4), dtype=float)
            overlay[run.covered_mask] = (0.17, 0.62, 0.98, 0.20)
            ax.imshow(overlay, origin="upper", interpolation="nearest", zorder=0)

        line_w = max(1, int(path_line_width_cells))
        if line_w > 1:
            line_mask = _trajectory_line_mask((h, w), run.trajectory, line_w)
            line_ov = np.zeros((h, w, 4), dtype=float)
            line_ov[line_mask] = (0.04, 0.43, 0.78, 0.85)
            ax.imshow(line_ov, origin="upper", interpolation="nearest", zorder=4)
        else:
            xs = [step[2] for step in run.trajectory]
            ys = [step[1] for step in run.trajectory]
            if len(xs) >= 2:
                ax.plot(xs, ys, linewidth=2)

        title = f"{run.method}\nstatus={run.status}, cov={run.coverage:.2%}, pushes={run.pushes}"
        ax.set_title(title, fontsize=10)

    fig.suptitle(figure_title or f"MO-CPP experiment comparison - {map_id}", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (output_name or f"{map_id}_comparison.png")
    fig.savefig(out_path, dpi=220, metadata={"Software": None})
    plt.close(fig)
    return out_path


def _print_results_table(map_id: str, result_bundle):
    rows = result_bundle["results"]
    headers = ["Method", "Status", "Coverage", "Missed", "Steps", "Cost", "Pushes"]

    table_rows = []
    for row in rows:
        table_rows.append([
            row["method"],
            row["status"],
            f"{row['coverage']*100:.2f}%",
            f"{row['missed_mowing']*100:.2f}%",
            str(row["steps"]),
            f"{row['cost']:.2f}",
            str(row["pushes"]),
        ])

    widths = [len(h) for h in headers]
    for r in table_rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))

    def fmt(r):
        return " | ".join(c.ljust(widths[i]) for i, c in enumerate(r))

    print(f"\n=== Experiment Results ({map_id}) ===")
    print(fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for r in table_rows:
        print(fmt(r))
    print()


def _prompt_mo_mode() -> str:
    modes = sorted(MO_MODE_PRESETS.keys())
    print("Available MO-CPP modes:")
    for m in modes:
        print(f"  - {m}")
    while True:
        chosen = input(f"Please select a mode [{DEFAULT_MO_MODE}]: ").strip().lower()
        if not chosen:
            return DEFAULT_MO_MODE
        if chosen in MO_MODE_PRESETS:
            return chosen
        print(f"Invalid mode: {chosen}. Try again.")


def _prompt_map_id(catalog: Dict[str, np.ndarray]) -> str:
    keys = list(catalog.keys())
    print("Available scenarios:")
    print("  " + ", ".join(keys))
    normalized = {key.lower(): key for key in keys}
    while True:
        chosen = input("Please select a map id (e.g., A1, B3, C2, a, b, c): ").strip()
        if chosen in catalog:
            return chosen
        actual = normalized.get(chosen.lower())
        if actual is not None:
            return actual
        print(f"Invalid map id: {chosen}. Try again.")


def main():
    catalog = get_map_catalog()
    mo_mode = _prompt_mo_mode()
    map_id = _prompt_map_id(catalog)
    grid = catalog[map_id]

    result_bundle = run_all_methods_for_map(map_id, grid, mo_mode=mo_mode)

    out_dir = Path(__file__).resolve().parent / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    fig_path = _plot_three_way(map_id, result_bundle, out_dir)

    _print_results_table(map_id, result_bundle)
    mode_cfg = MO_MODE_PRESETS[mo_mode]
    print(f"MO-CPP mode: {mo_mode}")
    print(f"MA-A* push penalty (lambda): {mode_cfg['ma_lambda']}")
    print(f"Visualization saved to: {fig_path}")


if __name__ == "__main__":
    main()







