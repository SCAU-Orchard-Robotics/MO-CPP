from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _neighbors4(r: int, c: int):
    yield r - 1, c
    yield r + 1, c
    yield r, c - 1
    yield r, c + 1


def _largest_component_mask(mask: np.ndarray) -> np.ndarray:
    src = np.asarray(mask, dtype=bool)
    h, w = src.shape
    visited = np.zeros_like(src)
    best = np.zeros_like(src)
    best_size = 0

    for rr in range(h):
        for cc in range(w):
            if not src[rr, cc] or visited[rr, cc]:
                continue

            stack = [(rr, cc)]
            visited[rr, cc] = True
            cells: list[tuple[int, int]] = []
            while stack:
                cr, cc2 = stack.pop()
                cells.append((cr, cc2))
                for nr, nc in _neighbors4(cr, cc2):
                    if 0 <= nr < h and 0 <= nc < w and src[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))

            if len(cells) > best_size:
                best_size = len(cells)
                best.fill(False)
                for pr, pc in cells:
                    best[pr, pc] = True
    return best


def choose_start_cell(grid: np.ndarray, preferred: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """Choose a bottom-left start cell on the largest connected free component."""
    h, w = grid.shape
    if preferred is not None:
        rr, cc = preferred
        if 0 <= rr < h and 0 <= cc < w and grid[rr, cc] == 0:
            return rr, cc
        raise ValueError(f"Preferred start {preferred} is not a free cell")

    free_mask = grid == 0
    if not free_mask.any():
        raise ValueError("No free cell available to place start")

    largest = _largest_component_mask(free_mask)
    for rr in range(h - 2, 0, -1):
        for cc in range(1, w - 1):
            if largest[rr, cc]:
                return rr, cc

    cells = np.argwhere(largest)
    if len(cells):
        rr, cc = cells[-1]
        return int(rr), int(cc)
    raise ValueError("No free cell available to place start")
