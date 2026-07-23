import numpy as np
import copy
from enum import Enum, IntEnum, auto


class PlannerStatus(Enum):
    STANDBY = auto()
    COVERAGE_SEARCH = auto()
    NEARST_UNVISITED_SEARCH = auto()
    FOUND = auto()
    NOT_FOUND = auto()


class HeuristicType(Enum):
    MANHATTAN = auto()
    CHEBYSHEV = auto()
    VERTICAL = auto()
    HORIZONTAL = auto()


class CoveragePlanner():

    def __init__(self, map_open):
        self.map_grid = np.array(map_open, dtype=int, copy=True)

        # Possible movements in x and y axis
        self.movement = [[-1,  0],  # up
                         [0, -1],    # left
                         [1,  0],    # down
                         [0,  1]]    # right

        # Readable description['up', 'left', 'down', 'right']
        self.movement_name = ['^', '<', 'v', '>']

        # Possible actions performed by the robot
        self.action = [-1, 0, 1, 2]
        self.action_name = ['R', '#', 'L', 'B']  # Right,Forward,Left,Backwards
        self.action_cost = [.2, .1, .2, .4]

        # A star movement cost
        self.a_star_movement_cost = [1, 1, 1, 1]

        # currente position [x, y, orientation (default = 0)]
        self.current_pos = self.get_start_position()

        # Trajectory list of points
        self.current_trajectory = []
        self.current_trajectory_annotations = []

        # The grid that accumulate footprint-covered positions in the map.
        self.coverage_grid = np.copy(self.map_grid)
        # Center-cell visit memory (kept across search phases).
        self.center_visited_grid = np.zeros_like(self.map_grid)
        self.coverage_target_mask = None

        # The FSM variable
        self.state_ = PlannerStatus.STANDBY

        # Heuristic types of each search algorithm
        self.a_star_heuristic = HeuristicType.MANHATTAN
        self.cp_heuristic = HeuristicType.VERTICAL

        self.debug_level = -1

        # Optional: use MA-A* (Move+Push) when searching the closest unvisited cell
        self.use_ma_astar = False
        self.ma_lambda = 1.0
        self.ma_eps = 1.0
        self.ma_beta = 2.0
        self.ma_max_expansions = 15000
        self.ma_repeat_push_penalty = 6.0
        self.ma_max_repush_on_covered = 2
        self.ma_depart_covered_penalty = 8.0
        self.ma_unanchored_push_penalty = 1.2
        self.ma_push_to_uncovered_penalty = 6.0
        self.ma_stable_park_degree_min = 2
        self.ma_prune_reverse_push = True
        self.ma_apply_push_updates = True
        self.ma_stop_after_unsynchronized_push = False
        # Penalize traversing center-cells that are already footprint-covered.
        self.coverage_revisit_penalty = 0.35

        # Robot footprint (cells). Default keeps original point-robot behavior.
        self.robot_length_cells = 1
        self.robot_width_cells = 1

        # Strip-level coverage abstraction (by robot width).
        self.strip_mode_enabled = False
        self.strip_width_cells = 1
        self.strip_axis = 'col'   # 'col' => vertical strips, 'row' => horizontal strips
        self.strip_anchor_side = 'left'
        self.strip_lateral_move_penalty = 0.8
        self.strip_id_map = None
        self.strip_count = 0
        self.strip_covered_mask = None

    # Set the debug level
    # Determine how much information is going to be shown in the terminal
    def set_debug_level(self, level):
        self.debug_level = level


    def set_robot_footprint(self, length_cells=1, width_cells=1):
        length_cells = int(length_cells)
        width_cells = int(width_cells)
        if length_cells < 1 or width_cells < 1:
            raise ValueError("length_cells and width_cells must be >= 1")
        self.robot_length_cells = length_cells
        self.robot_width_cells = width_cells


    def set_strip_coverage(self, width_cells=1, axis='col'):
        width_cells = int(width_cells)
        if width_cells < 1:
            raise ValueError("width_cells must be >= 1")
        if axis not in ('col', 'row'):
            raise ValueError("axis must be 'col' or 'row'")

        self.strip_mode_enabled = width_cells > 1
        self.strip_width_cells = width_cells
        self.strip_axis = axis
        self.strip_id_map = None
        self.strip_count = 0
        self.strip_covered_mask = None

    def _rebuild_strip_index(self):
        if not self.strip_mode_enabled:
            self.strip_id_map = None
            self.strip_count = 0
            self.strip_covered_mask = None
            return

        H, W = self.map_grid.shape
        if self.coverage_target_mask is not None:
            target = np.array(self.coverage_target_mask, dtype=bool, copy=False)
        else:
            target = (self.map_grid != 1)

        target = target & (self.map_grid != 1) & (self.map_grid != 8)

        sid_map = np.full((H, W), -1, dtype=np.int32)
        sid = 0

        # Anchor strips from the start side so lane groups match the expected
        # right->left / bottom->top sweep order in field runs.
        sx, sy = int(self.current_pos[0]), int(self.current_pos[1])
        if self.strip_axis == 'col':
            self.strip_anchor_side = 'right' if sy >= (W / 2.0) else 'left'
            n_bands = int(np.ceil(W / float(self.strip_width_cells)))
            for b in range(n_bands):
                if self.strip_anchor_side == 'right':
                    c1 = W - b * self.strip_width_cells
                    c0 = max(0, c1 - self.strip_width_cells)
                else:
                    c0 = b * self.strip_width_cells
                    c1 = min((b + 1) * self.strip_width_cells, W)
                band_mask = np.zeros((H, W), dtype=bool)
                band_mask[:, c0:c1] = True
                use = target & band_mask
                if np.any(use):
                    sid_map[use] = sid
                    sid += 1
        else:
            self.strip_anchor_side = 'bottom' if sx >= (H / 2.0) else 'top'
            n_bands = int(np.ceil(H / float(self.strip_width_cells)))
            for b in range(n_bands):
                if self.strip_anchor_side == 'bottom':
                    r1 = H - b * self.strip_width_cells
                    r0 = max(0, r1 - self.strip_width_cells)
                else:
                    r0 = b * self.strip_width_cells
                    r1 = min((b + 1) * self.strip_width_cells, H)
                band_mask = np.zeros((H, W), dtype=bool)
                band_mask[r0:r1, :] = True
                use = target & band_mask
                if np.any(use):
                    sid_map[use] = sid
                    sid += 1

        self.strip_id_map = sid_map
        self.strip_count = int(sid)
        self.strip_covered_mask = np.zeros((self.strip_count,), dtype=bool)

    def _axis_extents(self, cells):
        neg = (int(cells) - 1) // 2
        pos = int(cells) // 2
        return neg, pos

    def _footprint_offsets(self, orientation):
        # vertical heading: up/down (0,2), horizontal: left/right (1,3)
        if int(orientation) % 2 == 0:
            ln, lp = self._axis_extents(self.robot_length_cells)
            wn, wp = self._axis_extents(self.robot_width_cells)
            return [(dr, dc) for dr in range(-ln, lp + 1) for dc in range(-wn, wp + 1)]
        wn, wp = self._axis_extents(self.robot_width_cells)
        ln, lp = self._axis_extents(self.robot_length_cells)
        return [(dr, dc) for dr in range(-wn, wp + 1) for dc in range(-ln, lp + 1)]

    def _mark_pose_coverage(self, closed, x, y, orientation, strip_cov=None):
        H, W = closed.shape
        for dr, dc in self._footprint_offsets(orientation):
            xr = x + dr
            yc = y + dc
            if xr < 0 or xr >= H or yc < 0 or yc >= W:
                continue
            # Do not mark hard obstacles or currently occupied movable obstacles as covered.
            if int(self.map_grid[xr][yc]) in (1, 8):
                continue
            closed[xr][yc] = 1
            if strip_cov is not None and self.strip_mode_enabled and self.strip_id_map is not None:
                sid = int(self.strip_id_map[xr][yc])
                if sid >= 0:
                    strip_cov[sid] = True

    def _is_coverage_target_cell(self, x, y):
        if x < 0 or x >= len(self.map_grid) or y < 0 or y >= len(self.map_grid[0]):
            return False
        if int(self.map_grid[x][y]) in (1, 8):
            return False
        if self.coverage_target_mask is None:
            return True
        return bool(self.coverage_target_mask[x][y])

    def _pose_new_coverage_gain(self, closed, x, y, orientation, strip_cov=None):
        H, W = closed.shape

        gain = 0
        new_sids = set()
        for dr, dc in self._footprint_offsets(orientation):
            xr = x + dr
            yc = y + dc
            if xr < 0 or xr >= H or yc < 0 or yc >= W:
                continue
            if not self._is_coverage_target_cell(xr, yc):
                continue
            if int(closed[xr][yc]) != 1:
                gain += 1
            if (
                strip_cov is not None
                and self.strip_mode_enabled
                and self.strip_id_map is not None
            ):
                sid = int(self.strip_id_map[xr][yc])
                if sid >= 0 and not bool(strip_cov[sid]):
                    new_sids.add(sid)

        # Keep strip-priority, but preserve cell-level gain to avoid adjacent
        # overlapped return lanes.
        if strip_cov is not None and self.strip_mode_enabled and self.strip_id_map is not None:
            return int(10000 * len(new_sids) + gain)
        return gain

    def _mark_trajectory_coverage(self, trajectory):
        if trajectory is None:
            return
        for node in trajectory:
            x = int(node[1])
            y = int(node[2])
            o = int(node[3]) if node[3] is not None else 0
            self._mark_pose_coverage(self.coverage_grid, x, y, o, strip_cov=self.strip_covered_mask)

    def _mark_trajectory_centers(self, trajectory):
        if trajectory is None:
            return
        H, W = self.center_visited_grid.shape
        for node in trajectory:
            x = int(node[1])
            y = int(node[2])
            if 0 <= x < H and 0 <= y < W and int(self.map_grid[x][y]) == 0:
                self.center_visited_grid[x][y] = 1

    def compute(self):
        self.printd("compute", "{}".format(self.state_.name), 1)
        while self.compute_non_blocking():
            pass
        return self.state_

    # The finite state machine that will handle searching strategy
    # Returns True if search is not finished

    def compute_non_blocking(self):
        self.printd("compute_non_blocking", "{}".format(self.state_.name), 1)
        searching = False

        # Start the FSM by switching through the self.state_ attribute
        if self.state_ == PlannerStatus.COVERAGE_SEARCH:

            # Search using coverage_search algorithm
            heuristic = self.create_heuristic(
                self.current_pos, self.cp_heuristic)
            res = self.coverage_search(self.current_pos, heuristic)

            # Update the current position to the final search position
            self.current_pos = [res[1][-1][1], res[1][-1][2], res[1][-1][3]]

            self.append_trajectory(res[1], "CS")

            # Update the current coverage_grid
            self.coverage_grid = res[2]

            # Check if path was successfully found. If not, try to find the closest unvisited position
            if res[0]:
                self.state_ = PlannerStatus.FOUND
                self.current_trajectory[-1][6] = PlannerStatus.FOUND
            else:
                self.state_ = PlannerStatus.NEARST_UNVISITED_SEARCH
                searching = True

        elif self.state_ == PlannerStatus.NEARST_UNVISITED_SEARCH:

            # Search using a_star_search_closest_unvisited algorithm
            heuristic = self.create_heuristic(
                self.current_pos, self.a_star_heuristic)
            if getattr(self, 'use_ma_astar', False):
                res = self.ma_astar_search_closest_unvisited(
                    self.current_pos,
                    heuristic,
                    lam=getattr(self, 'ma_lambda', 1.0),
                    prune_reverse_push=getattr(self, 'ma_prune_reverse_push', True),
                )
            else:
                res = self.a_star_search_closest_unvisited(
                    self.current_pos, heuristic)

            # In case a path was found
            if res[0]:
                # Update the current position to the final search position
                self.current_pos = [res[1][-1][1],
                                    res[1][-1][2], res[1][-1][3]]

                self.append_trajectory(res[1], "A*")
                # Reconnection motion also contributes to coverage.
                self._mark_trajectory_coverage(res[1])
                self._mark_trajectory_centers(res[1])

                # If MA-A* was used, apply PUSH-induced obstacle displacements to the maps
                pushed_without_update = False
                if getattr(self, 'use_ma_astar', False) and getattr(self, 'ma_apply_push_updates', True):
                    self.apply_push_updates_from_trajectory(res[1])
                elif getattr(self, 'use_ma_astar', False):
                    pushed_without_update = any(row[4] == 'PUSH' for row in res[1])

                if pushed_without_update and getattr(self, 'ma_stop_after_unsynchronized_push', False):
                    if self.check_full_coverage(self.map_grid, self.coverage_grid, self.strip_covered_mask):
                        self.state_ = PlannerStatus.FOUND
                    else:
                        self.state_ = PlannerStatus.NOT_FOUND
                    if len(self.current_trajectory) > 0:
                        self.current_trajectory[-1][6] = self.state_
                    return False

                # Set FSM to do a coverage search again
                self.state_ = PlannerStatus.COVERAGE_SEARCH
                searching = True

            # If no path was found, just finish searching
            else:
                if self.check_full_coverage(self.map_grid, self.coverage_grid, self.strip_covered_mask):
                    self.state_ = PlannerStatus.FOUND
                    if len(self.current_trajectory) > 0:
                        self.current_trajectory[-1][6] = PlannerStatus.FOUND
                else:
                    self.state_ = PlannerStatus.NOT_FOUND
                    if len(self.current_trajectory) > 0:
                        self.current_trajectory[-1][6] = PlannerStatus.NOT_FOUND

        else:
            self.printd("compute_non_blocking",
                        "Invalid state given, stop FSM", 0)

        return searching

    # Restart initial position, coverage grid and trajectory list, and set ready to start searching
    def start(self, initial_orientation=0, a_star_heuristic=None, cp_heuristic=None):

        # Set current position to the given map start position
        self.current_pos = self.get_start_position(
            orientation=initial_orientation)

        self.coverage_grid = np.copy(self.map_grid)
        self.center_visited_grid = np.zeros_like(self.map_grid)
        self._rebuild_strip_index()
        # Mark initial swept area as already covered for CPP bookkeeping.
        self._mark_pose_coverage(
            self.coverage_grid,
            int(self.current_pos[0]),
            int(self.current_pos[1]),
            int(self.current_pos[2]),
            strip_cov=self.strip_covered_mask,
        )
        self.center_visited_grid[int(self.current_pos[0])][int(self.current_pos[1])] = 1
        self.current_trajectory = []
        self.current_trajectory_annotations = []

        if cp_heuristic is not None:
            self.cp_heuristic = cp_heuristic
        if a_star_heuristic is not None:
            self.a_star_heuristic = a_star_heuristic

        self.state_ = PlannerStatus.COVERAGE_SEARCH
        self.printd("start", " Search set to start at {}, trajectory and coverage grid is cleared".format(
            self.current_pos), debug_level=1)

    def coverage_search(self, initial_pos, heuristic):
        # closed_area tracks footprint-swept coverage for completion checks.
        closed = np.copy(self.coverage_grid)
        closed_strip = None if self.strip_covered_mask is None else np.copy(self.strip_covered_mask)
        self._mark_pose_coverage(
            closed,
            int(initial_pos[0]),
            int(initial_pos[1]),
            int(initial_pos[2]),
            strip_cov=closed_strip,
        )

        # closed_center tracks center-cell visits to avoid local cycling.
        closed_center = np.copy(self.center_visited_grid)
        closed_center[int(initial_pos[0])][int(initial_pos[1])] = 1

        if self.debug_level > 1:
            self.printd("coverage_search",
                        "initial closed grid:", 2)
            print(closed)

        x = initial_pos[0]
        y = initial_pos[1]
        o = initial_pos[2]
        v = 0

        # Fill the initial coord in the iteration list
        trajectory = [[v, x, y, o, None, None, self.state_]]

        complete_coverage = False
        resign = False
        zero_gain_streak = 0
        max_zero_gain_streak = int(getattr(self, 'strip_zero_gain_streak_limit', max(2, int(self.robot_width_cells))))

        while not complete_coverage and not resign:

            if self.check_full_coverage(self.map_grid, closed, closed_strip):
                self.printd("coverage_search", "Complete coverage", 2)
                complete_coverage = True

            else:
                # Get the last visited coord info
                v = trajectory[-1][0]
                x = trajectory[-1][1]
                y = trajectory[-1][2]
                o = trajectory[-1][3]

                # [accumulated_cost, x_pos, y_pos, orientation, action_performed_to_get_here, next_action, state,
                #  gain, lateral_pen, heuristic_cost, action_cost, sweep_axis_pen, heading_change_pen]
                possible_next_coords = []

                # calculate the possible next coords
                for a in range(len(self.action)):
                    o2 = (self.action[a]+o) % len(self.movement)
                    x2 = x + self.movement[o2][0]
                    y2 = y + self.movement[o2][1]

                    # Check if it is out of the map boundaries
                    if x2 >= 0 and x2 < len(self.map_grid) and y2 >= 0 and y2 < len(self.map_grid[0]):
                        # Center cell must be free and not yet used by CPP center-trace.
                        if closed_center[x2][y2] == 0 and self.map_grid[x2][y2] == 0:
                            gain = self._pose_new_coverage_gain(closed, int(x2), int(y2), int(o2), strip_cov=closed_strip)
                            # Compose projected score; prefer steps that add new swept coverage.
                            lateral_pen = 0.0
                            if self.strip_mode_enabled:
                                if self.strip_axis == 'col' and int(y2) != int(y):
                                    lateral_pen = float(getattr(self, 'strip_lateral_move_penalty', 0.8))
                                elif self.strip_axis == 'row' and int(x2) != int(x):
                                    lateral_pen = float(getattr(self, 'strip_lateral_move_penalty', 0.8))
                            h2 = heuristic[x2][y2]
                            a_cost = self.action_cost[a]
                            if self.cp_heuristic == HeuristicType.VERTICAL:
                                sweep_axis_pen = 0.0 if int(o2) % 2 == 0 else 1.0
                            elif self.cp_heuristic == HeuristicType.HORIZONTAL:
                                sweep_axis_pen = 0.0 if int(o2) % 2 == 1 else 1.0
                            else:
                                sweep_axis_pen = 0.0
                            heading_change_pen = 0.0 if int(o2) == int(o) else 1.0
                            v2 = v + a_cost + h2 + lateral_pen
                            possible_next_coords.append(
                                [v2, x2, y2, o2, a, None, self.state_, gain, lateral_pen, h2, a_cost, sweep_axis_pen, heading_change_pen])

                # If there isn any possible next position, stop searching
                if len(possible_next_coords) == 0:
                    resign = True
                    self.printd("coverage_search",
                                "Could not find a next unvisited coord", 2)

                # otherwise update the trajectory list wiht the next position with the lowest possible cost
                else:
                    # Prefer moves that add new swept/strip coverage.
                    gainful = [c for c in possible_next_coords if int(c[7]) > 0]
                    if len(gainful) > 0:
                        gainful.sort(
                            key=lambda c: (
                                -int(c[7]),
                                float(c[11]),
                                float(c[12]),
                                float(c[8]),
                                float(c[10]),
                                float(c[9]),
                                float(c[0]),
                            )
                        )
                        chosen = gainful[0]
                        zero_gain_streak = 0
                    else:
                        possible_next_coords.sort(
                            key=lambda c: (
                                float(c[11]),
                                float(c[12]),
                                float(c[8]),
                                float(c[10]),
                                float(c[9]),
                                float(c[0]),
                            )
                        )
                        chosen = possible_next_coords[0]
                        if self.strip_mode_enabled and closed_strip is not None:
                            zero_gain_streak += 1
                            if zero_gain_streak > max_zero_gain_streak:
                                resign = True
                                self.printd(
                                    "coverage_search",
                                    "Strip mode: zero-gain streak limit reached, hand over to reconnect",
                                    2,
                                )
                                continue

                    # update the last trajectory next_action
                    trajectory[-1][5] = chosen[4]

                    # add the lowest cost possible_next_coords to the trajectory list
                    trajectory.append(chosen[:7])

                    # Mark center trace and footprint-swept area for the chosen next pose.
                    nx = int(chosen[1])
                    ny = int(chosen[2])
                    no = int(chosen[3])
                    closed_center[nx][ny] = 1
                    self._mark_pose_coverage(closed, nx, ny, no, strip_cov=closed_strip)

        if self.debug_level > 1:
            self.printd("coverage_search", "Heuristic: ", 2)
            print(heuristic)

            self.printd("coverage_search", "Closed: ", 2)
            print(closed)

            self.printd("coverage_search", "Policy: ", 2)
            self.print_policy_map(trajectory, [])

            self.printd("coverage_search", "Trajectory: ", 2)
            self.print_trajectory(trajectory)

        total_cost = self.calculate_trajectory_cost(trajectory)
        total_steps = len(trajectory)-1

        self.printd("coverage_search", "found: {}, total_steps: {}, total_cost: {}".format(
            not resign, total_steps, total_cost), 1)

        # Persist center-visit memory across FSM phases.
        self.center_visited_grid = closed_center
        if closed_strip is not None:
            self.strip_covered_mask = closed_strip

        # Pack the standard response
        # trajectory:   [value , x, y, orientation, action_performed_to_get_here, next_action, current_state_]
        # res:          [Success?, trajectory, final_coverage_grid,total_cost_actions,total_steps]
        res = [not resign, trajectory, closed, total_cost, total_steps]

        return res

    # Find the shortest path between init and goal coords based on the A* Search algorithm
    def a_star_search_closest_unvisited(self, initial_pos, heuristic):

        # Create a reference grid for visited positions
        closed = np.zeros_like(self.map_grid)
        closed[initial_pos[0]][initial_pos[1]] = 1

        if self.debug_level > 1:
            self.printd("a_star_search_closest_unvisited",
                        "initial closed grid:", 2)
            print(closed)

        # Movement orientation at the A* visited positions
        orientation = np.full(
            (np.size(self.map_grid, 0), np.size(self.map_grid, 1)), -1)
        orientation[initial_pos[0]][initial_pos[1]] = initial_pos[2]

        # Added the given A* initial position with its associated costs to the "open" list
        # "open" is a list of valid positions to expand: [[f, g, x, y]]
        # g: accumulated a* movement_cost (start it with 0 cost)
        # f: total cost = a*_movement_cost + heuristic_cost at given position
        # x,y: given position
        x = initial_pos[0]
        y = initial_pos[1]
        g = 0
        f = g + heuristic[x][y]
        open = [[f, g, x, y]]

        found = False  # Whether a unvisited position is found or not
        resign = False  # flag set if we can't find expand

        while not found and not resign:
            self.printd("a_star_search_closest_unvisited",
                        " open: {}".format(open), 2)

            # If there isn't any more positions to expand, the unvisited position could not be found, then resign
            if len(open) == 0:
                resign = True
                self.printd("a_star_search_closest_unvisited",
                            " Fail to find a path", 2)

            # Otherwise expand search again
            else:

                # Sort open positions list by total cost, in descending order and reverse it to pop the element with lowest total cost
                open.sort(key=lambda x: x[0])  # +heuristic[x[1]][x[2]])
                open.reverse()
                next = open.pop()

                # update current search x,y,g
                x = next[2]
                y = next[3]
                g = next[1]

                # Goal: reaching a pose that can add new footprint coverage.
                o_gain = orientation[x][y] if int(orientation[x][y]) >= 0 else int(initial_pos[2])
                if self._pose_new_coverage_gain(self.coverage_grid, int(x), int(y), int(o_gain)) > 0:
                    found = True
                else:
                    # calculate the possible next coords
                    for i in range(len(self.movement)):
                        x_next = x + self.movement[i][0]
                        y_next = y + self.movement[i][1]

                        # Check if it is out of the map boundaries
                        if x_next >= 0 and x_next < len(self.map_grid) and y_next >= 0 and y_next < len(self.map_grid[0]):
                            # Check if this position was already visited or if it is a visitable position on the map
                            if closed[x_next][y_next] == 0 and self.map_grid[x_next][y_next] == 0:
                                revisit_pen = float(getattr(self, 'coverage_revisit_penalty', 0.0)) if int(self.coverage_grid[x_next][y_next]) == 1 else 0.0
                                o_cur = int(orientation[x][y]) if int(orientation[x][y]) >= 0 else int(initial_pos[2])
                                a_idx = (i - o_cur + 1) % len(self.action)
                                g2 = g + float(self.action_cost[a_idx]) + revisit_pen
                                f = g2 + heuristic[x_next][y_next]
                                open.append([f, g2, x_next, y_next])
                                closed[x_next][y_next] = 1
                                orientation[x_next][y_next] = i

        # initialize the trajectory
        trajectory = []

        # If path was found, then build the trajectory.
        # x and y at this point represents the last position on the search, which is the unvisited position
        if found:

            # Add the last position to the trajectory list, with both actions as None (they will be set later)
            trajectory = [
                [0, x, y, orientation[x][y], None, None, self.state_]]

            # Add the initial orientation to the orientation matrix
            orientation[initial_pos[0]][initial_pos[1]] = initial_pos[2]

            # Go backwards from the unvisited position founded to this search inital position
            # the 0 postfix means that this variable referes to the predecessor position, as 
            # this process below starts from the final position to the start position of the A*
            while (x != initial_pos[0] or y != initial_pos[1]):
                # Calculate the path predecessor position
                x0 = x - self.movement[orientation[x][y]][0]
                y0 = y - self.movement[orientation[x][y]][1]
                # The predecessor orientation is the one on the orientation matrix
                o0 = orientation[x0][y0]
                # The predecessor action will be set in the next iteration (its the next action of one position before it)
                a0 = None

                # Compute the required action index to get from the predecessor position to current iteration position
                a = (trajectory[-1][3]-o0 + 1) % len(self.action)

                # Update the successor position "action_performed_to_get_here" with the current next_action
                trajectory[-1][4] = a

                # Add the predecessor position and actions to the trajectory list
                trajectory.append([0, x0, y0, o0, a0, a, self.state_])

                # update x and y with the predecessor position, for next iteration
                x = x0
                y = y0

            trajectory.reverse()

        if self.debug_level > 1:
            self.printd("a_star_search_closest_unvisited", "Heuristic: ", 2)
            print(heuristic)

            self.printd("a_star_search_closest_unvisited", "Orientation: ", 2)
            print(orientation)

            self.printd("a_star_search_closest_unvisited", "Policy: ", 2)
            self.print_policy_map(trajectory, [])

            self.printd("[a_star_search_closest_unvisited", "Trajectory: ", 2)
            self.print_trajectory(trajectory)

        total_cost = self.calculate_trajectory_cost(trajectory)
        total_steps = len(trajectory)-1

        self.printd("a_star_search_closest_unvisited", "found: {}, total_steps: {}, total_cost: {}".format(
            found, total_steps, total_cost), 1)

        # Pack the standard response
        # trajectory:   [value , x, y, orientation, action_performed_to_get_here, next_action, current_state_]
        # res:          [Success?, trajectory, final_coverage_grid,total_cost_actions,total_steps]
        res = [found, trajectory, None, total_cost, total_steps]
        return res

    # Merge the two given grids and return True if all visitable positions were visited

    def ma_astar_search_closest_unvisited(self, initial_pos, heuristic, lam=1.0, prune_reverse_push=True):
        """MA-A* variant to reach the closest unvisited cell (coverage_grid==0) while allowing Push actions.

        Returns:
            [found(bool), trajectory(list)] with the same trajectory format as a_star_search_closest_unvisited.
            trajectory element: [0, x, y, orientation, action_performed_to_get_here, next_action, state]
            where action_performed_to_get_here is extended to include a string marker: 'MOVE' or 'PUSH'.
        """
        eps = float(getattr(self, 'ma_eps', 1.0))
        beta = float(getattr(self, 'ma_beta', 0.0))

        # --- Parse static and movable cells from the current map ---
        static = set()
        mov0 = []
        H, W = len(self.map_grid), len(self.map_grid[0])
        for x in range(H):
            for y in range(W):
                v = int(self.map_grid[x][y])
                if v == 1:
                    static.add((x, y))
                elif v == 8:
                    mov0.append((x, y))

        def canon(mov_list):
            return tuple(sorted(mov_list))

        def in_bounds(x, y):
            return 0 <= x < H and 0 <= y < W

        def is_free(x, y, mov):
            return in_bounds(x, y) and ((x, y) not in static) and ((x, y) not in mov)

        def local_free_degree(x, y, mov):
            deg = 0
            for dx, dy in self.movement:
                xn, yn = x + dx, y + dy
                if is_free(xn, yn, mov):
                    deg += 1
            return deg

        target_mask = self.coverage_target_mask
        if target_mask is None:
            target_mask = (self.map_grid != 1)

        def is_unvisited_target_free_state(x, y, mov):
            if not bool(target_mask[x][y]):
                return False
            if (x, y) in static or (x, y) in mov:
                return False
            return int(self.coverage_grid[x][y]) != 1

        # Keep a memory of already-covered path cells to avoid repeatedly pushing
        # the same obstacle further once it has been parked on covered area.
        historical_visited = set()
        for vx, vy in np.argwhere(self.coverage_grid == 1):
            historical_visited.add((int(vx), int(vy)))
        for node in self.current_trajectory:
            historical_visited.add((int(node[1]), int(node[2])))

        def is_historical_covered_cell(xc, yc):
            return ((xc, yc) in historical_visited) or (int(self.coverage_grid[xc][yc]) == 1)

        def push_risk(xb, yb, mov2):
            # Parking on already-covered cells is preferred.
            push_to_uncovered_pen = 0.0
            if not is_historical_covered_cell(xb, yb):
                push_to_uncovered_pen = float(getattr(self, 'ma_push_to_uncovered_penalty', 6.0))
            # Destination in a narrow neighborhood has higher chance to cause blockage.
            narrow_pen = 1.0 if local_free_degree(xb, yb, mov2) <= 1 else 0.0
            return push_to_uncovered_pen + narrow_pen

        # State key: (x, y, mov_tuple, repush_on_covered_count)
        start = (initial_pos[0], initial_pos[1])
        start_ori = initial_pos[2]
        mov_start = canon(mov0)
        s0 = (start[0], start[1], mov_start, 0)

        # A* containers
        import heapq
        OPEN = []
        gScore = {s0: 0.0}
        parent = {}  # s -> (prev_s, kind, dir_idx)
        CLOSED = set()
        max_repush_on_covered = int(getattr(self, 'ma_max_repush_on_covered', 2))

        # store last push dir for pruning in the heap item (not part of the state key)
        # heap item: (f, g, x, y, mov_tuple, repush_count, last_push_dir)
        h0 = float(heuristic[start[0]][start[1]])
        heapq.heappush(OPEN, (h0, 0.0, start[0], start[1], mov_start, 0, None))

        found_state = None
        expansions = 0
        max_expansions = int(getattr(self, 'ma_max_expansions', 15000))

        while OPEN:
            f, g, x, y, mov, repush_count, last_push_dir = heapq.heappop(OPEN)
            s = (x, y, mov, repush_count)
            if s in CLOSED:
                continue
            CLOSED.add(s)
            expansions += 1
            if expansions > max_expansions:
                break

            # Goal: robot reaches an unvisited target cell that is free in this state.
            if is_unvisited_target_free_state(x, y, mov):
                found_state = s
                break

            # Expand actions
            for dir_idx, (dx, dy) in enumerate(self.movement):
                # ---- Move ----
                xn, yn = x + dx, y + dy
                if is_free(xn, yn, mov):
                    s1 = (xn, yn, mov, repush_count)
                    revisit_pen = float(getattr(self, 'coverage_revisit_penalty', 0.0)) if int(self.coverage_grid[xn][yn]) == 1 else 0.0
                    g1 = g + float(self.a_star_movement_cost[dir_idx]) + revisit_pen
                    if g1 < gScore.get(s1, float('inf')):
                        gScore[s1] = g1
                        parent[s1] = (s, 'MOVE', dir_idx)
                        f1 = g1 + eps * float(heuristic[xn][yn])
                        heapq.heappush(OPEN, (f1, g1, xn, yn, mov, repush_count, last_push_dir))

                # ---- Push ----
                xa, ya = x + dx, y + dy
                xb, yb = x + 2*dx, y + 2*dy
                if in_bounds(xb, yb) and ((xa, ya) in mov) and is_free(xb, yb, mov):
                    # Prefer not to keep pushing obstacles along already-covered path.
                    repeat_push_on_covered = ((xa, ya) in historical_visited) and ((xb, yb) in historical_visited)
                    depart_covered_to_unvisited = ((xa, ya) in historical_visited) and ((xb, yb) not in historical_visited)
                    unanchored_push = ((xa, ya) not in historical_visited) and ((xb, yb) not in historical_visited)

                    # optional pruning: avoid immediate reverse push
                    if prune_reverse_push and last_push_dir is not None:
                        opp = (last_push_dir + 2) % 4
                        if dir_idx == opp:
                            continue

                    mov_set = set(mov)
                    mov_set.remove((xa, ya))
                    mov_set.add((xb, yb))
                    mov2 = canon(mov_set)

                    # Stop re-pushing once obstacle is parked on a covered and non-blocking cell.
                    min_deg = int(getattr(self, 'ma_stable_park_degree_min', 2))
                    src_stable = is_historical_covered_cell(xa, ya) and (local_free_degree(xa, ya, mov) >= min_deg)
                    dst_stable = is_historical_covered_cell(xb, yb) and (local_free_degree(xb, yb, mov2) >= min_deg)
                    if src_stable and dst_stable and (xa != xb or ya != yb):
                        continue

                    repush2 = repush_count + (1 if repeat_push_on_covered else 0)
                    if repush2 > max_repush_on_covered:
                        continue

                    s2 = (xa, ya, mov2, repush2)  # robot moves into the pushed cell
                    revisit_pen = float(getattr(self, 'coverage_revisit_penalty', 0.0)) if int(self.coverage_grid[xa][ya]) == 1 else 0.0
                    g2 = g + float(self.a_star_movement_cost[dir_idx]) + float(lam) + revisit_pen
                    if g2 < gScore.get(s2, float('inf')):
                        gScore[s2] = g2
                        parent[s2] = (s, 'PUSH', dir_idx)
                        risk = push_risk(xb, yb, mov2)
                        if repeat_push_on_covered:
                            risk += float(getattr(self, 'ma_repeat_push_penalty', 6.0))
                        if depart_covered_to_unvisited:
                            risk += float(getattr(self, 'ma_depart_covered_penalty', 8.0))
                        if unanchored_push:
                            risk += float(getattr(self, 'ma_unanchored_push_penalty', 1.2))
                        f2 = g2 + eps * float(heuristic[xa][ya]) + beta * risk
                        heapq.heappush(OPEN, (f2, g2, xa, ya, mov2, repush2, dir_idx))

        # If not found, return empty trajectory
        if found_state is None:
            return [False, []]

        # Reconstruct action list from parents (start -> goal)
        actions = []
        s = found_state
        while s != s0:
            prev_s, kind, dir_idx = parent[s]
            actions.append((kind, dir_idx))
            s = prev_s
        actions.reverse()

        # Reconstruct visited cells sequence
        cells = [(s0[0], s0[1])]
        kinds = [None]  # action performed to get here (for the first node: None)
        ori_seq = [start_ori]

        # helper: find relative action index a in {0,1,2,3} such that (ori + action[a])%4 == dir_idx
        def rel_action(ori, dir_idx):
            for a_idx, a_val in enumerate(self.action):
                if (ori + a_val) % 4 == dir_idx:
                    return a_idx
            return 1  # default forward

        # Build trajectory entries
        trajectory = []
        cur_x, cur_y = s0[0], s0[1]
        cur_ori = start_ori

        # Create entries for each state along the path
        for step_i, (kind, dir_idx) in enumerate(actions):
            # current node entry will have next_action
            a_idx = rel_action(cur_ori, dir_idx)

            # store current node (next_action points to action to execute)
            trajectory.append([0, cur_x, cur_y, cur_ori, kinds[-1], a_idx, self.state_])

            # advance to next cell
            dx, dy = self.movement[dir_idx]
            cur_x, cur_y = cur_x + dx, cur_y + dy
            cur_ori = dir_idx  # align heading with motion direction
            kinds.append(kind)

        # append final node (no next_action)
        trajectory.append([0, cur_x, cur_y, cur_ori, kinds[-1], None, self.state_])

        return [True, trajectory]



    def apply_push_updates_from_trajectory(self, traj):
        """Apply PUSH effects to self.map_grid and self.coverage_grid in-place.

        We interpret a trajectory node's field [4] as the action performed to reach that node.
        If traj[i][4] == 'PUSH', then the robot moved from traj[i-1] -> traj[i] and pushed
        the movable obstacle from traj[i] to traj[i] + (traj[i] - traj[i-1]).
        This updates both map_grid and coverage_grid so that subsequent planning sees the moved obstacle.
        """
        if traj is None or len(traj) < 2:
            return

        H, W = len(self.map_grid), len(self.map_grid[0])

        def in_bounds(x, y):
            return 0 <= x < H and 0 <= y < W

        # Collect current movable cells (value 8) from map_grid
        mov = set()
        for x in range(H):
            for y in range(W):
                if int(self.map_grid[x][y]) == 8:
                    mov.add((x, y))

        def set_cell(grid, x, y, val):
            if in_bounds(x, y):
                grid[x][y] = val

        # Apply each PUSH in sequence
        for i in range(1, len(traj)):
            kind = traj[i][4]
            if kind != 'PUSH':
                continue

            x0, y0 = traj[i-1][1], traj[i-1][2]
            x1, y1 = traj[i][1], traj[i][2]
            dx, dy = x1 - x0, y1 - y0

            # obstacle is at (x1,y1) before push, moves to (x1+dx, y1+dy)
            ox_from = (x1, y1)
            ox_to = (x1 + dx, y1 + dy)

            if ox_from in mov:
                mov.remove(ox_from)
                if in_bounds(*ox_to) and int(self.map_grid[ox_to[0]][ox_to[1]]) != 1:
                    mov.add(ox_to)

        # Rewrite movable layer in both maps: clear old 8s then set new positions
        for x in range(H):
            for y in range(W):
                if int(self.map_grid[x][y]) == 8:
                    self.map_grid[x][y] = 0
                if int(self.coverage_grid[x][y]) == 8:
                    self.coverage_grid[x][y] = 0

        for (x, y) in mov:
            set_cell(self.map_grid, x, y, 8)
            set_cell(self.coverage_grid, x, y, 8)

    def check_full_coverage(self, grid, closed, strip_cov=None):
        strip_done = True
        if self.strip_mode_enabled and strip_cov is not None and self.strip_count > 0:
            strip_done = bool(np.all(np.array(strip_cov, copy=False)))

        if self.coverage_target_mask is not None:
            target = np.array(self.coverage_target_mask, copy=False)
            if getattr(self, 'use_ma_astar', False):
                # In MO-CPP mode, a target cell hidden under a movable obstacle is
                # still unfinished until the obstacle is reconfigured or the cell
                # was already covered earlier. This prevents premature termination
                # when one last push would complete the map.
                area_done = bool(np.all(np.array(closed, copy=False)[target] == 1))
            else:
                # Baselines without pushing cannot recover cells that remain
                # occupied by movable obstacles, so keep the legacy exemption.
                free_target = target & (np.array(grid, copy=False) != 8)
                area_done = bool(np.all(np.array(closed, copy=False)[free_target] == 1))
            return bool(strip_done and area_done)

        # Fallback for legacy behavior without explicit target masks.
        area_done = bool(np.all(np.copy(grid) + np.copy(closed)))
        return bool(strip_done and area_done)

    # Return the Manhattan heuristic at given target point
    def create_manhattan_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = abs(x-target_point[0])+abs(y-target_point[1])
        return heuristic

    # Return the Chebyshev heuristic at given target point
    def create_chebyshev_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = max(
                    abs(x-target_point[0]), abs(y-target_point[1]))
        return heuristic

    # Return the horizontal heuristic at given target point
    def create_horizontal_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = abs(x-target_point[0])
        return heuristic

    # Return the vertical heuristic at given target point
    def create_vertical_heuristic(self, target_point):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                heuristic[x][y] = abs(y-target_point[1])
        return heuristic

    # Return the requested heuristic at the given target_point
    def create_heuristic(self, target_point, heuristic_type):
        heuristic = np.zeros_like(self.map_grid)
        for x in range(len(heuristic)):
            for y in range(len(heuristic[0])):
                if heuristic_type == HeuristicType.MANHATTAN:
                    heuristic[x][y] = abs(
                        x-target_point[0]) + abs(y-target_point[1])
                elif heuristic_type == HeuristicType.CHEBYSHEV:
                    heuristic[x][y] = max(
                        abs(x-target_point[0]), abs(y-target_point[1]))
                elif heuristic_type == HeuristicType.HORIZONTAL:
                    heuristic[x][y] = abs(x-target_point[0])
                elif heuristic_type == HeuristicType.VERTICAL:
                    heuristic[x][y] = abs(y-target_point[1])
        return heuristic

    # Return the initial x, y and orientation of the current map grid
    def get_start_position(self, orientation=0):
        for x in range(len(self.map_grid)):
            for y in range(len(self.map_grid[0])):
                if(self.map_grid[x][y] == 2):
                    return [x, y, orientation]

    # Append the given trajectory to the main trajectory
    def append_trajectory(self, new_trajectory, algorithm_ref):
        # If already has trajectory positions, remove duplicated positions by joining actions
        # and add a special obs at the end of the new first position list
        if len(self.current_trajectory) > 0 and len(new_trajectory) > 0:
            # As each search is only dependent of the current position, the
            # "action_performed_to_get_here" of the last accumulated trajectory
            # element has to be copied to the first element of the new trajectory.
            if new_trajectory[0][4] is None:
                new_trajectory[0][4] = self.current_trajectory[-1][4]

            # Add a special annotation to be shown at the policy map
            self.current_trajectory_annotations.append(
                [new_trajectory[0][1], new_trajectory[0][2], algorithm_ref])

            # remove the duplicated position
            self.current_trajectory.pop()

        # Add the computed path to the trajectory list
        for t in new_trajectory:
            self.current_trajectory.append(t)

    # Return the trajectory total cost
    def calculate_trajectory_cost(self, trajectory):
        cost = 0

        # Sum up the actions cost of each step
        for t in trajectory:
            if t[5] is not None:
                cost += self.action_cost[t[5]]
        return cost

    # Return a numpy array containing only the xy of the trajectory
    def get_xy_trajectory(self, trajectory):
        if type(trajectory) == list:
            if type(trajectory[0]) == list:
                return [t[1:3] for t in trajectory]
                # return np.array([t[1:3] for t in trajectory])
            return trajectory[1:3]
            # return np.array(trajectory[1:3])
        return []
        # return np.empty((0, 2))

    # Return the search results: [found?, total_steps, total_cost, trajectory, xy_trajectory]
    def result(self):
        found = self.state_ == PlannerStatus.FOUND
        total_steps = len(self.current_trajectory)-1
        total_cost = self.calculate_trajectory_cost(self.current_trajectory)
        xy_trajectory = self.get_xy_trajectory(self.current_trajectory)

        res = [found, total_steps, total_cost,
               self.current_trajectory, xy_trajectory]
        return res

    # Print a summary of the searching results
    def show_results(self):
        self.printd("show_results",
                    "Presenting the current searching results:\n")
        self.printd("show_results",
                    "Final status: {}".format(self.state_.name))
        # The last element just point to the last trajectory position, it is not a step done.
        self.printd("show_results", "Total steps: {}".format(
            len(self.current_trajectory)-1))
        self.printd("show_results", "Total cost: {:.2f}".format(
            self.calculate_trajectory_cost(self.current_trajectory)))
        if self.debug_level > 0:
            self.print_trajectory(self.current_trajectory)
        self.print_policy_map()

    # Print trajectory data
    def print_trajectory(self, trajectory):
        self.printd("print_trajectory", "Trajectory data:\n")
        print("{}\t{}\t{}\t{}\t{}\t{}".format(
            "l_cost", "x", "y", "orient.", "act_in", "act_next"))
        for t in trajectory:
            print("{:.2f}\t{}\t{}\t{}\t{}\t{}\t{}".format(
                t[0], t[1], t[2], t[3], t[4], t[5], t[6].name))

    # Print a given map grid with regular column width
    def print_map(self, m):
        for row in m:
            s = "["
            for i in range(len(m[0])):
                if type(row[i]) is str:
                    s += row[i]
                else:
                    s += "{:.1f}".format(row[i])
                if i is not (len(m[0])-1):
                    s += "\t,"
                else:
                    s += "\t]"
            print(s)

    # Compute and print the current policy map based on the trajectory list
    def print_policy_map(self, trajectory=None, trajectory_annotations=None):
        policy = [[" " for row in range(len(self.map_grid[0]))]
                  for col in range(len(self.map_grid))]

        # Place the reference of obstacles
        for col in range(len(self.map_grid[0])):
            for row in range(len(self.map_grid)):
                if self.map_grid[row][col] == 1:
                    policy[row][col] = "XXXXXX"

        if trajectory == None:
            trajectory = self.current_trajectory

        if trajectory_annotations == None:
            trajectory_annotations = self.current_trajectory_annotations

        # Place the next action names in each position
        for t in trajectory:
            if t[5] is not None:
                policy[t[1]][t[2]] += self.action_name[t[5]]

        # Place the annotations on the map
        trajectory_annotations.append(
            [trajectory[0][1], trajectory[0][2], "STA"])
        trajectory_annotations.append(
            [trajectory[-1][1], trajectory[-1][2], "END"])

        for t in trajectory_annotations:
            policy[t[0]][t[1]] += "@"+t[2]

        self.printd("print_policy_map", "Policy Map:\n")
        self.print_map(policy)

    # Print helper function with the standarized printing structure
    # [function_name] message
    def printd(self, f, m, debug_level=0):
        if debug_level <= self.debug_level:
            print("["+f+"] "+m)



















