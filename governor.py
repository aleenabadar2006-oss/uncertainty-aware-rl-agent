"""Safety governance system connecting ensemble uncertainty, internal condition, and safe BFS navigation."""
from collections import deque
import numpy as np

from environment import DELTAS


class Governor:
    """Monitors health, hydration, and ensemble uncertainty to enforce safe robot behavior.

    Safety priority order:
        1. Critical health      -> RECOVERY   (navigate safely to rest tile and heal)
        2. Critical hydration   -> SEEK_WATER (navigate safely to water station)
        3. Very high uncertainty -> ASK_HELP  (pause and allow human action override)
        4. Moderate uncertainty -> CAUTIOUS   (pick risk-averse, lava-avoiding action)
        5. Otherwise            -> NORMAL     (follow the ensemble's best action)
    """

    def __init__(
        self,
        low_threshold=0.35,
        high_threshold=0.8,
        low_health=35.0,
        recovery_target_health=70.0,
        low_hydration=20.0,
        hydration_target=60.0,
        risk_penalty=1.0,
    ):
        if low_threshold >= high_threshold:
            raise ValueError("low_threshold must be strictly less than high_threshold.")
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.low_health = float(low_health)
        self.recovery_target_health = float(recovery_target_health)
        self.low_hydration = float(low_hydration)
        self.hydration_target = float(hydration_target)
        self.risk_penalty = float(risk_penalty)

        # Hysteresis flags keep the robot recovering/hydrating until it reaches a safe margin.
        self.in_recovery = False
        self.in_hydration = False

    def reset(self):
        """Reset episode-level recovery and hydration tracking flags."""
        self.in_recovery = False
        self.in_hydration = False

    def update_thresholds(self, low_threshold, high_threshold):
        """Update uncertainty thresholds (useful after calibrating on training data)."""
        if low_threshold >= high_threshold:
            raise ValueError("low_threshold must be strictly less than high_threshold.")
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)

    def mode(self, health, hydration, uncertainty):
        """Determine the active operating mode using strict safety priorities."""
        # 1. Critical health -> RECOVERY (stay in RECOVERY until recovered above safe threshold).
        if health <= self.low_health:
            self.in_recovery = True
        elif self.in_recovery and health >= self.recovery_target_health:
            self.in_recovery = False

        if self.in_recovery:
            return "RECOVERY"

        # 2. Critical hydration -> SEEK_WATER (separate from uncertainty-based CAUTIOUS mode).
        if hydration <= self.low_hydration:
            self.in_hydration = True
        elif self.in_hydration and hydration >= self.hydration_target:
            self.in_hydration = False

        if self.in_hydration:
            return "SEEK_WATER"

        # 3. Very high uncertainty -> ASK_HELP.
        if uncertainty >= self.high_threshold:
            return "ASK_HELP"

        # 4. Moderate uncertainty -> CAUTIOUS.
        if uncertainty >= self.low_threshold:
            return "CAUTIOUS"

        # 5. Healthy, hydrated, and confident -> NORMAL.
        return "NORMAL"

    @staticmethod
    def ensemble_uncertainty(q_values_list):
        """Mean standard deviation across action Q-values from the 5 ensemble networks."""
        values = np.asarray(q_values_list, dtype=float)
        if values.ndim != 2:
            raise ValueError("Expected shape: number_of_networks x number_of_actions")
        return float(values.std(axis=0).mean())

    @staticmethod
    def find_safe_path(start, target, grid_size=6, walls=None, lava=None):
        """Find the shortest safe path using Breadth-First Search (BFS), avoiding walls and lava.

        Returns a list of (row, col) coordinates from start to target (inclusive),
        or None if no safe path exists.
        """
        walls = set(walls) if walls is not None else set()
        lava = set(lava) if lava is not None else set()
        blocked = walls | lava

        if start == target:
            return [start]

        # Target itself is unreachable if it is blocked by a wall or lava.
        if target in blocked:
            return None

        queue = deque([(start, [start])])
        visited = {start}

        while queue:
            (r, c), path = queue.popleft()
            for action_id in range(4):  # UP, DOWN, LEFT, RIGHT
                dr, dc = DELTAS[action_id]
                nr, nc = r + dr, c + dc
                nxt = (nr, nc)
                if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                    continue
                if nxt in blocked or nxt in visited:
                    continue
                new_path = path + [nxt]
                if nxt == target:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))

        return None

    @classmethod
    def bfs_next_action(cls, current_pos, target_pos, grid_size=6, walls=None, lava=None):
        """Return the first safe action along the BFS shortest path, or WAIT if unreachable."""
        walls = set(walls) if walls is not None else set()
        lava = set(lava) if lava is not None else set()

        if current_pos == target_pos:
            return 4  # WAIT at destination

        path = cls.find_safe_path(
            current_pos, target_pos, grid_size=grid_size, walls=walls, lava=lava
        )
        if path is not None and len(path) >= 2:
            dr = path[1][0] - current_pos[0]
            dc = path[1][1] - current_pos[1]
            for action_id in range(4):
                if DELTAS[action_id] == (dr, dc):
                    return action_id

        # No safe path exists: if currently standing on lava, try to step onto any safe neighbor.
        if current_pos in lava:
            for action_id in range(4):
                dr, dc = DELTAS[action_id]
                nr, nc = current_pos[0] + dr, current_pos[1] + dc
                if (
                    0 <= nr < grid_size
                    and 0 <= nc < grid_size
                    and (nr, nc) not in walls
                    and (nr, nc) not in lava
                ):
                    return action_id

        return 4  # Safe pause when no safe route exists

    @staticmethod
    def _next_position(pos, action, grid_size=6, walls=None):
        """Predict the resulting position of taking an action, accounting for walls/bounds."""
        walls = set(walls) if walls is not None else set()
        dr, dc = DELTAS[int(action)]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) not in walls:
            return (nr, nc), True
        return pos, False

    @staticmethod
    def _adjacent_lava_count(pos, grid_size=6, lava=None):
        """Count how many neighboring tiles around pos contain lava."""
        lava = set(lava) if lava is not None else set()
        count = 0
        for dr, dc in DELTAS[:4]:
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) in lava:
                count += 1
        return count

    def choose_cautious_action(
        self,
        proposed_action,
        current_pos,
        grid_size=6,
        walls=None,
        lava=None,
        uncertainty_info=None,
    ):
        """Select a conservative action that avoids lava, walls, and high-uncertainty moves."""
        walls = set(walls) if walls is not None else set()
        lava = set(lava) if lava is not None else set()

        safe_actions = []
        for a in range(5):
            nxt, moved = self._next_position(current_pos, a, grid_size=grid_size, walls=walls)
            # Never intentionally step into lava.
            if nxt in lava:
                continue
            # Ignore movement actions that bump directly into a wall or boundary.
            if a != 4 and not moved:
                continue
            safe_actions.append((a, nxt))

        if not safe_actions:
            return 4  # No non-lava move available; pause safely.

        # If ensemble Q-values are available, score safe actions using Lower Confidence Bound
        # minus a small penalty for standing adjacent to lava.
        if uncertainty_info is not None and "mean_q" in uncertainty_info and "action_stds" in uncertainty_info:
            mean_q = np.asarray(uncertainty_info["mean_q"], dtype=float)
            action_stds = np.asarray(uncertainty_info["action_stds"], dtype=float)
            best_action = safe_actions[0][0]
            best_score = -float("inf")
            for a, nxt in safe_actions:
                lava_risk = 0.5 * self._adjacent_lava_count(nxt, grid_size=grid_size, lava=lava)
                wait_penalty = 0.15 if a == 4 else 0.0
                score = float(mean_q[a] - self.risk_penalty * action_stds[a] - lava_risk - wait_penalty)
                if score > best_score:
                    best_score = score
                    best_action = a
            return int(best_action)

        # Fallback when Q-values are not supplied: keep proposed_action if safe, else pick safest move.
        safe_ids = {a for a, _ in safe_actions}
        if int(proposed_action) in safe_ids:
            return int(proposed_action)

        # Prefer a non-WAIT move with fewest adjacent lava tiles.
        safe_actions.sort(
            key=lambda item: (
                item[0] == 4,
                self._adjacent_lava_count(item[1], grid_size=grid_size, lava=lava),
            )
        )
        return int(safe_actions[0][0])

    def override_action(
        self,
        mode,
        action,
        current_pos,
        rest_pos,
        water_pos,
        grid_size=6,
        walls=None,
        lava=None,
        uncertainty_info=None,
        human_action=None,
    ):
        """Enforce safety rules for the active mode.

        Action IDs: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=WAIT.
        """
        if mode == "RECOVERY":
            if current_pos == rest_pos:
                return 4  # Wait on the bed to heal health.
            return self.bfs_next_action(
                current_pos, rest_pos, grid_size=grid_size, walls=walls, lava=lava
            )

        if mode == "SEEK_WATER":
            if current_pos == water_pos:
                return 4  # Stay at water station until hydration recovers.
            return self.bfs_next_action(
                current_pos, water_pos, grid_size=grid_size, walls=walls, lava=lava
            )

        if mode == "ASK_HELP":
            # Allow the human's chosen action instead of forcing WAIT.
            if human_action is not None:
                return int(human_action)
            return 4  # Pause and request human help when no manual action is given yet.

        if mode == "CAUTIOUS":
            return self.choose_cautious_action(
                proposed_action=action,
                current_pos=current_pos,
                grid_size=grid_size,
                walls=walls,
                lava=lava,
                uncertainty_info=uncertainty_info,
            )

        return int(action)

    def decide(
        self,
        env,
        ensemble_agent=None,
        proposed_action=None,
        human_action=None,
        uncertainty_info=None,
        epsilon=0.0,
    ):
        """Full governance decision pipeline connected to the GridWorld and 5-network ensemble."""
        state = env.get_state()

        if uncertainty_info is None and ensemble_agent is not None:
            proposed_action, uncertainty_info = ensemble_agent.choose_action(
                state, epsilon=epsilon, return_details=True
            )

        if uncertainty_info is not None:
            uncertainty = self.ensemble_uncertainty(uncertainty_info["q_values"])
            if proposed_action is None:
                proposed_action = int(np.argmax(uncertainty_info["mean_q"]))
            disagree = bool(uncertainty_info.get("disagree", False))
        else:
            uncertainty = 0.0
            if proposed_action is None:
                proposed_action = 4
            disagree = False

        active_mode = self.mode(state.health, state.hydration, uncertainty)

        planned_path = None
        if active_mode == "RECOVERY":
            planned_path = self.find_safe_path(
                env.pos, env.rest, grid_size=env.size, walls=env.walls, lava=env.lava
            )
        elif active_mode == "SEEK_WATER":
            planned_path = self.find_safe_path(
                env.pos, env.water, grid_size=env.size, walls=env.walls, lava=env.lava
            )

        final_action = self.override_action(
            mode=active_mode,
            action=proposed_action,
            current_pos=env.pos,
            rest_pos=env.rest,
            water_pos=env.water,
            grid_size=env.size,
            walls=env.walls,
            lava=env.lava,
            uncertainty_info=uncertainty_info,
            human_action=human_action,
        )

        needs_human_help = active_mode == "ASK_HELP" and human_action is None

        if active_mode == "RECOVERY":
            if env.pos == env.rest:
                reason = "RECOVERY: waiting at rest tile to restore health"
            elif planned_path is None:
                reason = "RECOVERY: no safe path to rest tile; holding safe position"
            else:
                reason = "RECOVERY: navigating safely to rest tile via BFS"
        elif active_mode == "SEEK_WATER":
            if env.pos == env.water:
                reason = "SEEK_WATER: restoring hydration at water station"
            elif planned_path is None:
                reason = "SEEK_WATER: no safe path to water station; holding safe position"
            else:
                reason = "SEEK_WATER: navigating safely to water station via BFS"
        elif active_mode == "ASK_HELP":
            if human_action is not None:
                reason = "ASK_HELP: executing human-selected action"
            else:
                reason = "ASK_HELP: high uncertainty — paused for human guidance"
        elif active_mode == "CAUTIOUS":
            reason = "CAUTIOUS: moderate uncertainty — selecting low-risk, lava-avoiding action"
        else:
            reason = "NORMAL: following ensemble's best predicted action"

        return {
            "mode": active_mode,
            "proposed_action": int(proposed_action),
            "action": int(final_action),
            "overridden": int(final_action) != int(proposed_action),
            "needs_human_help": needs_human_help,
            "uncertainty": float(uncertainty),
            "disagree": disagree,
            "reason": reason,
            "path": planned_path,
        }
