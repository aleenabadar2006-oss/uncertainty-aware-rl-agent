"""GridWorld environment with external hazards and internal robot factors."""
from dataclasses import dataclass
import random

# Actions: up, down, left, right, wait
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT"]
DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]

@dataclass
class State:
    row: int
    col: int
    health: float
    hydration: float


def encode_state(state: State, size: int = 6) -> list[float]:
    """Convert a State object into a normalized 4-value input vector for the ANN."""
    denom = max(1, size - 1)
    return [
        state.row / denom,
        state.col / denom,
        state.health / 100.0,
        state.hydration / 100.0,
    ]


class GridWorld:
    """Small grid game. Health/hydration are simulated robot condition values."""
    def __init__(self, size=6, max_steps=100, seed=7):
        self.size = size
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.rest = (0, size - 1)       # designated recovery/rest position
        self.water = (size - 1, 0)      # primary water station
        self.waters = {self.water}      # supports one or more water stations
        self.walls = {(1, 1), (2, 1), (3, 3)}
        self.lava = {(1, 4), (2, 4), (4, 2)}
        self.reset()

    def reset(self, start_health=None, start_hydration=None,
              start_pos=None, randomize_condition=False):
        """Reset the environment, optionally with custom or randomized starting conditions."""
        if start_pos is not None:
            r, c = start_pos
            if not (0 <= r < self.size and 0 <= c < self.size) or (r, c) in self.walls:
                raise ValueError(f"Invalid start_pos: {start_pos}")
            self.pos = (r, c)
        else:
            self.pos = self.start

        if start_health is not None:
            self.health = float(max(0.0, min(100.0, start_health)))
        elif randomize_condition:
            self.health = round(self.rng.uniform(30.0, 100.0), 1)
        else:
            self.health = 100.0

        if start_hydration is not None:
            self.hydration = float(max(0.0, min(100.0, start_hydration)))
        elif randomize_condition:
            self.hydration = round(self.rng.uniform(25.0, 100.0), 1)
        else:
            self.hydration = 100.0

        self.steps = 0
        self.done = False
        return self.get_state()

    def get_state(self):
        return State(self.pos[0], self.pos[1], self.health, self.hydration)

    def encode_state(self, state=None):
        """Encode the given State (or current state) as a normalized ANN input vector."""
        target = self.get_state() if state is None else state
        return encode_state(target, self.size)

    def state_vector(self, state=None):
        """Normalized ANN input: row, col, health, hydration."""
        return self.encode_state(state)

    def step(self, action):
        if self.done:
            return self.get_state(), 0.0, True, {"event": "episode already finished"}

        self.steps += 1
        reward = -0.1
        event = "move"

        dr, dc = DELTAS[int(action)]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc

        # Walls and boundary block movement.
        if (0 <= nr < self.size and 0 <= nc < self.size
                and (nr, nc) not in self.walls):
            self.pos = (nr, nc)
        else:
            event = "blocked"

        # Internal factors slowly decline each turn.
        self.hydration = max(0.0, self.hydration - 1.5)
        self.health = max(0.0, self.health - 0.25)

        if self.pos in self.lava:
            self.health = max(0.0, self.health - 20.0)
            reward -= 8.0
            event = "lava damage"

        # Water station restores hydration. Only award a small bonus when hydration was actually low
        # so the agent cannot farm infinite reward by standing on the water tile.
        if self.pos == self.water or self.pos in self.waters:
            prev_hydration = self.hydration
            self.hydration = min(100.0, self.hydration + 35.0)
            if prev_hydration < 60.0:
                reward += 0.5
                event = "water station: hydration restored"
            else:
                event = "water station: already hydrated"

        # Recovery/rest tile restores health if agent chooses WAIT there.
        # Only award a small bonus when health was actually low to prevent reward hacking.
        if self.pos == self.rest and int(action) == 4:
            prev_health = self.health
            self.health = min(100.0, self.health + 25.0)
            if prev_health < 70.0:
                reward += 0.5
                event = "recovery: resting and healing"
            else:
                event = "recovery: resting (health already high)"

        if self.pos == self.goal:
            reward += 10.0
            self.done = True
            event = "goal reached"
        elif self.health <= 0 or self.hydration <= 0:
            reward -= 10.0
            self.done = True
            event = "robot condition depleted"
        elif self.steps >= self.max_steps:
            self.done = True
            event = "step limit"

        return self.get_state(), reward, self.done, {"event": event}
