"""DQN model, target network, experience replay, and 5-network uncertainty ensemble."""
from collections import deque
import random
import numpy as np
import torch
from torch import nn

from environment import State, encode_state


def _prepare_state(state, grid_size=6):
    """Accept either a State object (encoded via environment.encode_state) or a numeric vector."""
    if isinstance(state, State):
        return np.asarray(encode_state(state, size=grid_size), dtype=np.float32)
    return np.asarray(state, dtype=np.float32)


def _prepare_batch_states(states, grid_size=6):
    """Convert a batch of State objects or numeric vectors into a 2D float32 numpy array."""
    return np.asarray([_prepare_state(s, grid_size=grid_size) for s in states], dtype=np.float32)


class QNetwork(nn.Module):
    """Feedforward neural network: 4 inputs -> 64 ReLU -> 64 ReLU -> 5 Q-values."""

    def __init__(self, input_size=4, action_size=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Stores past (state, action, reward, next_state, done) transitions for experience replay."""

    def __init__(self, capacity=10000, seed=None):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, int(action), float(reward), next_state, float(done)))

    def sample(self, batch_size):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """Single Deep Q-Network agent with target network, experience replay, and save/load."""

    def __init__(
        self,
        input_size=4,
        action_size=5,
        lr=0.001,
        gamma=0.95,
        buffer_size=10000,
        target_update_freq=50,
        grid_size=6,
        seed=None,
    ):
        self.input_size = input_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.grid_size = grid_size
        self.train_steps = 0
        self.rng = random.Random(seed)

        if seed is not None:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                self.model = QNetwork(input_size, action_size)
                self.target_model = QNetwork(input_size, action_size)
        else:
            self.model = QNetwork(input_size, action_size)
            self.target_model = QNetwork(input_size, action_size)

        self.sync_target_network()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(capacity=buffer_size, seed=seed)

    def sync_target_network(self):
        """Copy weights from the online Q-network to the target Q-network."""
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

    def predict_q_values(self, state):
        """Return Q-values for all 5 actions as a 1D numpy array."""
        vec = _prepare_state(state, grid_size=self.grid_size)
        x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        self.model.eval()
        with torch.no_grad():
            q_vals = self.model(x).squeeze(0).cpu().numpy()
        return q_vals

    def choose_action(self, state, epsilon=0.1):
        """Choose an action using epsilon-greedy exploration."""
        if self.rng.random() < epsilon:
            return self.rng.randrange(self.action_size)
        q_vals = self.predict_q_values(state)
        return int(np.argmax(q_vals))

    def remember(self, state, action, reward, next_state, done):
        """Store a single transition in the experience replay buffer."""
        s = _prepare_state(state, grid_size=self.grid_size)
        ns = _prepare_state(next_state, grid_size=self.grid_size)
        self.memory.push(s, action, reward, ns, done)

    def train_batch(self, states, actions, rewards, next_states, dones, gamma=None):
        """Update the online Q-network on a mini-batch using the target network for stability."""
        discount = self.gamma if gamma is None else gamma

        states_t = torch.tensor(
            _prepare_batch_states(states, grid_size=self.grid_size), dtype=torch.float32
        )
        actions_t = torch.tensor(actions, dtype=torch.long)
        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        next_states_t = torch.tensor(
            _prepare_batch_states(next_states, grid_size=self.grid_size), dtype=torch.float32
        )
        dones_t = torch.tensor(dones, dtype=torch.float32)

        self.model.train()
        q_values = self.model(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_model(next_states_t).max(dim=1).values
            targets = rewards_t + discount * next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.sync_target_network()

        return float(loss.item())

    def train_step(self, batch_size=64, gamma=None):
        """Sample a mini-batch from experience replay and perform one gradient update."""
        if len(self.memory) < batch_size:
            return None
        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)
        return self.train_batch(states, actions, rewards, next_states, dones, gamma=gamma)

    def save(self, path, training_info=None):
        """Save online weights, target network weights, optimizer state, and training metadata."""
        checkpoint = {
            "type": "single_dqn",
            "input_size": self.input_size,
            "action_size": self.action_size,
            "lr": self.lr,
            "gamma": self.gamma,
            "target_update_freq": self.target_update_freq,
            "grid_size": self.grid_size,
            "train_steps": self.train_steps,
            "model_state_dict": self.model.state_dict(),
            "target_model_state_dict": self.target_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "training_info": training_info or {},
        }
        torch.save(checkpoint, path)

    def load(self, path):
        """Load saved weights and target network parameters into this agent."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            if "target_model_state_dict" in checkpoint:
                self.target_model.load_state_dict(checkpoint["target_model_state_dict"])
            else:
                self.sync_target_network()
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.train_steps = int(checkpoint.get("train_steps", 0))
            self.model.eval()
            self.target_model.eval()
            return checkpoint.get("training_info", {})
        # Backward-compatible fallback if a raw state_dict was saved directly.
        self.model.load_state_dict(checkpoint)
        self.sync_target_network()
        self.model.eval()
        return {}


class EnsembleDQNAgent:
    """Ensemble of 5 independent DQN networks for uncertainty-aware decision making."""

    def __init__(
        self,
        num_networks=5,
        input_size=4,
        action_size=5,
        lr=0.001,
        gamma=0.95,
        buffer_size=10000,
        target_update_freq=50,
        bootstrap_prob=0.8,
        grid_size=6,
        seed=42,
    ):
        self.num_networks = num_networks
        self.input_size = input_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma
        self.buffer_size = buffer_size
        self.target_update_freq = target_update_freq
        self.bootstrap_prob = bootstrap_prob
        self.grid_size = grid_size
        self.rng = random.Random(seed)

        # Create five separately initialized, independent DQN agents.
        self.agents = [
            DQNAgent(
                input_size=input_size,
                action_size=action_size,
                lr=lr,
                gamma=gamma,
                buffer_size=buffer_size,
                target_update_freq=target_update_freq,
                grid_size=grid_size,
                seed=None if seed is None else seed + i * 101,
            )
            for i in range(num_networks)
        ]

    def sync_target_networks(self):
        """Synchronize the target network of every agent in the ensemble."""
        for agent in self.agents:
            agent.sync_target_network()

    def predict_all_q_values(self, state):
        """Collect Q-value predictions from all networks (shape: num_networks x action_size)."""
        q_list = [agent.predict_q_values(state) for agent in self.agents]
        return np.asarray(q_list, dtype=np.float32)

    def estimate_uncertainty(self, state):
        """Compute ensemble uncertainty (mean std across actions) and action disagreement."""
        q_values = self.predict_all_q_values(state)
        mean_q = q_values.mean(axis=0)
        action_stds = q_values.std(axis=0)
        uncertainty = float(action_stds.mean())
        best_actions = [int(a) for a in q_values.argmax(axis=1)]
        disagree = len(set(best_actions)) > 1
        return {
            "q_values": q_values,
            "mean_q": mean_q,
            "action_stds": action_stds,
            "uncertainty": uncertainty,
            "best_actions": best_actions,
            "disagree": disagree,
        }

    def choose_action(self, state, epsilon=0.0, return_details=False):
        """Select action via epsilon-greedy over mean ensemble Q-values."""
        details = self.estimate_uncertainty(state)
        if self.rng.random() < epsilon:
            action = self.rng.randrange(self.action_size)
        else:
            action = int(np.argmax(details["mean_q"]))
        if return_details:
            return action, details
        return action

    def choose_cautious_action(self, state, risk_penalty=1.0):
        """Choose a conservative action using Lower Confidence Bound (mean_Q - penalty * std_Q)."""
        details = self.estimate_uncertainty(state)
        cautious_scores = details["mean_q"] - risk_penalty * details["action_stds"]
        return int(np.argmax(cautious_scores))

    def remember(self, state, action, reward, next_state, done):
        """Store experience into each network's buffer using bootstrapped masks for diversity."""
        assigned_any = False
        for agent in self.agents:
            if self.rng.random() < self.bootstrap_prob:
                agent.remember(state, action, reward, next_state, done)
                assigned_any = True
        if not assigned_any:
            chosen = self.rng.choice(self.agents)
            chosen.remember(state, action, reward, next_state, done)

    def train_step(self, batch_size=64, gamma=None):
        """Train each of the five networks independently on its own sampled mini-batch."""
        losses = []
        for agent in self.agents:
            loss = agent.train_step(batch_size=batch_size, gamma=gamma)
            if loss is not None:
                losses.append(loss)
        if not losses:
            return None
        return float(np.mean(losses))

    def train_batch(self, states, actions, rewards, next_states, dones, gamma=None):
        """Train every network on a provided batch (compatible with single-agent training loops)."""
        losses = [
            agent.train_batch(states, actions, rewards, next_states, dones, gamma=gamma)
            for agent in self.agents
        ]
        return float(np.mean(losses))

    def save(self, path, training_info=None):
        """Save all five networks, their target networks, optimizers, and training metadata."""
        checkpoint = {
            "type": "ensemble_dqn",
            "num_networks": self.num_networks,
            "input_size": self.input_size,
            "action_size": self.action_size,
            "lr": self.lr,
            "gamma": self.gamma,
            "buffer_size": self.buffer_size,
            "target_update_freq": self.target_update_freq,
            "bootstrap_prob": self.bootstrap_prob,
            "grid_size": self.grid_size,
            "networks": [
                {
                    "model_state_dict": agent.model.state_dict(),
                    "target_model_state_dict": agent.target_model.state_dict(),
                    "optimizer_state_dict": agent.optimizer.state_dict(),
                    "train_steps": agent.train_steps,
                }
                for agent in self.agents
            ],
            "training_info": training_info or {},
        }
        torch.save(checkpoint, path)

    def load(self, path):
        """Load saved parameters for all five networks and their target networks."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        saved_networks = checkpoint.get("networks", [])
        if len(saved_networks) != self.num_networks:
            raise ValueError(
                f"Checkpoint has {len(saved_networks)} networks, expected {self.num_networks}."
            )
        for agent, net_data in zip(self.agents, saved_networks):
            agent.model.load_state_dict(net_data["model_state_dict"])
            agent.target_model.load_state_dict(net_data["target_model_state_dict"])
            if "optimizer_state_dict" in net_data:
                agent.optimizer.load_state_dict(net_data["optimizer_state_dict"])
            agent.train_steps = int(net_data.get("train_steps", 0))
            agent.model.eval()
            agent.target_model.eval()
        return checkpoint.get("training_info", {})

    @classmethod
    def from_checkpoint(cls, path):
        """Construct an EnsembleDQNAgent directly from a saved checkpoint file."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        ensemble = cls(
            num_networks=checkpoint.get("num_networks", 5),
            input_size=checkpoint.get("input_size", 4),
            action_size=checkpoint.get("action_size", 5),
            lr=checkpoint.get("lr", 0.001),
            gamma=checkpoint.get("gamma", 0.95),
            buffer_size=checkpoint.get("buffer_size", 10000),
            target_update_freq=checkpoint.get("target_update_freq", 50),
            bootstrap_prob=checkpoint.get("bootstrap_prob", 0.8),
            grid_size=checkpoint.get("grid_size", 6),
        )
        training_info = ensemble.load(path)
        return ensemble, training_info
