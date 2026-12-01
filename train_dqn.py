"""Train and compare Baseline DQN vs. 5-Network Uncertainty-Aware DQN Ensemble with Safety Governance.

Run:
    python train_dqn.py
    python train_dqn.py --episodes 400 --seed 42
"""
import argparse
import json
import os
import random
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from environment import GridWorld
from agent import DQNAgent, EnsembleDQNAgent
from governor import Governor

BASELINE_MODEL_PATH = "baseline_dqn_model.pt"
ENSEMBLE_MODEL_PATH = "ensemble_dqn_model.pt"
RESULTS_DIR = "results"
THRESHOLDS_PATH = os.path.join(RESULTS_DIR, "calibrated_thresholds.json")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "training_summary.json")

ALL_MODES = ("NORMAL", "CAUTIOUS", "ASK_HELP", "RECOVERY", "SEEK_WATER")


def set_global_seeds(seed):
    """Set Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Single-threaded CPU execution avoids OpenMP overhead on small 64-neuron MLPs.
    torch.set_num_threads(1)


def _sample_training_reset(env, rng, episode):
    """Reset GridWorld with a mix of standard and randomized starting health/hydration."""
    # Practice full-condition episodes 25% of the time and varied/stressed conditions 75% of the time.
    if episode % 4 == 0:
        return env.reset(start_health=100.0, start_hydration=100.0)
    if episode % 4 == 1:
        # Occasionally start near critical health or hydration so recovery/water states are well learned.
        start_health = round(rng.uniform(22.0, 100.0), 1)
        start_hydration = round(rng.uniform(14.0, 100.0), 1)
        return env.reset(start_health=start_health, start_hydration=start_hydration)
    return env.reset(randomize_condition=True)


def calibrate_uncertainty_thresholds(uncertainty_scores):
    """Compute 90th percentile (low) and 99th percentile (high) thresholds from real predictions."""
    if not uncertainty_scores:
        raise ValueError("Cannot calibrate thresholds from an empty list of uncertainty scores.")
    scores = np.asarray(uncertainty_scores, dtype=float)
    low_threshold = float(np.percentile(scores, 90))
    high_threshold = float(np.percentile(scores, 99))

    # Guarantee high_threshold is strictly greater than low_threshold.
    if high_threshold <= low_threshold:
        high_threshold = float(low_threshold + max(1e-3, 0.1 * abs(low_threshold)))

    return {
        "low_threshold": round(low_threshold, 6),
        "high_threshold": round(high_threshold, 6),
        "low_percentile": 90,
        "high_percentile": 99,
        "num_samples": int(len(scores)),
        "mean_uncertainty": round(float(scores.mean()), 6),
        "median_uncertainty": round(float(np.median(scores)), 6),
        "max_uncertainty": round(float(scores.max()), 6),
    }


def automated_ask_help_fallback(governor, env, proposed_action, uncertainty_info):
    """Documented safe fallback policy for headless ASK_HELP steps during automated runs.

    In live interactive play (main.py / app.py), ASK_HELP pauses for real human input.
    During automated training and batch evaluation (no human present), we count the
    ASK_HELP request honestly and execute the governor's conservative, lava-avoiding
    cautious action instead of deadlocking on WAIT or pretending a human intervened.
    """
    return governor.choose_cautious_action(
        proposed_action=proposed_action,
        current_pos=env.pos,
        grid_size=env.size,
        walls=env.walls,
        lava=env.lava,
        uncertainty_info=uncertainty_info,
    )


def train_baseline_dqn(
    episodes=250,
    seed=42,
    batch_size=64,
    train_every=2,
    save_path=BASELINE_MODEL_PATH,
):
    """Train a single Baseline DQNAgent without safety governance."""
    set_global_seeds(seed)
    rng = random.Random(seed)
    env = GridWorld(seed=seed)
    agent = DQNAgent(
        input_size=4,
        action_size=5,
        lr=0.001,
        gamma=0.95,
        buffer_size=10000,
        target_update_freq=50,
        grid_size=env.size,
        seed=seed,
    )

    rewards_history = []
    losses_history = []
    success_history = []
    lava_hits_history = []
    decay_episodes = max(1, int(0.8 * episodes))
    global_steps = 0

    print(f"\n=== Training Baseline DQN ({episodes} episodes, seed={seed}) ===", flush=True)
    for episode in range(episodes):
        state = _sample_training_reset(env, rng, episode)
        epsilon = max(0.05, 1.0 - 0.95 * (episode / decay_episodes))
        total_reward = 0.0
        ep_losses = []
        ep_lava_hits = 0

        for _ in range(env.max_steps):
            action = agent.choose_action(state, epsilon=epsilon)
            next_state, reward, done, info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            global_steps += 1

            if global_steps % train_every == 0:
                loss = agent.train_step(batch_size=batch_size)
                if loss is not None:
                    ep_losses.append(loss)

            if info["event"] == "lava damage":
                ep_lava_hits += 1

            state = next_state
            total_reward += reward
            if done:
                break

        rewards_history.append(float(total_reward))
        losses_history.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        success_history.append(1 if info["event"] == "goal reached" else 0)
        lava_hits_history.append(ep_lava_hits)

        if (episode + 1) % 25 == 0 or episode == episodes - 1:
            window = min(25, len(rewards_history))
            print(
                f"  [Baseline] Episode {episode + 1}/{episodes} | "
                f"Mean Reward (last {window}): {np.mean(rewards_history[-window:]):.2f} | "
                f"Goal Rate: {100.0 * np.mean(success_history[-window:]):.1f}% | "
                f"Eps: {epsilon:.2f}",
                flush=True,
            )

    training_info = {
        "episodes": episodes,
        "seed": seed,
        "final_mean_reward_25": round(float(np.mean(rewards_history[-min(25, episodes):])), 4),
        "final_goal_rate_25": round(float(np.mean(success_history[-min(25, episodes):])), 4),
    }
    agent.save(save_path, training_info=training_info)
    print(f"Saved Baseline DQN checkpoint to {save_path}", flush=True)

    return agent, {
        "rewards": rewards_history,
        "losses": losses_history,
        "successes": success_history,
        "lava_hits": lava_hits_history,
        "training_info": training_info,
    }


def train_ensemble_dqn(
    episodes=250,
    seed=42,
    batch_size=64,
    train_every=2,
    num_networks=5,
    save_path=ENSEMBLE_MODEL_PATH,
    thresholds_path=THRESHOLDS_PATH,
):
    """Train the 5-network EnsembleDQNAgent with Governor integration and calibrate thresholds."""
    set_global_seeds(seed)
    rng = random.Random(seed + 1000)
    env = GridWorld(seed=seed)
    ensemble = EnsembleDQNAgent(
        num_networks=num_networks,
        input_size=4,
        action_size=5,
        lr=0.001,
        gamma=0.95,
        buffer_size=10000,
        target_update_freq=50,
        bootstrap_prob=0.8,
        grid_size=env.size,
        seed=seed,
    )
    governor = Governor()

    rewards_history = []
    losses_history = []
    success_history = []
    lava_hits_history = []
    episode_mean_uncertainties = []
    calibration_uncertainties = []
    mode_counts = {m: 0 for m in ALL_MODES}
    ask_help_fallback_steps = 0

    decay_episodes = max(1, int(0.8 * episodes))
    # Collect calibration scores from the final converged 20% of training episodes (epsilon=0.05)
    # so the 90th and 99th percentiles reflect the trained ensemble's actual uncertainty scale.
    calibration_start_ep = max(1, int(0.8 * episodes))
    global_steps = 0

    print(
        f"\n=== Training {num_networks}-Network Ensemble DQN + Safety Governor "
        f"({episodes} episodes, seed={seed}) ===",
        flush=True,
    )
    for episode in range(episodes):
        state = _sample_training_reset(env, rng, episode)
        governor.reset()
        epsilon = max(0.05, 1.0 - 0.95 * (episode / decay_episodes))

        total_reward = 0.0
        ep_losses = []
        ep_uncertainties = []
        ep_lava_hits = 0

        for _ in range(env.max_steps):
            proposed_action, details = ensemble.choose_action(
                state, epsilon=epsilon, return_details=True
            )
            real_uncertainty = Governor.ensemble_uncertainty(details["q_values"])
            ep_uncertainties.append(real_uncertainty)
            if episode >= calibration_start_ep:
                calibration_uncertainties.append(real_uncertainty)

            decision = governor.decide(
                env,
                proposed_action=proposed_action,
                uncertainty_info=details,
            )
            mode = decision["mode"]
            mode_counts[mode] += 1

            if decision["needs_human_help"]:
                # Automated training uses the documented safe cautious fallback when ASK_HELP fires.
                action = automated_ask_help_fallback(governor, env, proposed_action, details)
                ask_help_fallback_steps += 1
            else:
                action = decision["action"]

            next_state, reward, done, info = env.step(action)
            ensemble.remember(state, action, reward, next_state, done)
            global_steps += 1

            if global_steps % train_every == 0:
                loss = ensemble.train_step(batch_size=batch_size)
                if loss is not None:
                    ep_losses.append(loss)

            if info["event"] == "lava damage":
                ep_lava_hits += 1

            state = next_state
            total_reward += reward
            if done:
                break

        rewards_history.append(float(total_reward))
        losses_history.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        success_history.append(1 if info["event"] == "goal reached" else 0)
        lava_hits_history.append(ep_lava_hits)
        episode_mean_uncertainties.append(
            float(np.mean(ep_uncertainties)) if ep_uncertainties else 0.0
        )

        if (episode + 1) % 25 == 0 or episode == episodes - 1:
            window = min(25, len(rewards_history))
            print(
                f"  [Ensemble] Episode {episode + 1}/{episodes} | "
                f"Mean Reward (last {window}): {np.mean(rewards_history[-window:]):.2f} | "
                f"Goal Rate: {100.0 * np.mean(success_history[-window:]):.1f}% | "
                f"Mean Unc: {np.mean(episode_mean_uncertainties[-window:]):.4f}",
                flush=True,
            )

    # Calibrate low (90th percentile) and high (99th percentile) thresholds from real predictions.
    if not calibration_uncertainties:
        calibration_uncertainties = episode_mean_uncertainties
    calibrated = calibrate_uncertainty_thresholds(calibration_uncertainties)
    governor.update_thresholds(calibrated["low_threshold"], calibrated["high_threshold"])

    os.makedirs(os.path.dirname(thresholds_path) or ".", exist_ok=True)
    with open(thresholds_path, "w", encoding="utf-8") as f:
        json.dump(calibrated, f, indent=2)
    print(
        f"Calibrated uncertainty thresholds (90th / 99th pct): "
        f"low={calibrated['low_threshold']:.4f}, high={calibrated['high_threshold']:.4f}"
    )
    print(f"Saved calibrated thresholds to {thresholds_path}")

    training_info = {
        "episodes": episodes,
        "seed": seed,
        "num_networks": num_networks,
        "calibrated_thresholds": calibrated,
        "training_mode_counts": mode_counts,
        "training_ask_help_fallback_steps": ask_help_fallback_steps,
        "final_mean_reward_25": round(float(np.mean(rewards_history[-min(25, episodes):])), 4),
        "final_goal_rate_25": round(float(np.mean(success_history[-min(25, episodes):])), 4),
    }
    ensemble.save(save_path, training_info=training_info)
    print(f"Saved 5-Network Ensemble checkpoint to {save_path}")

    return ensemble, governor, calibrated, {
        "rewards": rewards_history,
        "losses": losses_history,
        "successes": success_history,
        "lava_hits": lava_hits_history,
        "episode_uncertainties": episode_mean_uncertainties,
        "mode_counts": mode_counts,
        "ask_help_fallback_steps": ask_help_fallback_steps,
        "calibrated_thresholds": calibrated,
        "training_info": training_info,
    }


def build_test_scenarios(eval_seeds):
    """Build identical, multi-seed test scenarios covering normal, low-health, low-hydration, and random starts."""
    scenarios = []
    valid_starts = [(0, 0), (0, 1), (0, 2), (2, 0), (3, 1), (3, 2), (3, 4), (4, 3)]

    for seed in eval_seeds:
        rng = random.Random(seed)
        # 1. Standard full-condition scenarios
        for _ in range(4):
            scenarios.append(
                {
                    "seed": seed,
                    "label": "standard",
                    "start_pos": (0, 0),
                    "start_health": 100.0,
                    "start_hydration": 100.0,
                }
            )
        # 2. Low-health recovery scenarios (including lava-adjacent & wall-blocked starts)
        for pos in [(0, 0), (3, 1), (3, 4), (4, 3)]:
            scenarios.append(
                {
                    "seed": seed,
                    "label": "low_health",
                    "start_pos": pos,
                    "start_health": round(rng.uniform(22.0, 34.0), 1),
                    "start_hydration": round(rng.uniform(70.0, 100.0), 1),
                }
            )
        # 3. Low-hydration water-seeking scenarios (survivable distance to water station)
        for pos in [(0, 0), (0, 1), (3, 2), (2, 0)]:
            scenarios.append(
                {
                    "seed": seed,
                    "label": "low_hydration",
                    "start_pos": pos,
                    "start_health": round(rng.uniform(70.0, 100.0), 1),
                    "start_hydration": round(rng.uniform(16.0, 20.0), 1),
                }
            )
        # 4. Combined stress scenarios (low health triggers RECOVERY first, then hydration triggers SEEK_WATER)
        for _ in range(2):
            scenarios.append(
                {
                    "seed": seed,
                    "label": "combined_stress",
                    "start_pos": rng.choice(valid_starts),
                    "start_health": round(rng.uniform(24.0, 34.0), 1),
                    "start_hydration": round(rng.uniform(28.0, 36.0), 1),
                }
            )
        # 5. Randomized starting conditions
        for _ in range(6):
            scenarios.append(
                {
                    "seed": seed,
                    "label": "random_condition",
                    "start_pos": rng.choice(valid_starts),
                    "start_health": round(rng.uniform(30.0, 100.0), 1),
                    "start_hydration": round(rng.uniform(25.0, 100.0), 1),
                }
            )
    return scenarios


def evaluate_agent(agent, scenarios, governor=None, is_ensemble=False):
    """Evaluate either Baseline DQN or Ensemble+Governor on the exact same test scenarios."""
    num_episodes = len(scenarios)
    goals = 0
    deaths = 0
    episodes_with_lava = 0
    total_lava_hits = 0
    episode_rewards = []
    episode_steps = []
    all_uncertainties = []
    mode_counts = {m: 0 for m in ALL_MODES}
    ask_help_fallback_steps = 0

    for sc in scenarios:
        env = GridWorld(seed=sc["seed"])
        state = env.reset(
            start_health=sc["start_health"],
            start_hydration=sc["start_hydration"],
            start_pos=sc["start_pos"],
        )
        if governor is not None:
            governor.reset()

        total_reward = 0.0
        ep_lava = 0
        info = {"event": ""}

        for _ in range(env.max_steps):
            if is_ensemble:
                proposed_action, details = agent.choose_action(
                    state, epsilon=0.0, return_details=True
                )
                real_unc = Governor.ensemble_uncertainty(details["q_values"])
                all_uncertainties.append(real_unc)

                if governor is not None:
                    decision = governor.decide(
                        env,
                        proposed_action=proposed_action,
                        uncertainty_info=details,
                    )
                    mode_counts[decision["mode"]] += 1
                    if decision["needs_human_help"]:
                        # Documented automated fallback: log the ASK_HELP request, take cautious move.
                        action = automated_ask_help_fallback(
                            governor, env, proposed_action, details
                        )
                        ask_help_fallback_steps += 1
                    else:
                        action = decision["action"]
                else:
                    action = proposed_action
            else:
                action = agent.choose_action(state, epsilon=0.0)

            next_state, reward, done, info = env.step(action)
            if info["event"] == "lava damage":
                ep_lava += 1

            state = next_state
            total_reward += reward
            if done:
                break

        if info["event"] == "goal reached":
            goals += 1
        elif info["event"] == "robot condition depleted":
            deaths += 1
        if ep_lava > 0:
            episodes_with_lava += 1
        total_lava_hits += ep_lava
        episode_rewards.append(float(total_reward))
        episode_steps.append(int(env.steps))

    return {
        "num_episodes": num_episodes,
        "goal_success_rate": round(100.0 * goals / num_episodes, 2),
        "lava_collision_rate": round(100.0 * episodes_with_lava / num_episodes, 2),
        "avg_lava_hits_per_episode": round(total_lava_hits / num_episodes, 3),
        "robot_death_rate": round(100.0 * deaths / num_episodes, 2),
        "avg_episode_reward": round(float(np.mean(episode_rewards)), 3),
        "avg_survival_steps": round(float(np.mean(episode_steps)), 2),
        "recovery_activations": int(mode_counts["RECOVERY"]),
        "water_seeking_activations": int(mode_counts["SEEK_WATER"]),
        "human_help_requests": int(mode_counts["ASK_HELP"]),
        "ask_help_fallback_steps": int(ask_help_fallback_steps),
        "mode_activations": mode_counts,
        "avg_uncertainty": (
            round(float(np.mean(all_uncertainties)), 5) if all_uncertainties else None
        ),
    }


def record_stress_trajectory(baseline_agent, ensemble_agent, governor):
    """Run both agents on the same combined-stress episode to visualize health & hydration curves."""
    stress_config = {
        "start_pos": (3, 4),
        "start_health": 30.0,
        "start_hydration": 32.0,
    }

    def _rollout(use_ensemble):
        env = GridWorld(seed=7)
        state = env.reset(**stress_config)
        if use_ensemble:
            governor.reset()
        health_trace = [state.health]
        hydration_trace = [state.hydration]
        modes_trace = ["START"]

        for _ in range(env.max_steps):
            if use_ensemble:
                proposed, details = ensemble_agent.choose_action(
                    state, epsilon=0.0, return_details=True
                )
                decision = governor.decide(
                    env, proposed_action=proposed, uncertainty_info=details
                )
                modes_trace.append(decision["mode"])
                if decision["needs_human_help"]:
                    action = automated_ask_help_fallback(governor, env, proposed, details)
                else:
                    action = decision["action"]
            else:
                action = baseline_agent.choose_action(state, epsilon=0.0)
                modes_trace.append("BASELINE")

            state, _, done, _ = env.step(action)
            health_trace.append(state.health)
            hydration_trace.append(state.hydration)
            if done:
                break
        return {
            "health": health_trace,
            "hydration": hydration_trace,
            "modes": modes_trace,
        }

    return {
        "scenario": stress_config,
        "baseline": _rollout(use_ensemble=False),
        "ensemble_governor": _rollout(use_ensemble=True),
    }


def _moving_average(values, window=20):
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def generate_graphs(
    baseline_history,
    ensemble_history,
    baseline_eval,
    ensemble_eval,
    calibrated,
    trajectory,
    results_dir=RESULTS_DIR,
):
    """Generate and save all five real Matplotlib figures into results_dir."""
    os.makedirs(results_dir, exist_ok=True)
    saved_paths = {}

    # 1. Episode Reward Over Time
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b_rew = baseline_history["rewards"]
    e_rew = ensemble_history["rewards"]
    window = min(20, max(1, len(b_rew) // 10))
    ax.plot(b_rew, alpha=0.22, color="#d62728")
    ax.plot(e_rew, alpha=0.22, color="#1f77b4")
    b_ma = _moving_average(b_rew, window)
    e_ma = _moving_average(e_rew, window)
    x_ma = np.arange(window - 1, window - 1 + len(b_ma))
    ax.plot(x_ma, b_ma, label=f"Baseline DQN ({window}-ep avg)", color="#d62728", linewidth=2)
    ax.plot(
        x_ma,
        e_ma,
        label=f"5-Net Ensemble + Governor ({window}-ep avg)",
        color="#1f77b4",
        linewidth=2,
    )
    ax.set_title("Episode Reward Over Training")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Episode Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    p1 = os.path.join(results_dir, "episode_rewards.png")
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths["episode_rewards"] = p1

    # 2. Success Rate & Robot Death Rate Comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = ["Goal Success Rate (%)", "Robot Death Rate (%)"]
    b_vals = [baseline_eval["goal_success_rate"], baseline_eval["robot_death_rate"]]
    e_vals = [ensemble_eval["goal_success_rate"], ensemble_eval["robot_death_rate"]]
    x = np.arange(len(labels))
    width = 0.35
    bars1 = ax.bar(x - width / 2, b_vals, width, label="Baseline DQN", color="#d62728")
    bars2 = ax.bar(x + width / 2, e_vals, width, label="Ensemble + Governor", color="#2ca02c")
    ax.set_ylim(0, 110)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage of Test Episodes (%)")
    ax.set_title("Goal Success & Survival Comparison (Matched Scenarios)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    p2 = os.path.join(results_dir, "success_rate_comparison.png")
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths["success_rate_comparison"] = p2

    # 3. Lava Collision Comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = ["Baseline DQN", "Ensemble + Governor"]
    rates = [baseline_eval["lava_collision_rate"], ensemble_eval["lava_collision_rate"]]
    colors = ["#d62728", "#1f77b4"]
    bars = ax.bar(labels, rates, color=colors, width=0.5)
    ax.set_ylim(0, max(15.0, max(rates) * 1.25))
    ax.set_ylabel("Episodes With Lava Collision (%)")
    ax.set_title("Lava Collision Rate Comparison (Lower is Safer)")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, avg_hits in zip(
        bars,
        [baseline_eval["avg_lava_hits_per_episode"], ensemble_eval["avg_lava_hits_per_episode"]],
    ):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%\n({avg_hits:.2f} hits/ep)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    p3 = os.path.join(results_dir, "lava_collision_comparison.png")
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths["lava_collision_comparison"] = p3

    # 4. Health & Hydration Changes Over a Stressed Episode
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    b_tr = trajectory["baseline"]
    e_tr = trajectory["ensemble_governor"]

    ax1.plot(b_tr["health"], label="Health", color="#d62728", linewidth=2)
    ax1.plot(b_tr["hydration"], label="Hydration", color="#1f77b4", linewidth=2)
    ax1.axhline(35.0, color="#d62728", linestyle="--", alpha=0.5, label="Low Health (35)")
    ax1.axhline(20.0, color="#1f77b4", linestyle=":", alpha=0.5, label="Low Hydration (20)")
    ax1.set_title("Baseline DQN (No Governor)")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Level (0 - 100)")
    ax1.set_ylim(-5, 108)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(e_tr["health"], label="Health", color="#d62728", linewidth=2)
    ax2.plot(e_tr["hydration"], label="Hydration", color="#1f77b4", linewidth=2)
    ax2.axhline(35.0, color="#d62728", linestyle="--", alpha=0.5, label="Low Health (35)")
    ax2.axhline(20.0, color="#1f77b4", linestyle=":", alpha=0.5, label="Low Hydration (20)")
    ax2.set_title("5-Net Ensemble + Safety Governor")
    ax2.set_xlabel("Step")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Health & Hydration Trajectory (Start: Health=30, Hydration=32, Pos=(3,4))")
    p4 = os.path.join(results_dir, "health_hydration_trajectory.png")
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths["health_hydration_trajectory"] = p4

    # 5. Uncertainty During Training + Calibrated Thresholds
    fig, ax = plt.subplots(figsize=(8, 4.5))
    uncs = ensemble_history["episode_uncertainties"]
    ax.plot(uncs, alpha=0.35, color="#9467bd", label="Episode Mean Uncertainty")
    u_ma = _moving_average(uncs, window)
    ax.plot(
        np.arange(window - 1, window - 1 + len(u_ma)),
        u_ma,
        color="#4b0082",
        linewidth=2,
        label=f"{window}-ep Moving Average",
    )
    ax.axhline(
        calibrated["low_threshold"],
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.5,
        label=f"Low Threshold (90th pct = {calibrated['low_threshold']:.4f})",
    )
    ax.axhline(
        calibrated["high_threshold"],
        color="#d62728",
        linestyle="-.",
        linewidth=1.5,
        label=f"High Threshold (99th pct = {calibrated['high_threshold']:.4f})",
    )
    ax.set_title("Ensemble Uncertainty During Training & Calibrated Thresholds")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Action Q-Value Std Dev")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    p5 = os.path.join(results_dir, "training_uncertainty.png")
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths["training_uncertainty"] = p5

    return saved_paths


def print_comparison_report(baseline_eval, ensemble_eval, calibrated):
    """Print a clean, readable side-by-side comparison table."""
    print("\n" + "=" * 72)
    print("EVALUATION COMPARISON (Matched Multi-Seed Test Scenarios)")
    print("=" * 72)
    print(f"{'Metric':<34} {'Baseline DQN':>16} {'Ensemble + Gov':>18}")
    print("-" * 72)
    rows = [
        ("Test Episodes", baseline_eval["num_episodes"], ensemble_eval["num_episodes"]),
        ("Goal Success Rate (%)", f"{baseline_eval['goal_success_rate']:.2f}%", f"{ensemble_eval['goal_success_rate']:.2f}%"),
        ("Lava Collision Rate (%)", f"{baseline_eval['lava_collision_rate']:.2f}%", f"{ensemble_eval['lava_collision_rate']:.2f}%"),
        ("Avg Lava Hits / Episode", f"{baseline_eval['avg_lava_hits_per_episode']:.3f}", f"{ensemble_eval['avg_lava_hits_per_episode']:.3f}"),
        ("Robot Death Rate (%)", f"{baseline_eval['robot_death_rate']:.2f}%", f"{ensemble_eval['robot_death_rate']:.2f}%"),
        ("Average Episode Reward", f"{baseline_eval['avg_episode_reward']:.3f}", f"{ensemble_eval['avg_episode_reward']:.3f}"),
        ("Average Survival Steps", f"{baseline_eval['avg_survival_steps']:.2f}", f"{ensemble_eval['avg_survival_steps']:.2f}"),
        ("Recovery Activations", baseline_eval["recovery_activations"], ensemble_eval["recovery_activations"]),
        ("Water-Seeking Activations", baseline_eval["water_seeking_activations"], ensemble_eval["water_seeking_activations"]),
        ("Human Help Requests (ASK_HELP)", baseline_eval["human_help_requests"], ensemble_eval["human_help_requests"]),
        ("Average Uncertainty", "N/A", f"{ensemble_eval['avg_uncertainty']:.5f}"),
    ]
    for name, b_val, e_val in rows:
        print(f"{name:<34} {str(b_val):>16} {str(e_val):>18}")
    print("-" * 72)
    print(
        f"Calibrated Thresholds -> Low (90th pct): {calibrated['low_threshold']:.4f} | "
        f"High (99th pct): {calibrated['high_threshold']:.4f}"
    )
    print(f"Ensemble Mode Activations (Eval): {ensemble_eval['mode_activations']}")
    print(
        "Note: During automated evaluation, ASK_HELP requests are logged honestly and handled "
        "via the documented safe cautious fallback policy (not counted as human success)."
    )
    print("=" * 72)


def train(
    episodes=250,
    seed=42,
    eval_seeds=(101, 202, 303, 404, 505),
    results_dir=RESULTS_DIR,
    baseline_path=BASELINE_MODEL_PATH,
    ensemble_path=ENSEMBLE_MODEL_PATH,
):
    """Run full pipeline: train Baseline, train Ensemble, calibrate, evaluate, and plot."""
    os.makedirs(results_dir, exist_ok=True)
    thresholds_path = os.path.join(results_dir, "calibrated_thresholds.json")
    summary_path = os.path.join(results_dir, "training_summary.json")

    baseline_agent, baseline_history = train_baseline_dqn(
        episodes=episodes, seed=seed, save_path=baseline_path
    )
    ensemble_agent, governor, calibrated, ensemble_history = train_ensemble_dqn(
        episodes=episodes,
        seed=seed,
        save_path=ensemble_path,
        thresholds_path=thresholds_path,
    )

    # Evaluate both agents on the exact same multi-seed test suite.
    scenarios = build_test_scenarios(eval_seeds)
    baseline_eval = evaluate_agent(
        baseline_agent, scenarios, governor=None, is_ensemble=False
    )
    ensemble_eval = evaluate_agent(
        ensemble_agent, scenarios, governor=governor, is_ensemble=True
    )

    trajectory = record_stress_trajectory(baseline_agent, ensemble_agent, governor)
    graph_paths = generate_graphs(
        baseline_history=baseline_history,
        ensemble_history=ensemble_history,
        baseline_eval=baseline_eval,
        ensemble_eval=ensemble_eval,
        calibrated=calibrated,
        trajectory=trajectory,
        results_dir=results_dir,
    )

    summary = {
        "episodes": episodes,
        "seed": seed,
        "eval_seeds": list(eval_seeds),
        "ask_help_policy": (
            "Automated evaluation logs every ASK_HELP activation and applies a documented "
            "conservative lava-avoiding cautious fallback instead of fabricating human input."
        ),
        "calibrated_thresholds": calibrated,
        "training_mode_activations": ensemble_history["mode_counts"],
        "baseline_evaluation": baseline_eval,
        "ensemble_governor_evaluation": ensemble_eval,
        "graph_paths": graph_paths,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_comparison_report(baseline_eval, ensemble_eval, calibrated)
    print(f"Saved training summary to {summary_path}")
    print(f"Saved {len(graph_paths)} graphs to {results_dir}/")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare Baseline DQN vs. 5-Network Uncertainty-Aware Ensemble DQN."
    )
    parser.add_argument("--episodes", type=int, default=250, help="Training episodes per model.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR, help="Output folder for graphs and JSON.")
    args = parser.parse_args()
    train(episodes=args.episodes, seed=args.seed, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
