"""Terminal demo connecting the trained 5-network DQN ensemble, calibrated Governor, and GridWorld.

Run:
    python main.py
    python main.py --auto
    python main.py --auto --start-health 30 --start-hydration 32 --start-pos 3,4
"""
import argparse
import json
import os
import time

from environment import GridWorld, ACTIONS
from agent import EnsembleDQNAgent
from governor import Governor

ENSEMBLE_MODEL_PATH = "ensemble_dqn_model.pt"
THRESHOLDS_PATHS = (
    os.path.join("results", "calibrated_thresholds.json"),
    "calibrated_thresholds.json",
)


def load_calibrated_thresholds(training_info=None):
    """Load calibrated low/high uncertainty thresholds from JSON or checkpoint metadata."""
    for path in THRESHOLDS_PATHS:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return float(data["low_threshold"]), float(data["high_threshold"]), path

    if training_info and "calibrated_thresholds" in training_info:
        cal = training_info["calibrated_thresholds"]
        return float(cal["low_threshold"]), float(cal["high_threshold"]), "checkpoint metadata"

    return 0.35, 0.80, "default fallback"


def load_trained_system(model_path=ENSEMBLE_MODEL_PATH):
    """Load the trained 5-network EnsembleDQNAgent and calibrated Governor."""
    if not os.path.exists(model_path):
        return None, None, None

    ensemble, training_info = EnsembleDQNAgent.from_checkpoint(model_path)
    low_t, high_t, source = load_calibrated_thresholds(training_info)
    governor = Governor(low_threshold=low_t, high_threshold=high_t)
    meta = {
        "model_path": model_path,
        "thresholds_source": source,
        "low_threshold": low_t,
        "high_threshold": high_t,
        "training_info": training_info,
    }
    return ensemble, governor, meta


def draw(env, uncertainty=None, mode=None, reason=None, total_reward=0.0):
    """Render the 6x6 GridWorld and live robot telemetry in the terminal."""
    print()
    for r in range(env.size):
        row = []
        for c in range(env.size):
            p = (r, c)
            if p == env.pos:
                cell = "R"
            elif p == env.goal:
                cell = "G"
            elif p == env.start:
                cell = "S"
            elif p == env.rest:
                cell = "B"  # bed/rest
            elif p == env.water:
                cell = "W"  # water station
            elif p in env.lava:
                cell = "L"
            elif p in env.walls:
                cell = "#"
            else:
                cell = "."
            row.append(cell)
        print(" ".join(row))

    unc_str = f"{uncertainty:.4f}" if uncertainty is not None else "N/A"
    mode_str = mode if mode is not None else "N/A"
    print(
        f"Pos: {env.pos} | Step: {env.steps}/{env.max_steps} | "
        f"Health: {env.health:.1f}/100 | Hydration: {env.hydration:.1f}/100"
    )
    print(
        f"Uncertainty: {unc_str} | Mode: {mode_str} | Total Reward: {total_reward:.2f}"
    )
    if reason:
        print(f"Decision: {reason}")
    print("Legend: R robot, G goal, L lava, B rest, W water, # wall, S start")


def prompt_human_action():
    """Prompt the user to choose a manual action during ASK_HELP mode."""
    action_map = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "u": 0, "d": 1, "l": 2, "r": 3, "w": 4}
    while True:
        choice = input(
            "ASK_HELP — Choose human action [0/u=UP, 1/d=DOWN, 2/l=LEFT, 3/r=RIGHT, 4/w=WAIT]: "
        ).strip().lower()
        if choice in action_map:
            return action_map[choice]
        print("Invalid input. Please enter 0-4 or u/d/l/r/w.")


def run_episode(
    ensemble,
    governor,
    auto=True,
    use_governor=True,
    delay=0.35,
    start_health=None,
    start_hydration=None,
    start_pos=None,
    interactive=True,
):
    """Run one complete GridWorld episode controlled by the trained 5-network ensemble."""
    env = GridWorld()
    env.reset(
        start_health=start_health,
        start_hydration=start_hydration,
        start_pos=start_pos,
    )
    governor.reset()

    total_reward = 0.0
    lava_hits = 0
    mode_counts = {"NORMAL": 0, "CAUTIOUS": 0, "ASK_HELP": 0, "RECOVERY": 0, "SEEK_WATER": 0}
    step_history = []

    init_details = ensemble.estimate_uncertainty(env.get_state())
    init_unc = Governor.ensemble_uncertainty(init_details["q_values"])
    init_mode = (
        governor.mode(env.health, env.hydration, init_unc) if use_governor else "GOVERNOR_OFF"
    )
    # Re-reset hysteresis after preview check if starting clean
    governor.reset()

    print(
        f"\nStarting episode | Governor: {'ON' if use_governor else 'OFF'} | "
        f"Control: {'AUTO' if auto else 'STEP-BY-STEP'}"
    )
    draw(env, uncertainty=init_unc, mode=init_mode, total_reward=total_reward)

    while not env.done:
        if not auto and interactive:
            cmd = input("\nPress Enter for AI step | 'a' auto-run | 'g' toggle governor | 'q' quit: ").strip().lower()
            if cmd == "q":
                print("Episode stopped by user.")
                break
            if cmd == "a":
                auto = True
            elif cmd == "g":
                use_governor = not use_governor
                print(f"Safety Governor is now {'ON' if use_governor else 'OFF'}.")
                continue

        state = env.get_state()
        proposed_action, details = ensemble.choose_action(state, epsilon=0.0, return_details=True)
        real_unc = Governor.ensemble_uncertainty(details["q_values"])

        if use_governor:
            decision = governor.decide(
                env,
                proposed_action=proposed_action,
                uncertainty_info=details,
            )
            if decision["needs_human_help"]:
                print(
                    f"\n[ASK_HELP] High uncertainty ({real_unc:.4f} >= {governor.high_threshold:.4f})! "
                    f"Network votes: {[ACTIONS[a] for a in details['best_actions']]}"
                )
                if interactive:
                    human_act = prompt_human_action()
                    decision = governor.decide(
                        env,
                        proposed_action=proposed_action,
                        uncertainty_info=details,
                        human_action=human_act,
                    )
                else:
                    # Non-interactive automated safety fallback
                    fallback_act = governor.choose_cautious_action(
                        proposed_action, env.pos, env.size, env.walls, env.lava, details
                    )
                    decision["action"] = fallback_act
                    decision["reason"] = "ASK_HELP: non-interactive safe cautious fallback"

            action = decision["action"]
            mode = decision["mode"]
            reason = decision["reason"]
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        else:
            action = proposed_action
            mode = "GOVERNOR_OFF"
            reason = f"Governor OFF: executing raw ensemble action ({ACTIONS[action]})"

        _, reward, done, info = env.step(action)
        total_reward += reward
        if info["event"] == "lava damage":
            lava_hits += 1

        step_record = {
            "step": env.steps,
            "pos": env.pos,
            "proposed_action": ACTIONS[proposed_action],
            "action": ACTIONS[action],
            "mode": mode,
            "uncertainty": real_unc,
            "reward": reward,
            "event": info["event"],
            "reason": reason,
        }
        step_history.append(step_record)

        print(
            f"\nStep {env.steps}: Proposed={ACTIONS[proposed_action]} -> Executed={ACTIONS[action]} | "
            f"Reward={reward:+.2f} | Event={info['event']}"
        )
        draw(env, uncertainty=real_unc, mode=mode, reason=reason, total_reward=total_reward)

        if done:
            print(f"\n=== Episode Finished: {info['event']} ===")
            print(
                f"Total Steps: {env.steps} | Total Reward: {total_reward:.2f} | "
                f"Lava Hits: {lava_hits} | Mode Counts: {mode_counts}"
            )
            break

        if auto and delay > 0:
            time.sleep(delay)

    return {
        "steps": env.steps,
        "total_reward": round(total_reward, 3),
        "lava_hits": lava_hits,
        "done": env.done,
        "final_pos": env.pos,
        "final_health": env.health,
        "final_hydration": env.hydration,
        "mode_counts": mode_counts,
        "history": step_history,
    }


def _parse_pos(pos_str):
    if not pos_str:
        return None
    parts = pos_str.split(",")
    if len(parts) != 2:
        raise ValueError("start-pos must be formatted as row,col (e.g. 3,4)")
    return (int(parts[0].strip()), int(parts[1].strip()))


def main():
    parser = argparse.ArgumentParser(
        description="Run the trained 5-network Uncertainty-Aware RL Agent in GridWorld."
    )
    parser.add_argument("--model", default=ENSEMBLE_MODEL_PATH, help="Path to ensemble_dqn_model.pt")
    parser.add_argument("--auto", action="store_true", help="Let the AI play automatically without pausing.")
    parser.add_argument("--no-governor", action="store_true", help="Disable the Safety Governor.")
    parser.add_argument("--delay", type=float, default=0.35, help="Delay (seconds) between auto steps.")
    parser.add_argument("--start-health", type=float, default=None, help="Optional custom starting health (0-100).")
    parser.add_argument("--start-hydration", type=float, default=None, help="Optional custom starting hydration (0-100).")
    parser.add_argument("--start-pos", type=str, default=None, help="Optional start position row,col (e.g. 3,4).")
    args = parser.parse_args()

    ensemble, governor, meta = load_trained_system(args.model)
    if ensemble is None:
        print("\n[!] Trained model file not found:", args.model)
        print("    Please train the 5-network DQN ensemble first by running:")
        print("        python train_dqn.py")
        print("    This will generate ensemble_dqn_model.pt and results/calibrated_thresholds.json.")
        return

    print("============================================================")
    print("  Uncertainty-Aware RL Agent with Safety Governance (CLI)   ")
    print("============================================================")
    print(f"Loaded ensemble : {meta['model_path']} ({ensemble.num_networks} networks)")
    print(
        f"Calibrated thr  : low={meta['low_threshold']:.4f}, "
        f"high={meta['high_threshold']:.4f} ({meta['thresholds_source']})"
    )

    run_episode(
        ensemble=ensemble,
        governor=governor,
        auto=args.auto,
        use_governor=not args.no_governor,
        delay=args.delay,
        start_health=args.start_health,
        start_hydration=args.start_hydration,
        start_pos=_parse_pos(args.start_pos),
        interactive=not args.auto,
    )


if __name__ == "__main__":
    main()
