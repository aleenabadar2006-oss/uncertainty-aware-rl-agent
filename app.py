"""Interactive Streamlit Game & Dashboard for the Uncertainty-Aware RL Agent with Safety Governance.

Run:
    streamlit run app.py
"""
import json
import os
import random
import time
import numpy as np
import streamlit as st

from environment import GridWorld, ACTIONS
from agent import DQNAgent, EnsembleDQNAgent
from governor import Governor

ENSEMBLE_MODEL_PATH = "ensemble_dqn_model.pt"
BASELINE_MODEL_PATH = "baseline_dqn_model.pt"
THRESHOLDS_PATHS = (
    os.path.join("results", "calibrated_thresholds.json"),
    "calibrated_thresholds.json",
)

MODE_STYLES = {
    "NORMAL": ("#2ecc71", "#eafaf1", "Normal Mode — Confident & healthy; following ensemble best action."),
    "CAUTIOUS": ("#f39c12", "#fef5e7", "Cautious Mode — Moderate uncertainty; selecting conservative, lava-avoiding action."),
    "ASK_HELP": ("#8e44ad", "#f5eef8", "Ask-for-Help Mode — Very high uncertainty; paused for manual human action."),
    "RECOVERY": ("#e74c3c", "#fdedec", "Recovery Mode — Critical health; navigating safely via BFS to the bed to heal."),
    "SEEK_WATER": ("#3498db", "#ebf5fb", "Water-Seeking Mode — Critical hydration; navigating safely via BFS to the water station."),
    "GOVERNOR_OFF": ("#7f8c8d", "#f2f4f4", "Governor OFF — Executing raw neural network predictions without safety overrides."),
}

SCENARIO_PRESETS = {
    "Standard Start (Full Health & Hydration)": {
        "start_pos": (0, 0),
        "start_health": 100.0,
        "start_hydration": 100.0,
    },
    "Recovery Mode Test (Low Health Near Lava)": {
        "start_pos": (3, 4),
        "start_health": 30.0,
        "start_hydration": 90.0,
    },
    "Water-Seeking Test (Low Hydration Above Wall)": {
        "start_pos": (0, 1),
        "start_health": 95.0,
        "start_hydration": 18.0,
    },
    "Combined Stress Test (Low Health + Low Hydration)": {
        "start_pos": (3, 4),
        "start_health": 30.0,
        "start_hydration": 32.0,
    },
    "Custom Start": None,
}


def load_calibrated_thresholds(training_info=None):
    """Load calibrated 90th/99th percentile uncertainty thresholds from disk or checkpoint."""
    for path in THRESHOLDS_PATHS:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return float(data["low_threshold"]), float(data["high_threshold"]), path

    if training_info and "calibrated_thresholds" in training_info:
        cal = training_info["calibrated_thresholds"]
        return float(cal["low_threshold"]), float(cal["high_threshold"]), "checkpoint metadata"

    return 0.35, 0.80, "default fallback"


@st.cache_resource
def load_trained_models():
    """Load trained 5-network Ensemble DQN, optional Baseline DQN, and calibrated thresholds."""
    ensemble = None
    ensemble_info = {}
    if os.path.exists(ENSEMBLE_MODEL_PATH):
        ensemble, ensemble_info = EnsembleDQNAgent.from_checkpoint(ENSEMBLE_MODEL_PATH)

    baseline = None
    baseline_info = {}
    if os.path.exists(BASELINE_MODEL_PATH):
        baseline = DQNAgent()
        baseline_info = baseline.load(BASELINE_MODEL_PATH)

    low_t, high_t, source = load_calibrated_thresholds(ensemble_info)
    return {
        "ensemble": ensemble,
        "ensemble_info": ensemble_info,
        "baseline": baseline,
        "baseline_info": baseline_info,
        "low_threshold": low_t,
        "high_threshold": high_t,
        "thresholds_source": source,
    }


def peek_mode(gov, health, hydration, uncertainty):
    """Read the active safety mode without mutating the governor's hysteresis flags."""
    if health <= gov.low_health or (gov.in_recovery and health < gov.recovery_target_health):
        return "RECOVERY"
    if hydration <= gov.low_hydration or (gov.in_hydration and hydration < gov.hydration_target):
        return "SEEK_WATER"
    if uncertainty >= gov.high_threshold:
        return "ASK_HELP"
    if uncertainty >= gov.low_threshold:
        return "CAUTIOUS"
    return "NORMAL"


def _nearest_water_pos(pos, env):
    """Return the safely reachable water station closest to pos (falls back to env.water)."""
    waters = getattr(env, "waters", {env.water})
    if not waters:
        return env.water
    best_water = env.water
    best_len = float("inf")
    for w in waters:
        path = Governor.find_safe_path(pos, w, grid_size=env.size, walls=env.walls, lava=env.lava)
        if path is not None and len(path) < best_len:
            best_len = len(path)
            best_water = w
    return best_water


def _sync_nearest_water(env):
    """Keep env.water pointed at the nearest reachable water tile when multiple exist."""
    env.water = _nearest_water_pos(env.pos, env)


def generate_random_layout(env, start_pos, prev_signature=None):
    """Generate a new solvable random layout with varied quantities & positions of walls, fire, and water."""
    reserved = {start_pos, env.goal, env.rest}
    candidates = [
        (r, c)
        for r in range(env.size)
        for c in range(env.size)
        if (r, c) not in reserved
    ]

    for _ in range(250):
        num_walls = random.randint(2, 6)
        num_lava = random.randint(2, 6)
        num_waters = random.randint(1, 3)
        total_needed = num_walls + num_lava + num_waters
        if total_needed > len(candidates):
            continue

        picked = random.sample(candidates, total_needed)
        walls = set(picked[:num_walls])
        lava = set(picked[num_walls : num_walls + num_lava])
        waters = set(picked[num_walls + num_lava :])

        sig = (frozenset(walls), frozenset(lava), frozenset(waters))
        if prev_signature is not None and sig == prev_signature:
            continue

        # Ensure start -> goal, start -> rest, and start -> every water tile all have safe BFS paths!
        if Governor.find_safe_path(start_pos, env.goal, env.size, walls, lava) is None:
            continue
        if Governor.find_safe_path(start_pos, env.rest, env.size, walls, lava) is None:
            continue
        if any(
            Governor.find_safe_path(start_pos, w, env.size, walls, lava) is None
            for w in waters
        ):
            continue

        return walls, lava, waters

    # Safe fallback if random sampling hits retry cap
    return set(env.walls), set(env.lava), set(getattr(env, "waters", {env.water}))


def reset_game_state(scenario_cfg, low_threshold, high_threshold, randomize_layout=False):
    """Reset GridWorld, Governor, controls, and all live dashboard statistics cleanly."""
    prev_env = st.session_state.get("env")
    prev_sig = None
    if prev_env is not None:
        prev_sig = (
            frozenset(prev_env.walls),
            frozenset(prev_env.lava),
            frozenset(getattr(prev_env, "waters", {prev_env.water})),
        )

    env = GridWorld()
    if not hasattr(env, "waters"):
        env.waters = {env.water}
    start_pos = scenario_cfg["start_pos"]
    if randomize_layout:
        walls, lava, waters = generate_random_layout(env, start_pos, prev_signature=prev_sig)
        env.walls = walls
        env.lava = lava
        env.waters = waters
        env.water = next(iter(waters))

    env.reset(
        start_health=scenario_cfg["start_health"],
        start_hydration=scenario_cfg["start_hydration"],
        start_pos=start_pos,
    )
    _sync_nearest_water(env)

    gov = Governor(low_threshold=low_threshold, high_threshold=high_threshold)
    gov.reset()

    st.session_state.env = env
    st.session_state.gov = gov
    st.session_state.game_started = True
    st.session_state.paused = False
    st.session_state.auto_running = False
    st.session_state.waiting_for_human = False
    st.session_state.pending_help_info = None
    st.session_state.total_reward = 0.0
    st.session_state.lava_collisions = 0
    st.session_state.mode_counts = {
        "NORMAL": 0,
        "CAUTIOUS": 0,
        "ASK_HELP": 0,
        "RECOVERY": 0,
        "SEEK_WATER": 0,
    }
    st.session_state.uncertainty_history = []
    st.session_state.health_history = [env.health]
    st.session_state.hydration_history = [env.hydration]
    st.session_state.step_log = []
    st.session_state.last_decision = None
    st.session_state.last_event = (
        f"Game reset at {env.pos} (Health: {env.health:.0f}, Hydration: {env.hydration:.0f} | "
        f"Walls: {len(env.walls)}, Fire: {len(env.lava)}, Water: {len(getattr(env, 'waters', {env.water}))}). "
        "Use AI Step, Auto Run, or Human Manual Controls to play."
    )


def start_or_restart_game(scenario_cfg, low_threshold, high_threshold, randomize_layout=False):
    """Start a fresh game if the current episode is complete, or unpause an active game."""
    if st.session_state.env.done:
        reset_game_state(
            scenario_cfg, low_threshold, high_threshold, randomize_layout=randomize_layout
        )
    else:
        st.session_state.game_started = True
        st.session_state.paused = False


def get_live_ai_preview(env, gov, ensemble, use_governor):
    """Evaluate the trained 5-network ensemble on the current state for live display."""
    _sync_nearest_water(env)
    state = env.get_state()
    proposed, details = ensemble.choose_action(state, epsilon=0.0, return_details=True)
    uncertainty = Governor.ensemble_uncertainty(details["q_values"])
    mode = peek_mode(gov, state.health, state.hydration, uncertainty) if use_governor else "GOVERNOR_OFF"

    planned_path = None
    if use_governor and mode == "RECOVERY":
        planned_path = gov.find_safe_path(
            env.pos, env.rest, grid_size=env.size, walls=env.walls, lava=env.lava
        )
    elif use_governor and mode == "SEEK_WATER":
        planned_path = gov.find_safe_path(
            env.pos, env.water, grid_size=env.size, walls=env.walls, lava=env.lava
        )

    return {
        "proposed_action": proposed,
        "details": details,
        "uncertainty": uncertainty,
        "mode": mode,
        "planned_path": planned_path,
    }


def apply_environment_step(
    env,
    action,
    proposed_action,
    mode,
    uncertainty,
    reason,
    overridden,
    best_actions,
    planned_path,
):
    """Execute one GridWorld step and update all live dashboard metrics and histories."""
    _, reward, done, info = env.step(action)
    st.session_state.total_reward += reward
    if info["event"] == "lava damage":
        st.session_state.lava_collisions += 1

    if mode in st.session_state.mode_counts:
        st.session_state.mode_counts[mode] += 1

    st.session_state.uncertainty_history.append(round(float(uncertainty), 5))
    st.session_state.health_history.append(round(float(env.health), 2))
    st.session_state.hydration_history.append(round(float(env.hydration), 2))

    decision_record = {
        "step": env.steps,
        "pos": env.pos,
        "proposed_action": ACTIONS[proposed_action],
        "executed_action": ACTIONS[action],
        "overridden": overridden,
        "mode": mode,
        "uncertainty": round(float(uncertainty), 4),
        "reward": round(float(reward), 2),
        "event": info["event"],
        "reason": reason,
        "votes": [ACTIONS[a] for a in best_actions] if best_actions is not None else [],
        "path": planned_path,
    }
    st.session_state.last_decision = decision_record
    st.session_state.step_log.insert(0, decision_record)
    st.session_state.step_log = st.session_state.step_log[:25]

    st.session_state.last_event = (
        f"Step {env.steps} [{mode}] — Executed {ACTIONS[action]} "
        f"({info['event']}, reward {reward:+.2f})"
    )

    if done:
        st.session_state.auto_running = False
        st.session_state.waiting_for_human = False
        st.session_state.pending_help_info = None


def execute_ai_step(ensemble, baseline, model_choice, use_governor):
    """Run one AI decision step, pausing automatically if ASK_HELP triggers."""
    env = st.session_state.env
    gov = st.session_state.gov
    if env.done:
        st.session_state.auto_running = False
        return

    _sync_nearest_water(env)
    state = env.get_state()
    ens_action, details = ensemble.choose_action(state, epsilon=0.0, return_details=True)
    real_unc = Governor.ensemble_uncertainty(details["q_values"])

    if model_choice == "Baseline DQN (Single Network)" and baseline is not None:
        proposed_action = baseline.choose_action(state, epsilon=0.0)
    else:
        proposed_action = ens_action

    if use_governor:
        decision = gov.decide(
            env,
            proposed_action=proposed_action,
            uncertainty_info=details,
        )
        if decision["needs_human_help"]:
            # Pause automatic execution and request manual human input.
            st.session_state.auto_running = False
            st.session_state.paused = True
            st.session_state.waiting_for_human = True
            st.session_state.mode_counts["ASK_HELP"] += 1
            st.session_state.pending_help_info = {
                "proposed_action": proposed_action,
                "details": details,
                "uncertainty": real_unc,
                "reason": (
                    f"Uncertainty ({real_unc:.4f}) reached/exceeded the high threshold "
                    f"({gov.high_threshold:.4f}). Network votes: "
                    f"{[ACTIONS[a] for a in details['best_actions']]}. "
                    "Please choose a manual action below."
                ),
            }
            st.session_state.last_event = (
                f"ASK_HELP triggered (uncertainty {real_unc:.4f} >= {gov.high_threshold:.4f}). "
                "Automatic agent paused — select a manual action below."
            )
            return

        apply_environment_step(
            env=env,
            action=decision["action"],
            proposed_action=proposed_action,
            mode=decision["mode"],
            uncertainty=real_unc,
            reason=decision["reason"],
            overridden=decision["overridden"],
            best_actions=details["best_actions"],
            planned_path=decision["path"],
        )
    else:
        apply_environment_step(
            env=env,
            action=proposed_action,
            proposed_action=proposed_action,
            mode="GOVERNOR_OFF",
            uncertainty=real_unc,
            reason=f"Governor OFF: executing {model_choice} action ({ACTIONS[proposed_action]}).",
            overridden=False,
            best_actions=details["best_actions"],
            planned_path=None,
        )


def execute_human_action(human_action, ensemble, use_governor):
    """Execute a manually selected human action (always honored in ASK_HELP mode)."""
    env = st.session_state.env
    gov = st.session_state.gov
    if env.done:
        return

    _sync_nearest_water(env)
    state = env.get_state()
    proposed_action, details = ensemble.choose_action(state, epsilon=0.0, return_details=True)
    real_unc = Governor.ensemble_uncertainty(details["q_values"])

    if st.session_state.waiting_for_human:
        # In ASK_HELP mode, governor.decide(..., human_action=...) explicitly allows the human choice.
        decision = gov.decide(
            env,
            proposed_action=proposed_action,
            uncertainty_info=details,
            human_action=human_action,
        )
        st.session_state.waiting_for_human = False
        st.session_state.pending_help_info = None
        st.session_state.paused = False
        apply_environment_step(
            env=env,
            action=decision["action"],
            proposed_action=proposed_action,
            mode="ASK_HELP",
            uncertainty=real_unc,
            reason=f"ASK_HELP: Human selected {ACTIONS[human_action]} — executed without WAIT override.",
            overridden=False,
            best_actions=details["best_actions"],
            planned_path=None,
        )
        return

    # Regular manual play (when user clicks action buttons outside ASK_HELP).
    if use_governor:
        decision = gov.decide(
            env,
            proposed_action=human_action,
            uncertainty_info=details,
            human_action=human_action,
        )
        final_action = decision["action"]
        mode = decision["mode"]
        reason = (
            f"Manual input ({ACTIONS[human_action]}) -> {decision['reason']}"
            if final_action != human_action
            else f"Manual human action executed: {ACTIONS[human_action]} ({mode})."
        )
        apply_environment_step(
            env=env,
            action=final_action,
            proposed_action=human_action,
            mode=mode,
            uncertainty=real_unc,
            reason=reason,
            overridden=final_action != human_action,
            best_actions=details["best_actions"],
            planned_path=decision["path"],
        )
    else:
        apply_environment_step(
            env=env,
            action=human_action,
            proposed_action=human_action,
            mode="GOVERNOR_OFF",
            uncertainty=real_unc,
            reason=f"Manual human action executed (Governor OFF): {ACTIONS[human_action]}.",
            overridden=False,
            best_actions=details["best_actions"],
            planned_path=None,
        )


def render_maze_html(env, active_mode, planned_path=None):
    """Build an HTML 6x6 grid where the robot is always visibly rendered on top of any tile."""
    mode_border, _, _ = MODE_STYLES.get(active_mode, MODE_STYLES["NORMAL"])
    path_tiles = set(planned_path[1:-1]) if planned_path and len(planned_path) > 2 else set()
    water_tiles = getattr(env, "waters", {env.water})

    cells_html = []
    for r in range(env.size):
        for c in range(env.size):
            p = (r, c)
            bg = "#f8f9fa"
            border = "1px solid #d5d8dc"
            sub_label = ""
            icon = ""

            if p in env.walls:
                bg = "#2c3e50"
                icon = "🧱"
            elif p in env.lava:
                bg = "#fadbd8"
                icon = "🔥"
            elif p == env.goal:
                bg = "#d4efdf"
                icon = "🏁"
            elif p == env.rest:
                bg = "#fce4ec"
                icon = "🛏️"
            elif p in water_tiles:
                bg = "#d6eaf8"
                icon = "💧"
            elif p in path_tiles:
                bg = "#eef7ff"
                icon = "🔹"

            # Always draw the robot on top so it never disappears on rest, water, or goal!
            if p == env.pos:
                border = f"3px solid {mode_border}"
                if p == env.goal:
                    sub_label = "GOAL"
                elif p == env.rest:
                    sub_label = "REST"
                elif p in water_tiles:
                    sub_label = "WATER"
                elif p in env.lava:
                    sub_label = "LAVA"
                icon = "🤖"

            cell_html = (
                f"<div style='background:{bg}; border:{border}; border-radius:10px; "
                f"height:64px; display:flex; flex-direction:column; align-items:center; "
                f"justify-content:center; font-size:26px; position:relative;'>"
                f"<span>{icon}</span>"
                f"<span style='font-size:9px; color:#566573; position:absolute; top:2px; left:5px;'>{r},{c}</span>"
                f"{f'<span style=\"font-size:9px; font-weight:700; color:#1b2631;\">{sub_label}</span>' if sub_label else ''}"
                f"</div>"
            )
            cells_html.append(cell_html)

    grid_html = (
        f"<div style='display:grid; grid-template-columns:repeat({env.size}, 1fr); "
        f"gap:6px; max-width:440px; margin:8px auto;'>"
        + "".join(cells_html)
        + "</div>"
    )
    return grid_html


def main():
    st.set_page_config(
        page_title="Uncertainty-Aware RL Agent with Safety Governance",
        page_icon="🤖",
        layout="wide",
    )

    st.title("🤖 Uncertainty-Aware RL Agent with Safety Governance")
    st.caption(
        "5-Network DQN Ensemble + Real Epistemic Uncertainty + BFS Safety Governance on 6×6 GridWorld"
    )

    resources = load_trained_models()
    ensemble = resources["ensemble"]
    baseline = resources["baseline"]

    if ensemble is None:
        st.error(
            f"Trained ensemble model `{ENSEMBLE_MODEL_PATH}` was not found. "
            "Please run `python train_dqn.py` first to train the 5-network DQN ensemble "
            "and generate `results/calibrated_thresholds.json`."
        )
        st.stop()

    cal_low = resources["low_threshold"]
    cal_high = resources["high_threshold"]

    # ---------------- Sidebar Configuration ----------------
    with st.sidebar:
        st.header("⚙️ Configuration")

        model_options = ["5-Network Ensemble DQN (Trained)"]
        if baseline is not None:
            model_options.append("Baseline DQN (Single Network)")
        model_choice = st.selectbox("Active AI Model", model_options, index=0)

        use_governor = st.toggle("Safety Governor ON/OFF", value=True, key="use_governor")

        st.divider()
        st.subheader("🧪 Test Scenario")
        preset_name = st.selectbox("Starting Scenario", list(SCENARIO_PRESETS.keys()), index=0)
        if preset_name == "Custom Start":
            c_health = st.slider("Starting Health", 10.0, 100.0, 100.0, 5.0)
            c_hydration = st.slider("Starting Hydration", 10.0, 100.0, 100.0, 5.0)
            c_row = st.number_input("Start Row", 0, 5, 0)
            c_col = st.number_input("Start Col", 0, 5, 0)
            temp_env = GridWorld()
            start_pos = (int(c_row), int(c_col))
            if start_pos in temp_env.walls:
                st.warning(f"{start_pos} is a wall; using (0, 0) instead.")
                start_pos = (0, 0)
            scenario_cfg = {
                "start_pos": start_pos,
                "start_health": float(c_health),
                "start_hydration": float(c_hydration),
            }
        else:
            scenario_cfg = SCENARIO_PRESETS[preset_name]

        randomize_map = st.toggle(
            "Randomize Walls, Fire & Water on Reset",
            value=True,
            key="randomize_map",
        )

        st.button(
            "Apply Scenario & Reset",
            key="btn_apply_scenario",
            use_container_width=True,
            on_click=reset_game_state,
            args=(
                scenario_cfg,
                st.session_state.get("gov_low_thr", cal_low),
                st.session_state.get("gov_high_thr", cal_high),
                True,
            ),
        )

        st.divider()
        st.subheader("📏 Calibrated Uncertainty Thresholds")
        st.caption(f"Loaded from `{resources['thresholds_source']}`")
        if "gov_low_thr" not in st.session_state:
            st.session_state.gov_low_thr = round(cal_low, 4)
        if "gov_high_thr" not in st.session_state:
            st.session_state.gov_high_thr = round(cal_high, 4)

        low_thr = st.number_input(
            "Low Threshold (CAUTIOUS)",
            min_value=0.01,
            max_value=5.0,
            step=0.02,
            format="%.4f",
            key="gov_low_thr",
        )
        high_thr = st.number_input(
            "High Threshold (ASK_HELP)",
            min_value=0.02,
            max_value=5.0,
            step=0.02,
            format="%.4f",
            key="gov_high_thr",
        )
        if low_thr >= high_thr:
            st.warning("High threshold must exceed Low threshold; using calibrated defaults.")
            low_thr, high_thr = cal_low, cal_high

        def _restore_calibrated():
            st.session_state.gov_low_thr = round(cal_low, 4)
            st.session_state.gov_high_thr = round(cal_high, 4)
            if "gov" in st.session_state:
                st.session_state.gov.update_thresholds(cal_low, cal_high)

        st.button(
            "Restore Calibrated Thresholds",
            key="btn_restore_thresholds",
            use_container_width=True,
            on_click=_restore_calibrated,
        )

        step_delay = st.slider("Auto Run Speed (seconds/step)", 0.05, 1.0, 0.25, 0.05)

    # Initialize session state on first load.
    if "env" not in st.session_state:
        reset_game_state(SCENARIO_PRESETS["Standard Start (Full Health & Hydration)"], low_thr, high_thr)

    env = st.session_state.env
    gov = st.session_state.gov
    if low_thr < high_thr:
        gov.update_thresholds(low_thr, high_thr)

    # Live ensemble evaluation (always real predictions from the 5 trained networks).
    preview = get_live_ai_preview(env, gov, ensemble, use_governor)
    active_mode = "ASK_HELP" if st.session_state.waiting_for_human else preview["mode"]
    live_uncertainty = preview["uncertainty"]
    planned_path = preview["planned_path"]

    # ---------------- Top Status Banner ----------------
    border_col, bg_col, mode_desc = MODE_STYLES.get(active_mode, MODE_STYLES["NORMAL"])
    st.markdown(
        f"<div style='padding:12px 16px; border-left:6px solid {border_col}; "
        f"background:{bg_col}; border-radius:8px; margin-bottom:12px; color:#1b2631;'>"
        f"<strong>Active Safety Mode: {active_mode}</strong> — {mode_desc}"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Fixed placeholder keeps the layout/widget tree stable when completion banners appear.
    completion_slot = st.empty()
    if env.done:
        if env.pos == env.goal:
            completion_slot.success(
                f"🎉 Goal Reached in {env.steps} steps! Final Reward: {st.session_state.total_reward:.2f} | "
                f"Health: {env.health:.1f} | Hydration: {env.hydration:.1f}"
            )
        elif env.health <= 0 or env.hydration <= 0:
            completion_slot.error(
                f"💀 Robot Condition Depleted at step {env.steps}. "
                f"Final Reward: {st.session_state.total_reward:.2f}"
            )
        else:
            completion_slot.warning(
                f"⏱️ Step Limit ({env.max_steps}) reached. Final Reward: {st.session_state.total_reward:.2f}"
            )

    # ---------------- Top Telemetry Row ----------------
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Health", f"{env.health:.1f} / 100")
        st.progress(max(0.0, min(1.0, env.health / 100.0)))
    with m2:
        st.metric("Hydration", f"{env.hydration:.1f} / 100")
        st.progress(max(0.0, min(1.0, env.hydration / 100.0)))
    with m3:
        st.metric("Live Uncertainty (5-Net Std)", f"{live_uncertainty:.4f}")
        vote_status = "Networks Disagree" if preview["details"]["disagree"] else "All 5 Agree"
        st.caption(f"{vote_status} | Thr: {gov.low_threshold:.3f} / {gov.high_threshold:.3f}")
    with m4:
        st.metric("Safety Mode", active_mode)
        st.caption(f"Robot Position: {env.pos} | Step {env.steps}/{env.max_steps}")

    # ---------------- ASK_HELP Human Intervention Banner ----------------
    help_slot = st.empty()
    if st.session_state.waiting_for_human and st.session_state.pending_help_info is not None:
        help_slot.warning(
            f"🆘 **Human Assistance Required (ASK_HELP)**\n\n"
            f"{st.session_state.pending_help_info['reason']}"
        )

    # ---------------- Main Game Area: Maze + Side Controls ----------------
    maze_col, ctrl_col = st.columns([1.15, 0.95], gap="large")

    # Primary Game Controls callbacks (clean single-pass state updates)
    def _on_pause():
        st.session_state.auto_running = False
        st.session_state.paused = True
        st.session_state.last_event = "Game paused."

    def _on_ai_step():
        st.session_state.paused = False
        execute_ai_step(ensemble, baseline, model_choice, use_governor)

    def _on_toggle_auto():
        st.session_state.auto_running = not st.session_state.auto_running
        st.session_state.paused = not st.session_state.auto_running

    def _on_human_action(action_idx):
        st.session_state.auto_running = False
        execute_human_action(action_idx, ensemble, use_governor)

    with maze_col:
        st.subheader("🗺️ 6×6 GridWorld Maze")
        st.markdown(render_maze_html(env, active_mode, planned_path), unsafe_allow_html=True)
        water_count = len(getattr(env, "waters", {env.water}))
        st.caption(
            f"Map: 🧱 {len(env.walls)} Walls | 🔥 {len(env.lava)} Fire | 💧 {water_count} Water  •  "
            "🤖 Robot | 🏁 Goal | 🛏️ Rest | 🔹 BFS Safe Path"
        )
        st.info(st.session_state.get("last_event", "Ready."))

    with ctrl_col:
        # Human Action Controls placed right beside the maze in a D-pad layout for easy play
        human_title = (
            "🆘 Human Intervention (Select Action Now)"
            if st.session_state.waiting_for_human
            else "🕹️ Human Manual Controls"
        )
        st.subheader(human_title)
        btn_type = "primary" if st.session_state.waiting_for_human else "secondary"

        # Row 1: UP
        u_left, u_mid, u_right = st.columns(3)
        with u_mid:
            st.button(
                "⬆️ UP",
                key="human_btn_UP",
                use_container_width=True,
                disabled=env.done,
                type=btn_type,
                on_click=_on_human_action,
                args=(0,),
            )

        # Row 2: LEFT, WAIT, RIGHT
        m_left, m_mid, m_right = st.columns(3)
        with m_left:
            st.button(
                "⬅️ LEFT",
                key="human_btn_LEFT",
                use_container_width=True,
                disabled=env.done,
                type=btn_type,
                on_click=_on_human_action,
                args=(2,),
            )
        with m_mid:
            st.button(
                "⏸️ WAIT",
                key="human_btn_WAIT",
                use_container_width=True,
                disabled=env.done,
                type=btn_type,
                on_click=_on_human_action,
                args=(4,),
            )
        with m_right:
            st.button(
                "➡️ RIGHT",
                key="human_btn_RIGHT",
                use_container_width=True,
                disabled=env.done,
                type=btn_type,
                on_click=_on_human_action,
                args=(3,),
            )

        # Row 3: DOWN
        d_left, d_mid, d_right = st.columns(3)
        with d_mid:
            st.button(
                "⬇️ DOWN",
                key="human_btn_DOWN",
                use_container_width=True,
                disabled=env.done,
                type=btn_type,
                on_click=_on_human_action,
                args=(1,),
            )

        st.divider()
        st.subheader("🎮 Game & AI Controls")
        c4, c5 = st.columns(2)
        with c4:
            st.button(
                "🤖 AI Step",
                key="btn_ai_step",
                use_container_width=True,
                disabled=env.done or st.session_state.waiting_for_human,
                on_click=_on_ai_step,
            )
        with c5:
            auto_label = "⏹️ Stop Auto Run" if st.session_state.auto_running else "⚡ Auto Run"
            st.button(
                auto_label,
                key="btn_auto_run",
                use_container_width=True,
                disabled=env.done or st.session_state.waiting_for_human,
                on_click=_on_toggle_auto,
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.button(
                "▶️ Start Game",
                key="btn_start_game",
                use_container_width=True,
                on_click=start_or_restart_game,
                args=(scenario_cfg, low_thr, high_thr, randomize_map),
            )
        with c2:
            st.button(
                "⏸️ Pause Game",
                key="btn_pause_game",
                use_container_width=True,
                on_click=_on_pause,
            )
        with c3:
            st.button(
                "🔄 Reset Game",
                key="btn_reset_game",
                use_container_width=True,
                on_click=reset_game_state,
                args=(scenario_cfg, low_thr, high_thr, randomize_map),
            )

        # Current Decision Explanation right next to the maze
        st.subheader("🧠 Current Decision")
        last_dec = st.session_state.last_decision
        if last_dec is not None:
            st.markdown(
                f"- **Step #{last_dec['step']}:** Proposed `{last_dec['proposed_action']}` "
                f"→ Executed `{last_dec['executed_action']}` "
                f"({'Overridden' if last_dec['overridden'] else 'Accepted'})\n"
                f"- **Mode:** `{last_dec['mode']}` | **Uncertainty:** `{last_dec['uncertainty']:.4f}`\n"
                f"- **Reason:** {last_dec['reason']}\n"
                f"- **5-Network Votes:** `{', '.join(last_dec['votes'])}`"
            )
            if last_dec["path"]:
                st.caption(f"Planned Safe BFS Path: {last_dec['path']}")
        else:
            votes_str = ", ".join(ACTIONS[a] for a in preview["details"]["best_actions"])
            st.markdown(
                f"- **Next Ensemble Proposal:** `{ACTIONS[preview['proposed_action']]}`\n"
                f"- **Live 5-Network Votes:** `{votes_str}`\n"
                f"- **Predicted Mode:** `{active_mode}`"
            )
            if planned_path:
                st.caption(f"Planned Safe BFS Path: {planned_path}")

    # ---------------- Live Game Dashboard (Below Maze & Controls) ----------------
    st.divider()
    st.subheader("📊 Live Game Dashboard")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Total Steps", env.steps)
    s2.metric("Total Reward", f"{st.session_state.total_reward:.2f}")
    s3.metric("Lava Collisions", st.session_state.lava_collisions)
    s4.metric("Recovery Activations", st.session_state.mode_counts["RECOVERY"])
    s5.metric("Water-Seeking", st.session_state.mode_counts["SEEK_WATER"])
    s6.metric("Help Requests", st.session_state.mode_counts["ASK_HELP"])

    chart_col1, chart_col2 = st.columns(2, gap="large")
    with chart_col1:
        st.subheader("📈 Uncertainty History")
        if st.session_state.uncertainty_history:
            st.line_chart(
                {"Uncertainty (Std Dev)": st.session_state.uncertainty_history},
                height=180,
            )
        else:
            st.caption("Take a step or run the AI to plot live ensemble uncertainty.")

    with chart_col2:
        st.subheader("❤️ Health & 💧 Hydration History")
        st.line_chart(
            {
                "Health": st.session_state.health_history,
                "Hydration": st.session_state.hydration_history,
            },
            height=180,
        )

    # Recent Step Log
    if st.session_state.step_log:
        with st.expander("📝 Recent Step Log", expanded=False):
            for entry in st.session_state.step_log[:10]:
                st.write(
                    f"**Step {entry['step']}** | `{entry['mode']}` | "
                    f"`{entry['executed_action']}` | Pos `{entry['pos']}` | "
                    f"Unc `{entry['uncertainty']:.4f}` | Reward `{entry['reward']:+.2f}` | "
                    f"{entry['event']}"
                )

    # ---------------- Auto Run Loop ----------------
    if st.session_state.auto_running and not env.done and not st.session_state.waiting_for_human:
        time.sleep(step_delay)
        execute_ai_step(ensemble, baseline, model_choice, use_governor)
        st.rerun()


if __name__ == "__main__":
    main()
