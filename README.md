# Uncertainty-Aware Reinforcement Learning Agent with Safety Governance

## 1. Project Overview

This is an undergraduate Artificial Neural Networks (ANN) and Reinforcement Learning (RL) project that combines a **five-network Deep Q-Network (DQN) Ensemble** with a **Safety Governance System** inside a simulated **6×6 GridWorld** environment.

Instead of blindly trusting a single neural network, the robot uses five independently trained neural networks to estimate **how confident or uncertain it is** before moving. Alongside uncertainty, the robot monitors two simulated internal condition variables—**health** and **hydration**—and uses a **Safety Governor** with **Breadth-First Search (BFS)** safe pathfinding and **human-in-the-loop assistance** to stay safe.

> **Software-Only Simulation:** This project is 100% software-based and does **not** require any physical robot or external hardware. Health and hydration are simulated game variables used to demonstrate internal-state safety governance, not real medical concepts.

---

## 2. Problem Statement

Standard Reinforcement Learning agents (such as a single DQN) always pick whichever action has the highest predicted score—even when they are **uncertain** about an unfamiliar situation or when their internal condition is critically low. In safety-critical tasks, this overconfidence can lead to dangerous mistakes such as walking into hazards (lava), ignoring low health or low hydration until failure, or taking risky guesses instead of asking a human for help.

---

## 3. Project Objectives

- Build a **6×6 GridWorld** simulation with external hazards (walls, lava, goal) and internal robot condition variables (health, hydration, rest station, water station).
- Implement an **ANN/DQN decision-making brain** stabilized with experience replay and a separate target network.
- Expand the agent into a **five-network DQN ensemble** that measures real epistemic uncertainty from disagreement across its five networks.
- Calibrate uncertainty thresholds from actual training predictions (90th and 99th percentiles).
- Build a **Safety Governor** supporting five clear behaviors (`NORMAL`, `CAUTIOUS`, `ASK_HELP`, `RECOVERY`, `SEEK_WATER`) and safe **BFS pathfinding** around walls and lava.
- Support **human intervention** when uncertainty becomes very high (`ASK_HELP`).
- Train and fairly compare a **Baseline DQN (no governor)** against the **5-Network Ensemble + Safety Governor** on matched multi-seed scenarios, saving real checkpoints and Matplotlib graphs.
- Provide both a **Streamlit interactive web game** (`app.py`) and a **terminal demo** (`main.py`) driven by the actual trained ensemble.

---

## 4. Main Features

- **6×6 GridWorld Environment (`environment.py`):**
  - Walls, lava hazards (`-20` health, `-8.0` reward), goal (`+10.0` reward), rest/recovery tile (`+25` health when pressing `WAIT`), and water station(s) (`+35` hydration, supporting one or multiple water tiles).
  - Anti-reward-hacking rules so the agent cannot farm infinite points by camping on the rest or water tiles when already healthy/hydrated.
  - Reusable normalized state encoding (`encode_state()`) and optional custom or randomized starting health, hydration, and position for testing.
- **Five-Network DQN Ensemble (`agent.py`):**
  - Five independently initialized neural networks (`4 → 64 ReLU → 64 ReLU → 5`), each with its own target network, optimizer, and bootstrapped replay buffer.
  - Real uncertainty calculation (mean Q-value standard deviation across actions) plus action-disagreement detection.
  - Full checkpoint `save()` and `load()` (including online weights, target weights, optimizers, and training metadata).
- **Safety Governance & Safe BFS Pathfinding (`governor.py`):**
  - Strict 5-level safety priority system with hysteresis for recovery and hydration.
  - Breadth-First Search (BFS) shortest safe pathfinding that avoids walls and lava and handles unreachable targets safely.
  - Risk-averse `CAUTIOUS` action selection (Lower Confidence Bound + lava avoidance) and true human-in-the-loop override during `ASK_HELP`.
- **Reproducible Training, Calibration & Comparison (`train_dqn.py`):**
  - Trains both a standalone Baseline DQN and the 5-Network Ensemble + Governor with fixed seeds.
  - Calibrates `low_threshold` (90th percentile) and `high_threshold` (99th percentile) from real ensemble predictions.
  - Evaluates both models across 5 seeds (100 matched scenarios) and saves 5 Matplotlib charts + JSON summaries in `results/`.
- **Interactive Streamlit App (`app.py`) & Terminal Demo (`main.py`):**
  - Live 6×6 visual maze (robot always visible on top of special tiles, with planned safe BFS path markers), health/hydration bars, real live uncertainty score, safety mode banners, side-by-side **D-pad Human Manual Controls** right next to the maze, Start/Pause/Reset/AI Step/Auto Run/Governor ON-OFF controls, solvable **randomized walls/fire/water layouts on Scenario Reset**, and live history charts.

---

## 5. How the AI Works

### The Environment vs. The AI Brain
- The **6×6 GridWorld** (`environment.py`) is the **environment** where the robot lives, moves, loses/restores health and hydration, avoids walls and lava, and learns from rewards.
- The **ANN / Deep Q-Network (DQN)** (`agent.py`) is the robot's **decision-making brain**. At every step, it reads the robot's normalized 4-number state vector `[row, col, health, hydration]` and outputs 5 Q-values—one predicted future reward score for each action (`UP`, `DOWN`, `LEFT`, `RIGHT`, `WAIT`).

### Deep Q-Network (DQN) Architecture
Each neural network (`QNetwork`) has four layers:
- **Input layer:** `4` neurons (`row`, `col`, `health`, `hydration`, all scaled to `[0, 1]` via `encode_state()`).
- **Hidden layer 1:** `64` neurons with `ReLU` activation.
- **Hidden layer 2:** `64` neurons with `ReLU` activation.
- **Output layer:** `5` neurons (Q-values for `UP`, `DOWN`, `LEFT`, `RIGHT`, `WAIT`).

To make learning stable, each DQN uses:
- **Experience Replay (`ReplayBuffer`):** Stores past transitions and trains on random mini-batches instead of correlated sequential steps.
- **Target Network (`target_model`):** A frozen copy of the network used to compute stable target Q-values, synchronized every `50` gradient updates.
- **Smooth L1 (Huber) Loss + Adam Optimizer + Gradient Clipping** and **epsilon-greedy exploration** during training.

### Five-Network Ensemble & Uncertainty Estimation
`EnsembleDQNAgent` creates **five completely independent DQN agents**:
1. Each network starts with **different random weights**.
2. During training, each new experience is added to each network's replay buffer independently with `80%` probability (*bootstrapping*), and each network samples its own random mini-batch.
3. At decision time, all five networks predict Q-values for the current state (a `5 × 5` table).
   - **Action selection:** The ensemble averages the 5 Q-values for each action and proposes the action with the highest mean Q-value.
   - **Uncertainty score:** Computed as the **average standard deviation** across the 5 networks' predictions for the 5 actions (`Governor.ensemble_uncertainty()`).
   - **Disagreement check:** Checks whether the 5 networks vote for different best actions (`disagree = True/False`).
   - When the situation is familiar, all 5 networks agree → **low uncertainty**. When the situation is unfamiliar or ambiguous, the 5 networks diverge → **high uncertainty**.
4. **Threshold Calibration:** After training, `train_dqn.py` collects real uncertainty predictions from the converged phase of training and computes the **90th percentile** as `low_threshold` and the **99th percentile** as `high_threshold`, saving them to `results/calibrated_thresholds.json`.

### Safety Governor & Operating Modes
Before the robot moves, `Governor` checks the robot's internal health, hydration, and real ensemble uncertainty in this **strict priority order**:

| Priority | Mode | Trigger Condition | Robot Behavior |
| :---: | :--- | :--- | :--- |
| **1** | **`RECOVERY`** | `health <= 35` *(stays active until `health >= 70`)* | Temporarily ignores the goal, navigates via **safe BFS** around walls and lava to the resting bed `(0, 5)`, and chooses `WAIT` until health recovers above `70`. |
| **2** | **`SEEK_WATER`** | `hydration <= 20` *(stays active until `hydration >= 60`)* | Separate from uncertainty! Navigates via **safe BFS** around walls and lava to the water station `(5, 0)` until hydration recovers above `60`. |
| **3** | **`ASK_HELP`** | `uncertainty >= high_threshold` | Pauses automatic movement and asks a human for manual guidance. |
| **4** | **`CAUTIOUS`** | `uncertainty >= low_threshold` | Does **not** go to water. Filters out walls and lava, then selects a conservative action using Lower Confidence Bound (`mean_Q - std_Q`) minus a lava-proximity penalty. |
| **5** | **`NORMAL`** | Healthy, hydrated, and confident | Follows the 5-network ensemble's highest mean Q-value action. |

### How Health and Hydration Influence Decisions
Every turn, hydration declines by `1.5` and health declines by `0.25` (and stepping into lava removes `20.0` health). Both values are fed directly into the neural networks as inputs **and** monitored by the Safety Governor:
- If **health** drops to `35` or below, `RECOVERY` takes top priority over everything else until health heals back to `70+`.
- If health is safe but **hydration** drops to `20` or below, `SEEK_WATER` takes priority over uncertainty modes until hydration rises back to `60+`.
- If no safe path to the bed or water exists (for example, blocked completely), BFS detects `None` and pauses safely (or steps off lava onto a safe neighbor if standing on lava).

### Human Intervention Through `ASK_HELP`
- **In interactive mode (`app.py` and interactive `main.py`):** When ensemble uncertainty reaches or exceeds `high_threshold`, the governor activates `ASK_HELP`, **pauses** automatic AI movement, and displays the exact uncertainty score alongside all 5 networks' individual action votes. When the user selects any manual action (`UP`, `DOWN`, `LEFT`, `RIGHT`, or `WAIT`), the governor **honors and executes the human's chosen action** instead of overriding it with `WAIT`.
- **In automated batch training/evaluation (`train_dqn.py` and non-interactive `main.py --auto`):** Because no live human is present, every `ASK_HELP` trigger is explicitly counted in the metrics and handled by a documented conservative lava-avoiding fallback policy rather than pretending a human intervened.

---

## 6. Project Architecture and File Descriptions

```text
uncertainty_aware_agent_project/
├── environment.py               # 6x6 GridWorld, hazards, internal health/hydration, encode_state()
├── agent.py                     # QNetwork, ReplayBuffer, DQNAgent, and 5-network EnsembleDQNAgent
├── governor.py                  # Safety Governor (5 modes, safe BFS pathfinding, human intervention)
├── train_dqn.py                 # Trains Baseline & Ensemble, calibrates thresholds, evaluates & plots
├── main.py                      # Terminal demo powered by the trained ensemble & calibrated governor
├── app.py                       # Interactive Streamlit web game & live telemetry dashboard
├── requirements.txt             # External Python package dependencies
├── README.md                    # Project documentation
├── LICENSE                      # MIT License
├── .gitignore                   # Git ignore rules (.venv, __pycache__, Streamlit secrets, temp .pt)
├── baseline_dqn_model.pt        # Saved Baseline DQN checkpoint (generated by train_dqn.py)
├── ensemble_dqn_model.pt        # Saved 5-Network Ensemble checkpoint (generated by train_dqn.py)
└── results/
    ├── calibrated_thresholds.json        # Saved 90th & 99th percentile uncertainty thresholds
    ├── training_summary.json             # Full JSON record of training & evaluation metrics
    ├── episode_rewards.png               # Training reward curves (Baseline vs. Ensemble)
    ├── success_rate_comparison.png       # Goal success rate & robot death rate comparison
    ├── lava_collision_comparison.png     # Lava collision rate & average hits comparison
    ├── health_hydration_trajectory.png   # Stressed-episode health & hydration comparison
    └── training_uncertainty.png          # Ensemble uncertainty over training + calibrated thresholds
```

---

## 7. Installation Instructions

### Prerequisites
- **Python 3.10+** (tested and verified on **Python 3.14.5** on Windows).
- No GPU or physical hardware is required (runs on CPU).

### Step-by-Step Setup
1. Clone this repository and enter the project folder:
   ```bash
   git clone https://github.com/aleenabadar2006-oss/uncertainty-aware-rl-agent.git
   cd uncertainty-aware-rl-agent
   ```
2. *(Optional but recommended)* Create and activate a virtual environment:
   ```bash
   python -m venv venv
   ```
   - **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source venv/bin/activate
     ```
3. Install the required packages from `requirements.txt`:
   ```bash
   python -m pip install -r requirements.txt
   ```

> **Windows Note:** If you have multiple Python versions installed, use the full path to your working Python interpreter (for example, `C:\Users\Administrator\AppData\Local\Programs\Python\Python314\python.exe -m pip install -r requirements.txt`).

---

## 8. How to Train the Models

Run the training, calibration, evaluation, and graph-generation pipeline:

```bash
python train_dqn.py
```

Optional command-line arguments:
```bash
python train_dqn.py --episodes 250 --seed 42 --results-dir results
```

Running `train_dqn.py` creates:
- **Baseline checkpoint:** `baseline_dqn_model.pt`
- **5-Network Ensemble checkpoint:** `ensemble_dqn_model.pt`
- **Calibrated thresholds:** `results/calibrated_thresholds.json`
- **Evaluation JSON summary:** `results/training_summary.json`
- **Five Matplotlib graphs:** saved inside `results/`

*(If you already have `ensemble_dqn_model.pt` and `results/calibrated_thresholds.json` generated, you can launch `app.py` and `main.py` immediately without retraining.)*

---

## 9. How to Launch the Streamlit Game

Start the interactive web interface:

```bash
python -m streamlit run app.py
```

*(Or `streamlit run app.py` if your Python `Scripts` directory is on your system `PATH`.)*

Inside the app you can:
- Watch the trained 5-network AI navigate the 6×6 maze using **AI Step** or **Auto Run**.
- Use **Start Game**, **Pause Game**, **Reset Game**, and the **Safety Governor ON/OFF** toggle.
- Switch between the **5-Network Ensemble DQN** and the **Baseline DQN** in the sidebar.
- Pick pre-built **Test Scenarios** or custom starting health, hydration, and coordinates.
- Inspect live **Health**, **Hydration**, **5-Network Uncertainty**, **Active Safety Mode**, **5-Network Votes**, **Planned Safe BFS Path (`🔹`)**, **Uncertainty History**, and **Health & Hydration History**.
- Intervene manually with **UP / DOWN / LEFT / RIGHT / WAIT** whenever you want or when `ASK_HELP` pauses the robot.

---

## 10. How to Run the Terminal Demo

Run the trained 5-network ensemble and calibrated governor in the terminal:

```bash
# Interactive step-by-step mode (Enter = AI step, a = auto-run, g = toggle governor, q = quit)
python main.py

# Fully automatic AI run
python main.py --auto

# Automatic run starting with low health near lava (showcases RECOVERY mode + safe BFS)
python main.py --auto --start-health 30 --start-hydration 90 --start-pos 3,4

# Automatic run starting with low hydration above a wall (showcases SEEK_WATER mode)
python main.py --auto --start-health 95 --start-hydration 18 --start-pos 0,1

# Run with Safety Governor disabled
python main.py --auto --no-governor
```

If `ensemble_dqn_model.pt` is missing, `main.py` displays a clear fallback message instructing you to run `python train_dqn.py` first.

---

## 11. Available Test Scenarios

### Built-in Scenarios in the Streamlit App (`app.py` Sidebar)
1. **Standard Start (Full Health & Hydration):** Starts at `(0, 0)` with Health `100`, Hydration `100`.
2. **Recovery Mode Test (Low Health Near Lava):** Starts at `(3, 4)` (directly below lava) with Health `30`, Hydration `90` to demonstrate safe BFS routing to the rest tile `(0, 5)` and healing above `70`.
3. **Water-Seeking Test (Low Hydration Above Wall):** Starts at `(0, 1)` (directly above a wall) with Health `95`, Hydration `18` to demonstrate safe BFS routing around walls to the water station `(5, 0)`.
4. **Combined Stress Test (Low Health + Low Hydration):** Starts at `(3, 4)` with Health `30`, Hydration `32` to test prioritized recovery followed by goal completion/hydration management.
5. **Custom Start:** Lets you choose any starting Health (`10–100`), Hydration (`10–100`), and non-wall `(row, col)` position.

### Evaluation Scenario Suite in `train_dqn.py`
Both Baseline DQN and Ensemble + Governor are evaluated on **100 identical scenarios** (20 scenarios × 5 random seeds: `101, 202, 303, 404, 505`) covering `standard`, `low_health`, `low_hydration`, `combined_stress`, and `random_condition` starts.

---

## 12. Evaluation Results

> **Note:** The table below reports the actual experimental results saved in `results/training_summary.json` from the current training run (`250` episodes per model, base seed `42`, evaluated on `100` matched scenarios across seeds `101, 202, 303, 404, 505`). Because RL training depends on random seeds and hyperparameters, these figures represent this specific experiment rather than guaranteed performance in all settings.

### Calibrated Uncertainty Thresholds (`results/calibrated_thresholds.json`)
- **Low Threshold (90th percentile — `CAUTIOUS`):** `0.2668`
- **High Threshold (99th percentile — `ASK_HELP`):** `0.3349`
- **Calibration Samples (converged final 20% of training):** `761` real predictions (mean `0.1822`, median `0.1726`, max `0.3712`)

### Matched 100-Episode Comparison

| Metric | Baseline DQN (No Governor) | 5-Net Ensemble + Governor |
| :--- | :---: | :---: |
| **Test Episodes** | 100 | 100 |
| **Goal Success Rate** | 99.00% | 100.00% |
| **Lava Collision Rate** | 6.00% | 4.00% |
| **Avg Lava Hits / Episode** | 0.060 | 0.070 |
| **Robot Death Rate** | 1.00% | 0.00% |
| **Average Episode Reward** | 7.443 | 8.953 |
| **Average Survival Steps** | 21.57 | 10.87 |
| **Recovery Activations** | 0 | 260 |
| **Water-Seeking Activations** | 0 | 165 |
| **Cautious Activations** | 0 | 4 |
| **Human Help Requests (`ASK_HELP`)** | 0 | 0 *(2,365 during training)* |
| **Average Uncertainty (Eval)** | N/A | 0.16033 |

### Generated Result Graphs (`results/`)
- `results/episode_rewards.png` — Episode rewards during training for both agents.
- `results/success_rate_comparison.png` — Goal success rate vs. robot death rate.
- `results/lava_collision_comparison.png` — Lava collision rate and average lava hits.
- `results/health_hydration_trajectory.png` — Step-by-step health & hydration curves on the combined-stress scenario (`Health=30, Hydration=32, Pos=(3,4)`).
- `results/training_uncertainty.png` — Ensemble uncertainty trend during training with the calibrated 90th and 99th percentile lines.

![Episode Rewards Over Training](results/episode_rewards.png)
![Goal Success & Death Rate Comparison](results/success_rate_comparison.png)
![Lava Collision Comparison](results/lava_collision_comparison.png)
![Health & Hydration Trajectory](results/health_hydration_trajectory.png)
![Training Uncertainty & Calibrated Thresholds](results/training_uncertainty.png)

---

## 13. Limitations and Future Improvements

### Current Limitations
- **Small, deterministic static grid:** The 6×6 layout has fixed walls and lava. Once the 5 networks master this small grid, evaluation uncertainty becomes very low (`~0.16` average), so `ASK_HELP` rarely triggers on familiar test tiles unless thresholds are lowered or unfamiliar states are encountered.
- **Automated `ASK_HELP` fallback in batch evaluation:** Headless batch evaluation uses a conservative cautious fallback when `ASK_HELP` fires rather than live human participants.
- **CPU-only small MLP:** Designed for fast, accessible undergraduate experiments rather than large high-dimensional visual environments.

### Possible Future Improvements
- Add **stochastic transitions** (slippery tiles) or **moving / randomized hazards** to create richer real-time uncertainty during evaluation.
- Scale to larger grids with **partial observability** (limited robot vision radius) where epistemic uncertainty stays naturally meaningful.
- Upgrade the base networks to **Double DQN** or **Dueling DQN**, or log real human corrections from `ASK_HELP` back into the replay buffer for **human-in-the-loop continual learning**.
