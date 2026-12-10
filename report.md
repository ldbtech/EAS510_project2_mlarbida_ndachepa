## I used AI assistant to build website quickly and fastapi to see the visualization. while RL algorithm and environment built by us totally with bit help in understanding libraries such as tianshou and sb3_contrib ..etc.

## 🚀 Quick Start

Pre-trained models load automatically — no retraining required.

### ⚡ Automatic Setup (Recommended)

From the project root:

```bash
chmod +x run.sh && ./run.sh
```

Automatically installs all dependencies and launches both services.

- **Frontend:** http://localhost:5173
- **Backend:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs

### 🛠️ Manual Setup

**Terminal 1 — Backend**

```bash
cd envir
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 -m uvicorn server:app --port 8000
```

**Terminal 2 — Frontend**

```bash
cd frontend
npm install
npm run dev
```

### 💻 CLI Mode

From `envir/` with the virtual environment activated:

```bash
python3 main.py --help
python3 main.py train
python3 main.py evaluate
python3 main.py play --algorithm ddqn
```

## TRAIN INDIVDUAL AGENTS
``` bash 
python3 main.py train --algorithm double_q
python3 main.py train --algorithm ddqn
python3 main.py train --algorithm ppo
```

### EVAL SAVED MODEL
```bash
python3 main.py evaluate --algorithm random
python3 main.py evaluate --algorithm double_q
python3 main.py evaluate --algorithm ddqn
python3 main.py evaluate --algorithm ppo
```

### reproduction report expirements
```bash
python3 main.py train \
    --size 4 \
    --pool-size 128 \
    --steps 102400 \
    --episodes 1000 \
    --seed 42 \
    --model-dir src/models/4x4 \
    --force
```

Supported agents: `random`, `double_q`, `ddqn`, `ppo`.

Use `--force` with `train` to retrain existing models.

# Overview

In this project we aim to investigate Reinforcement Learning algorithms for solving Sudoku puzzles across different board dimenstions and levels of difficulties. 
In this system we do have generalized python training environment, three reinfocement learning algorithms, a FastAPI Backend and an interactive React Frontend. 

The objective is to evaluate how reinrcement learning agents learn sequential decision making in constraint based environment, with particular attention to learning performance, generalization and scalibility, and of course computaitonal effeciency. 

# Project Objectives: 
- Develop configurable Sudoku environment from scratch 
- integrate the environment with Gymnasiunm by OpenAI for RL. 
- Train and compare double q learning , double deep q network DDQN, Proximal Policy Optimization PPO
- Investigate the effectiveness of action masking in reducing invalid exploration 
- Evaluate agent performance on training and previously unseen puzzles. 
- Investigate the effects of training data diversity, board dimensions, and puzzle difficulty. 
- Provide an interactive interface for visulizing agent decision, training progress, and experimental results. 

# System Architecture

## Environment:

* envir/ — Python Sudoku Environment

* A generalized Sudoku environment supporting configurable board dimensions and numerical symbols.

* Sudoku class with configurable num_cols, num_rows, num_symbols, num_clues, and max_steps.

* Gymnasium-compatible action and observation spaces.

* init_state() — initializes an empty board as a NumPy array.

* calculate_subgrid() — automatically determines compatible subgrid dimensions.

* validate_sudoku() — validates board dimensions, symbols, rows, columns, and subgrids through the RuleEngine.

* rules() — defines the Sudoku environment constraints.

* generate_solution() — generates a valid completed Sudoku board.

* generate_puzzle() — generates solvable puzzles with configurable numbers of clues.

* fill_empty_cell() — applies legal Sudoku placements.

* action() and encode_action() — translate between discrete actions and Sudoku placements.

* action_masks() — identifies locally legal actions.

* is_solved() — detects successful puzzle completion.

* is_dead_end() — detects empty cells with no remaining legal candidates.

* step() — executes an environment transition, calculates rewards, and determines episode termination.

* reset() — initializes a new training or evaluation episode.

* render() — provides a terminal-based visualization of the board.

## Reinrcement learning class: envir/agents/rl_algo.py
* envir/agents/rl_algo.py — Reinforcement Learning Algorithms

* A unified training and evaluation pipeline supporting four agents:

* Random Agent: masked and unmasked random action selection for baseline evaluation.

* Double Q-Learning: tabular reinforcement learning using two sparse Q-tables to reduce Q-value overestimation.

* Double Deep Q-Network (DDQN): neural network-based reinforcement learning implemented using PyTorch and Tianshou, incorporating experience replay, target networks, and epsilon-greedy exploration.

* MaskablePPO: policy-based reinforcement learning implemented using Stable-Baselines3 Contrib, with native action masking.

## The pipeline supports:

    Configurable training interaction budgets.

    Configurable training puzzle pools.

    Action masking during training and inference.

    Training and held-out puzzle evaluation.

    Exclusion of identical training boards from held-out evaluation.

    Model checkpoint saving and loading.

    Inference without retraining.

    JSON-based experimental result export.

## `envir/models/` — Model Checkpoints

Trained models are stored independently for each experimental configuration.

| Algorithm | Checkpoint |
| :--- | :--- |
| Double Q-Learning | `double_q.npz` |
| Double DQN | `ddqn.pt` |
| MaskablePPO | `ppo.zip` |
| Evaluation results | `evaluation.json` |

# SETUP 
## envir/main.py — Command-Line Interface

- The command-line interface provides three execution modes:

- train — trains and saves reinforcement learning agents.

- evaluate — loads existing checkpoints and evaluates agent performance.

- play — visualizes an agent solving an individual Sudoku puzzle.

- Example commands:

```bash
python3 main.py train
python3 main.py evaluate
python3 main.py play --algorithm ddqn
```

- Training configurations can be customized:

```bash 
python3 main.py train \
    --size 9 \
    --num-clues 65 \
    --pool-size 1024 \
    --steps 102400 \
    --episodes 1000 \
    --model-dir models/experiments/9x9_clues_65
```

## envir/test/ — Environment Testing

### The testing framework validates:

    Board initialization and dimensions.

    Row, column, and subgrid constraints.

    Invalid and out-of-range symbols.

    Non-integer board values.

    Rectangular board validation.

    Gymnasium environment compatibility.

    Action space dimensions.

    Puzzle generation.

    Random agent performance with and without action masking.

# Backend and FRONTEND SETUP

# envir/server.py — FastAPI Backend

The backend connects the Python reinforcement learning system to the frontend through a REST API.

Features include:

    Sudoku puzzle generation.

    Sudoku hints and move validation.

    Agent action inference using saved model checkpoints.

    Model registry and checkpoint selection.

    Background training jobs.

    Live training progress and performance metrics.

    Evaluation result retrieval.

The backend follows the same JSON interface as the mock implementation, allowing the frontend to switch between offline and backend-connected execution. (IF THERE IS NO BACKEND RUNNING IT WILL RUN MOCK RESULTS)

## frontend/ — Interactive Web Application

Built using React, TypeScript, Tailwind CSS, and Vite.

Solve

    Select Sudoku board dimensions and difficulty.

    Select Double Q-Learning, DDQN, or PPO.

    Watch the selected agent solve a Sudoku puzzle step by step.

    Visualize agent decisions and puzzle progression.

Race

    Compare all three reinforcement learning agents on a shared Sudoku puzzle.

    Visualize relative progress through live comparison charts.

    Supports simulated race previews.

Performance

    Compare success rates, cumulative rewards, dead-end rates, and average episode lengths.

    Visualize training and held-out evaluation results.

    Display algorithm comparisons and training curves.

    Retrieve real experimental results through the FastAPI backend.

Train

    Configure and launch reinforcement learning training experiments.

    Monitor training progress, reward curves, exploration rates, and execution logs.

    Cancel training jobs and manage active model checkpoints.

    Requires the FastAPI backend.

Backend Integration

    SudokuBackend interface with mock and HTTP implementations.

    Offline visualization and simulated functionality through the mock backend.

    Real model inference, experimental results, and training through the FastAPI backend.

## 📊 Experimental Results

All learned agents were trained using a budget of **102,400** environment interactions per experimental configuration. RUN ON MACBOOK 8GB M1 CHIP. Also ability to change the training episodes to any number using frontend as long as your computer allow it.

### 🧩 Held-Out Puzzle Success Rates

| Algorithm | 4×4 (128 puzzles) | 4×4 (1,024 puzzles) | 9×9 (40 clues) | 9×9 (65 clues) |
| :--- | :---: | :---: | :---: | :---: |
| 🎲 **Random (Masked)** | 45.0% | 44.7% | **0.1%** | 53.7% |
| 📈 **Double Q-Learning** | 46.3% | 43.9% | **0.1%** | 53.7% |
| 🧠 **DDQN** | **55.5%** | **68.0%** | 0.0% | 56.0% |
| 🤖 **MaskablePPO** | 53.0% | 66.1% | 0.0% | **56.8%** |

> 💡 **Key Takeaway:** **DDQN** achieves the highest success rate on 4×4 Sudoku boards (up to **68.0%**), while **MaskablePPO** leads on dense 9×9 puzzles (**56.8%**).

## 🔍 Key Findings

- 🛡️ **Action Masking Eliminated Invalid Moves:** Completely prevented illegal placements, compared to **~88–90%** invalid moves during unmasked random exploration.
- 📊 **Tabular Memorization vs. Generalization:** Tabular Double Q-Learning achieved high success rates on familiar puzzles but struggled to generalize to unseen boards. OVERFITTING 
- 📈 **Dataset Scaling Boosted Neural Agents:** Expanding the training puzzle pool from **128 to 1,024** improved held-out success rates by **+12.5** percentage points for DDQN and **+13.1** percentage points for MaskablePPO.
- 🧠 **Neural Advantage on 4×4 Boards:** Deep reinforcement learning agents generalized substantially better than tabular Double Q-Learning across 4×4 experiments.
- 🧱 **Dimensionality & Horizon Bottleneck:** Increasing board dimensions and the total number of required placements sharply reduced agent completion rates.
- 🧩 **Clue Density Impact on 9×9:** Reducing empty cells in 9×9 Sudoku from **41 to 16** significantly improved puzzle completion rates across all agents.

## 🛠️ Technologies

| Component | Technology |
| :--- | :--- |
| 💻 **Programming Language** | Python, TypeScript |
| 🎮 **RL Environment** | Gymnasium |
| 📊 **Tabular Reinforcement Learning** | NumPy |
| 🧠 **Deep Reinforcement Learning** | PyTorch, Tianshou |
| 🤖 **Policy Optimization** | Stable-Baselines3 Contrib |
| ⚙️ **Backend** | FastAPI |
| 🎨 **Frontend** | React, Tailwind CSS, Vite |
| 💾 **Model Persistence** | NumPy, PyTorch, SB3 Checkpoints |
| 📁 **Experimental Results** | JSON |


## 🥺 Current Limitations

- 🔒 **No Undos or Backtracking:** Sudoku placements are irreversible; once an agent makes a strategically wrong move, it cannot backtrack.
- 🎲 **Non-Unique Solutions:** Generated puzzles are guaranteed to have at least one valid solution, though uniqueness is not guaranteed.
- 🏗️ **Restricted Board Generation:** The current puzzle generator draws from a limited family of completed boards rather than the full combinatorial space.
- 📐 **Fixed Input/Output Dimensions:** Neural network architectures are tied to rigid grid dimensions, requiring separate models for 4×4 and 9×9 boards.
- 🌱 **Single-Seed Training:** All experimental configurations were evaluated using a single random training seed.
- 🧪 **Varying Evaluation Splits:** Held-out test puzzle sets may differ across training-pool configurations.
- 🧮 **No Classical Baselines:** Traditional constraint-solving algorithms (e.g., backtracking search, Algorithm X) have not yet been included as comparative baselines.
- 🧩 **9×9 Scaling Bottleneck:** Agent completion rates on sparse, more challenging 9×9 Sudoku puzzles remain limited.

## 😊 Current Limitations & Room to Grow

- ✨ **Single-Pass Decision Making:** Sudoku placements are currently irreversible, challenging agents to get it right on the first try without backtracking.
- 📐**Multi-Solution Flexibility:** Generated puzzles are guaranteed to have at least one valid solution, though uniqueness is not yet enforced.
- 🌱 **Focused Board Family:** The current puzzle generator draws from a curated family of completed boards, leaving room to expand into broader puzzle distributions.
- 📐 **Size-Specific Architectures:** Neural networks currently use fixed input and output dimensions, utilizing dedicated models for each board size.
- 🎯 **Single-Seed Runs:** Experiments were conducted using a single training seed per configuration, creating a clean baseline for future multi-seed variance studies.
- 🧪 **Configuration-Specific Test Sets:** Held-out puzzle sets may vary across different training-pool configurations.
- 🧭 **Pure RL Focus:** Classical constraint-solving algorithms have not yet been included as comparative baselines, keeping the focus strictly on learned policies.
- 🚀 **9×9 Frontier:** Performance on challenging 9×9 Sudoku puzzles offers an exciting next frontier for scaling up training and architectures.

