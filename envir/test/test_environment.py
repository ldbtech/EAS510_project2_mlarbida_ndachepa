import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envir import Sudoku
from gymnasium.utils.env_checker import check_env
import numpy as np
"""
env = Sudoku(
    num_rows=9,
    num_cols=9,
    num_symbols=9,
    num_clues=40,
    max_steps=300,
    render_mode="ansi"
)

check_env(env)

state, info = env.reset(seed=42)

print("Initial board:")
print(env.render())

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)
print("Subgrid:", env.subgrid)
print("Valid actions:", info["action_mask"].sum())
"""

# random rl agent
"""
env = Sudoku(
    num_rows=4,
    num_cols=4,
    num_symbols=4,
    num_clues=8,
    max_steps=100,
    render_mode="ansi"
)

state, info = env.reset(seed=42)

rng = np.random.default_rng(42)

terminated = False
truncated = False
total_reward = 0

print("Initial board:")
print(env.render())

while not terminated and not truncated:

    valid_actions = np.flatnonzero(
        info["action_mask"]
    )

    action_id = rng.choice(valid_actions)

    state, reward, terminated, truncated, info = env.step(
        action_id
    )

    total_reward += reward

print("\nFinal board:")
print(env.render())

print("\nTotal reward:", total_reward)
print("Steps:", info["steps"])
print("Solved:", info["solved"])
print("Dead end:", info["dead_end"])

"""

"test different sizes"
sizes = [4, 6, 9, 12, 16, 25]

for size in sizes:

    env = Sudoku(
        num_rows=size,
        num_cols=size
    )

    state, info = env.reset(seed=42)

    print(
        f"Board: {state.shape} | "
        f"Subgrid: {env.subgrid} | "
        f"Actions: {env.action_space.n} | "
        f"Valid: {env.validate_sudoku(state)}"
    )

# no time to evaluate random agent over 1000 episodes before start building rl system

def evaluate_random_agent(
        size: int = 4,
        episodes: int = 1000,
        masked: bool = True,
        seed: int = 42):

    env = Sudoku(
        num_rows=size,
        num_cols=size
    )

    rng = np.random.default_rng(seed)

    rewards = []
    steps = []
    solved_count = 0
    dead_end_count = 0
    truncated_count = 0
    invalid_moves = 0

    for episode in range(episodes):

        state, info = env.reset(seed=seed + episode)

        terminated = False
        truncated = False
        total_reward = 0
        total_steps = 0

        while not terminated and not truncated:

            if masked:
                valid_actions = np.flatnonzero(
                    info["action_mask"]
                )
                action_id = int(rng.choice(valid_actions))

            else:
                action_id = int(
                    rng.integers(env.action_space.n)
                )

            state, reward, terminated, truncated, info = (
                env.step(action_id)
            )

            total_reward += reward
            total_steps += 1
            invalid_moves += int(not info["valid_move"])

        rewards.append(total_reward)
        steps.append(total_steps)

        solved_count += int(info["solved"])
        dead_end_count += int(info["dead_end"])
        truncated_count += int(truncated)

    results = {
        "board_size": size,
        "episodes": episodes,
        "masked": masked,
        "solved": solved_count,
        "dead_ends": dead_end_count,
        "truncated": truncated_count,
        "success_rate": solved_count / episodes,
        "average_reward": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "average_steps": float(np.mean(steps)),
        "invalid_move_rate": invalid_moves / sum(steps)
    }

    env.close()

    return results


if __name__ == "__main__":

    for size in [4, 6, 9]:

        for masked in [True, False]:

            results = evaluate_random_agent(
                size=size,
                episodes=1000,
                masked=masked
            )

            print("\n" + "=" * 40)

            for key, value in results.items():
                print(f"{key}: {value}")