import sys
from pathlib import Path
import argparse
import json
from collections import deque
from collections.abc import Callable
from time import perf_counter
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

from envir import Sudoku
from gymnasium.utils.env_checker import check_env
import numpy as np
import gymnasium as gym 
from functools import partial

# deep q neural network partt 
import torch
import tianshou as ts
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy, DQN
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.trainer import OffPolicyTrainerParams
from tianshou.highlevel.params.algorithm_params import DQNParams
from tianshou.utils.net.common import Net

# PPO algorithm
from sb3_contrib import MaskablePPO



class TrainingCancelled(Exception):
    """Raised when an API training job is cancelled mid-run."""


# Receives training progress events, e.g. {"step": 1000, "episodes": 12, ...}.
# The CLI passes None (plain prints); the FastAPI server streams these to the UI.
ProgressFn = Callable[[dict[str, Any]], None]

# Checkpoint filenames per algorithm. Single source of truth for train/load,
# the model registry, and the frontend's agent list.
CHECKPOINT_FILES = {
    "double_q": "double_q.npz",
    "ddqn": "ddqn.pt",
    "ppo": "ppo.zip",
}


# puzzle pool to train on.
class PuzzlePool(gym.Wrapper):
    def __init__(self, env, boards, seed):
        super().__init__(env)
        self.boards = boards
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        board = self.boards[int(self.rng.integers(len(self.boards)))]
        return self.env.reset(seed=seed, options={"board": board.copy()})

    def action_masks(self):
        return self.env.action_masks()

class MaskedObservation(gym.ObservationWrapper):

    def __init__(self, env):

        super().__init__(env)

        self.observation_space = gym.spaces.Dict({
            "obs": env.observation_space,
            "mask": gym.spaces.MultiBinary(
                int(env.action_space.n)
            )
        })

    def observation(self, observation):

        return {
            "obs": observation,
            "mask": self.env.action_masks().astype(np.int8)
        }
class RLAlgorithms:
    names = ("double_q", "ddqn", "ppo")

    def __init__(self, size=4, seed=42, pool_size = 128, num_clues = None, model_dir = None):
        self.size = int(size)
        self.seed = int(seed)
        self.pool_size = int(pool_size)
        self.num_clues = self.size ** 2 // 2 if num_clues is None else int(num_clues)
        if self.pool_size < 1:
            raise ValueError("pool_size must be positive")

        self.model_dir = Path(model_dir) if model_dir is not None else ROOT /"models" / f"{size}x{size}" # path to save the model

        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.config = {
            "size": self.size,
            "seed": self.seed,
            "pool_size": self.pool_size,
            "num_clues": self.num_clues
        }

        config_path = self.model_dir / "config.json"

        if config_path.exists():
            existing = json.loads(config_path.read_text())
            if existing != self.config:
                mismatched = ", ".join(
                    f"{key}={existing.get(key)} (requested {value})"
                    for key, value in self.config.items()
                    if existing.get(key) != value
                )
                raise ValueError(
                    f"{self.model_dir} was trained with different settings: "
                    f"{mismatched}. Match them or train into a new model_dir."
                )

        config_path.write_text(json.dumps(self.config, indent=2))

        env = self.make_env()

        self.num_actions = int(env.action_space.n)
        self.shape = env.observation_space.shape
        self.dtype = env.observation_space.dtype

        self.boards = [env.reset(seed=10000 + self.seed + i)[0] for i in range(self.pool_size)]
        self.train_keys = {
                board.tobytes() for board in self.boards
        } # so no duplicate between tests and training sets.
        env.close()


    def make_env(self, training = False):
        env = Sudoku(
            num_rows = self.size, num_cols = self.size, num_symbols = self.size,
            num_clues = self.num_clues, render_mode = "ansi"
        )

        return PuzzlePool(env, self.boards, self.seed) if training else env 

    def checkpoint(self, name: str) -> Path:

        if name not in CHECKPOINT_FILES:
            raise ValueError(
                f"Unknown algorithm '{name}'. "
                f"Available algorithms: {list(CHECKPOINT_FILES)}"
            )

        return self.model_dir / CHECKPOINT_FILES[name]
    @staticmethod
    def greedy(values, mask, rnpg):
        legal = np.flatnonzero(mask)

        if not legal.size:
            raise ValueError("no legal actions found")

        scores = values[legal]
        return int(rnpg.choice(legal[scores == scores.max()]))

    """ [Basic neural network] """

    def train_double_q(self, timestamp=102400, *, progress: ProgressFn | None = None,
                       should_stop: Callable[[], bool] | None = None):
        env = self.make_env(training=True)
        rng = np.random.default_rng(self.seed)

        qa, qb = {}, {} # q tables we need two tables for doubly Q Learning

        zero = np.zeros(self.num_actions, dtype=np.float32)
        state, info = env.reset()

        episodes = 0
        episode_reward = 0.0
        recent_rewards: deque[float] = deque(maxlen=50)
        report_every = max(1, timestamp // 50)

        def report(step: int, epsilon: float) -> None:
            if progress is None:
                return
            progress({
                "algorithm": "double_q",
                "step": step,
                "steps_total": timestamp,
                "episodes": episodes,
                "epsilon": epsilon,
                "mean_reward": (sum(recent_rewards) / len(recent_rewards)
                                if recent_rewards else None),
                "q_states": len(qa) + len(qb),
            })

        for step in range(timestamp):
            key = state.tobytes()
            a_values = qa.get(key, zero)
            b_values = qb.get(key, zero)

            epsilon = max(0.05, 1.0 - 0.95 * step / max(1, timestamp * 0.8))

            mask = info["action_mask"]

            if rng.random() < epsilon:
                action = int(rng.choice(np.flatnonzero(mask)))

            else:
                action = self.greedy(a_values + b_values, mask, rng)

            next_state, reward, terminated, trunicated, next_info = env.step(action)

            primary, secondary = (qa, qb) if rng.random() < 0.5 else (qb, qa)

            values = primary.setdefault(key, zero.copy())

            target = float(reward)

            next_key = next_state.tobytes()

            if not terminated:
                best = self.greedy(primary.get(next_key, zero), next_info["action_mask"], rng)
                target += 0.99 * secondary.get(next_key, zero)[best]

            values[action] += 0.1 * (target - values[action])
            state, info = next_state, next_info
            episode_reward += float(reward)
            if terminated or trunicated:
                episodes += 1
                recent_rewards.append(episode_reward)
                episode_reward = 0.0
                state, info = env.reset()

            if (step + 1) % 10000 == 0:
                print(f"Double Q | steps={step + 1} | episodes={episodes} | epsilon={epsilon:.3f}")

            if (step + 1) % report_every == 0 or step + 1 == timestamp:
                if should_stop is not None and should_stop():
                    env.close()
                    raise TrainingCancelled("double_q training cancelled")
                report(step + 1, epsilon)

        env.close()
        keys = sorted(qa.keys() | qb.keys())
        boards = np.stack([np.frombuffer(k, dtype=self.dtype).reshape(self.shape) for k in keys])
        np.savez_compressed(self.checkpoint("double_q"), boards=boards,
                            qa=np.stack([qa.get(k, zero) for k in keys]),
                            qb=np.stack([qb.get(k, zero) for k in keys]))

        return qa, qb

    """ [DEEP Q NEURAL NETWORK] """
    def build_ddqn_network(self):
        return Net(state_shape=self.shape, action_shape=self.num_actions, hidden_sizes=(128, 128))

    ## i commented this so may be understandable how it works.
    def decay_ddqn_epsilon(
        self,
        epoch,
        env_step,
        *,
        policy,
        timesteps,
        progress: ProgressFn | None = None,
        should_stop: Callable[[], bool] | None = None):

        # Gradually decrease exploration as training progresses.
        # Epsilon reaches 0.05 after 80% of the training budget.

        epsilon = max(
            0.05,
            1.0 - 0.95 * env_step / max(1, timesteps * 0.8)
        )
        policy.set_eps_training(epsilon)
        if should_stop is not None and should_stop():
            raise TrainingCancelled("ddqn training cancelled")
        if progress is not None:
            progress({
                "algorithm": "ddqn",
                "epoch": epoch,
                "step": env_step,
                "steps_total": timesteps,
                "epsilon": epsilon,
            })
    def train_ddqn(self, timesteps: int = 102400, *, progress: ProgressFn | None = None,
                   should_stop: Callable[[], bool] | None = None):
        if timesteps <= 0:
            raise ValueError("Training timesteps must be positive")

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Initialize the Sudoku environment with action masking.
        # The agent can only select locally valid Sudoku placements.
        env = MaskedObservation(
            self.make_env(training=True)
        )

        # Initialize the neural network that approximates Q(s, a).
        net = self.build_ddqn_network()

        # Define Double DQN hyperparameters.
        params = DQNParams(
            lr=0.001,
            gamma=0.99,
            target_update_freq=500,
            eps_training=1.0,
            eps_inference=0.0,
            is_double=True
        )

        # Initialize the policy responsible for action selection During training, epsilon-greedy exploration is enabled.
        # During inference, the policy selects the highest-valued legal action.
        policy = DiscreteQLearningPolicy(
            model=net,
            action_space=env.action_space,
            observation_space=env.observation_space,
            eps_training=params.eps_training,
            eps_inference=params.eps_inference
        )

        # Initialize Double DQN with the Adam optimizer. The online network selects the best future action,
        # while the target network evaluates that action.
        algorithm = DQN(
            policy=policy,
            optim=AdamOptimizerFactory(lr=params.lr),
            gamma=params.gamma,
            target_update_freq=params.target_update_freq,
            is_double=params.is_double
        )

        # Store previous environment interactions for experience replay. Each experience contains state, action, reward and next state,
        # along with termination information.
        replay_buffer = ts.data.ReplayBuffer(20000)

        # Collect experiences by interacting with the Sudoku environment.
        collector = ts.data.Collector(
            algorithm,
            env,
            replay_buffer,
            exploration_noise=True
        )

        # Configure the exploration schedule without a nested function.
        exploration_schedule = partial(
            self.decay_ddqn_epsilon,
            policy=policy,
            timesteps=timesteps,
            progress=progress,
            should_stop=should_stop,
        )

        # Divide the training budget into complete epochs.
        epoch_steps = min(10240, timesteps)

        while timesteps % epoch_steps:
            epoch_steps //= 2

        # Determine the number of environment interactions collected
        # before performing gradient updates.
        collection_steps = min(64, epoch_steps)

        while epoch_steps % collection_steps:
            collection_steps //= 2

        # Configure the off-policy training process.
        trainer_params = OffPolicyTrainerParams(
            training_collector=collector,
            max_epochs=timesteps // epoch_steps,
            epoch_num_steps=epoch_steps,
            collection_step_num_env_steps=collection_steps,
            batch_size=64,
            update_step_num_gradient_steps_per_sample=0.25,
            training_fn=exploration_schedule,
            test_in_training=False
        )

        try:

            # Train the online and target networks through experience replay.
            algorithm.run_training(trainer_params)

            # Save the trained online network for future inference
            torch.save(
                net.state_dict(),
                self.checkpoint("ddqn")
            )

        finally:
            collector.close()

        return net.eval()

    """ [ppo] """
    def train_ppo(self, timesteps=102400, *, progress: ProgressFn | None = None,
                  should_stop: Callable[[], bool] | None = None):
        from stable_baselines3.common.callbacks import BaseCallback

        class _ProgressCallback(BaseCallback):
            def __init__(self) -> None:
                super().__init__()
                self.cancelled = False

            def _on_step(self) -> bool:
                if should_stop is not None and should_stop():
                    self.cancelled = True
                    return False
                return True

            def _on_rollout_end(self) -> None:
                if progress is None:
                    return
                infos = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
                mean_reward = (sum(d["r"] for d in infos) / len(infos)) if infos else None
                mean_length = (sum(d["l"] for d in infos) / len(infos)) if infos else None
                progress({
                    "algorithm": "ppo",
                    "step": self.num_timesteps,
                    "steps_total": timesteps,
                    "mean_reward": mean_reward,
                    "mean_ep_length": mean_length,
                })

        env = self.make_env(training=True)
        model = MaskablePPO("MlpPolicy", env, learning_rate=0.0003, gamma=0.99,
                            n_steps=512, batch_size=64, policy_kwargs={"net_arch": [128, 128]},
                            seed=self.seed, device="cpu", verbose=1)
        callback = _ProgressCallback()
        try:
            model.learn(total_timesteps=timesteps, callback=callback)
            if callback.cancelled:
                raise TrainingCancelled("ppo training cancelled")
            model.save(str(self.checkpoint("ppo")))
        finally:
            env.close()
        return model


    def train(self, name, timesteps=102400, force=False, *,
              progress: ProgressFn | None = None,
              should_stop: Callable[[], bool] | None = None):
        if timesteps <= 0 or timesteps % 512:
            raise ValueError("timesteps must be a positive multiple of 512")
        if self.checkpoint(name).exists() and not force:
            print(f"Loading existing {name}: {self.checkpoint(name)}")
            return self.load(name)
        start = perf_counter()
        model = getattr(self, f"train_{name}")(
            timesteps, progress=progress, should_stop=should_stop)
        print(f"Saved {name} | elapsed={perf_counter() - start:.1f}s | {self.checkpoint(name)}")
        return model

    def load(self, name):
        path = self.checkpoint(name)
        if not path.exists():
            raise FileNotFoundError(f"Train {name} first: {path}")
        if name == "double_q":
            with np.load(path, allow_pickle=False) as data:
                keys = [board.tobytes() for board in data["boards"]]
                return dict(zip(keys, data["qa"])), dict(zip(keys, data["qb"]))
        if name == "ddqn":
            import torch
            net = self.build_ddqn_network()
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            return net.eval()
        from sb3_contrib import MaskablePPO
        return MaskablePPO.load(str(path), device="cpu")

    
    def predict(self, name, model, state, mask, rng):
        return predict_with(name, model, state, mask, rng, self.num_actions)

    def evaluation_boards(self, episodes, held_out=True):
        if not held_out:
            return self.boards[:episodes]
        env = self.make_env()
        boards = []
        seen = set(self.train_keys)
        seed = 42
        while len(boards) < episodes:
            board, _ = env.reset(seed=seed)
            seed += 1
            key = board.tobytes()
            if key not in seen:
                seen.add(key)
                boards.append(board)
            if seed > 42 + max(10000, episodes * 100):
                env.close()
                raise ValueError("Not enough distinct evaluation boards for this configuration")
        env.close()
        return boards

    def evaluate(self, name, model=None, episodes=1000, held_out=True):
        if name != "random" and model is None:
            model = self.load(name)
        boards = self.evaluation_boards(episodes, held_out)
        if not boards:
            raise ValueError("episodes must be positive")
        env = self.make_env()
        rng = np.random.default_rng(self.seed)
        rewards, steps = [], []
        solved = dead_ends = truncated_count = invalid = 0
        start = perf_counter()
        for board in boards:
            state, info = env.reset(options={"board": board.copy()})
            terminated = truncated = False
            total = count = 0
            while not (terminated or truncated):
                action = self.predict(name, model, state, info["action_mask"], rng)
                state, reward, terminated, truncated, info = env.step(action)
                total += reward
                count += 1
                invalid += int(not info["valid_move"])
            rewards.append(total)
            steps.append(count)
            solved += int(info["solved"])
            dead_ends += int(info["dead_end"])
            truncated_count += int(truncated)
        env.close()
        return {"algorithm": name, "split": "held_out" if held_out else "training",
                "episodes": len(boards), "solved": solved, "dead_ends": dead_ends,
                "truncated": truncated_count, "success_rate": solved / len(boards),
                "average_reward": float(np.mean(rewards)), "average_steps": float(np.mean(steps)),
                "invalid_move_rate": invalid / sum(steps), "evaluation_seconds": perf_counter() - start}


    def play(self, name, seed=42):
        model = None if name == "random" else self.load(name)
        env = self.make_env()
        rng = np.random.default_rng(self.seed)
        state, info = env.reset(seed=seed)
        print("Initial board:\n" + env.render())
        terminated = truncated = False
        total = 0
        while not (terminated or truncated):
            action = self.predict(name, model, state, info["action_mask"], rng)
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
        print("Final board:\n" + env.render())
        print(f"Solved: {info['solved']} | Dead end: {info['dead_end']} | Reward: {total}")
        env.close()


def predict_with(name, model, state, mask, rng, num_actions):
    """Greedy inference shared by training-time eval and the API server."""
    if name == "random":
        return int(rng.choice(np.flatnonzero(mask)))
    if name == "double_q":
        qa, qb = model
        zero = np.zeros(num_actions, dtype=np.float32)
        key = state.tobytes()
        return RLAlgorithms.greedy(qa.get(key, zero) + qb.get(key, zero), mask, rng)
    if name == "ddqn":
        import torch
        with torch.inference_mode():
            values, _ = model(np.expand_dims(state, 0))
        return RLAlgorithms.greedy(values[0].cpu().numpy(), mask, rng)
    action, _ = model.predict(np.asarray(state), action_masks=mask, deterministic=True)
    return int(np.asarray(action).item())


class Predictor:
    """Checkpoint-only inference. No puzzle pool, no training state."""

    def __init__(self, name, model, num_actions):
        self.name = name
        self.model = model
        self.num_actions = num_actions

    def predict(self, state, mask, rng):
        return predict_with(self.name, self.model, state, mask, rng, self.num_actions)


def load_predictor(name: str, model_dir: Path, size: int) -> Predictor:
    """Load one checkpoint for API inference without building a training pool."""
    if name not in CHECKPOINT_FILES:
        raise ValueError(f"Unknown algorithm '{name}'. Available: {list(CHECKPOINT_FILES)}")
    path = Path(model_dir) / CHECKPOINT_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint for {name} in {model_dir}")
    num_actions = int(size ** 3)
    if name == "double_q":
        with np.load(path, allow_pickle=False) as data:
            keys = [board.tobytes() for board in data["boards"]]
            model = dict(zip(keys, data["qa"])), dict(zip(keys, data["qb"]))
        return Predictor(name, model, num_actions)
    if name == "ddqn":
        import torch
        net = Net(state_shape=(size, size), action_shape=num_actions,
                  hidden_sizes=(128, 128))
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return Predictor(name, net.eval(), num_actions)
    from sb3_contrib import MaskablePPO
    return Predictor(name, MaskablePPO.load(str(path), device="cpu"), num_actions)