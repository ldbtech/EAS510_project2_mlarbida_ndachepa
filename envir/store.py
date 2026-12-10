"""Server-side state: puzzle store, model registry, predictor cache.

The registry scans ``models/`` for training outputs (config.json, checkpoints,
evaluation.json) and remembers which model dir is active per board size, so the
UI can switch between experiments and the agent endpoints serve the selected
checkpoints.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.rl_algo import CHECKPOINT_FILES, Predictor, load_predictor

# Only sizes with trained checkpoints are playable.
SUPPORTED_SIZES: dict[int, tuple[int, int]] = {
    4: (2, 2),
    6: (2, 3),
    9: (3, 3),
}

AGENT_CATALOG = (
    {"id": "double_q", "label": "Double Q",
     "blurb": "Tabular double Q-learning baseline.",
     "checkpoint": CHECKPOINT_FILES["double_q"]},
    {"id": "ddqn", "label": "Double DQN",
     "blurb": "Deep Q-network with a target net.",
     "checkpoint": CHECKPOINT_FILES["ddqn"]},
    {"id": "ppo", "label": "Maskable PPO",
     "blurb": "Policy-gradient with action masking.",
     "checkpoint": CHECKPOINT_FILES["ppo"]},
)


@dataclass
class PuzzleRecord:
    puzzle_id: str
    size: int
    difficulty: str
    puzzle: list[list[int]]
    solution: list[list[int]]
    created_at: float = field(default_factory=time.time)


class PuzzleStore:
    """puzzleId -> solution, so moves/hints/grading work like the mock did."""

    def __init__(self, limit: int = 50) -> None:
        self._lock = threading.Lock()
        self._puzzles: dict[str, PuzzleRecord] = {}
        self._limit = limit

    def new(self, size: int, difficulty: str, puzzle: list[list[int]],
            solution: list[list[int]]) -> PuzzleRecord:
        record = PuzzleRecord(
            puzzle_id=f"srv-{uuid.uuid4().hex[:12]}",
            size=size, difficulty=difficulty, puzzle=puzzle, solution=solution,
        )
        with self._lock:
            self._puzzles[record.puzzle_id] = record
            while len(self._puzzles) > self._limit:
                oldest = next(iter(self._puzzles))
                del self._puzzles[oldest]
        return record

    def get(self, puzzle_id: str | None) -> PuzzleRecord | None:
        if not puzzle_id:
            return None
        with self._lock:
            return self._puzzles.get(puzzle_id)


@dataclass
class ModelInfo:
    id: str  # relative posix path under models/, e.g. "4x4" or "experiments/pool_1024"
    size: int
    pool_size: int
    num_clues: int
    seed: int
    checkpoints: dict[str, bool]
    has_evaluation: bool
    has_config: bool
    active: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "size": self.size, "pool_size": self.pool_size,
            "num_clues": self.num_clues, "seed": self.seed,
            "checkpoints": self.checkpoints,
            "has_evaluation": self.has_evaluation,
            "has_config": self.has_config, "active": self.active,
        }


class ModelRegistry:
    def __init__(self, models_root: Path) -> None:
        self.models_root = models_root
        self.models_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._active: dict[str, str] = {}  # str(size) -> model dir id
        self._predictors: dict[tuple[int, str, str], Predictor] = {}
        self._load_active()

    # -- active model selection -----------------------------------------

    def _active_path(self) -> Path:
        return self.models_root / "active.json"

    def _load_active(self) -> None:
        try:
            data = json.loads(self._active_path().read_text())
            if isinstance(data, dict):
                self._active = {str(k): str(v) for k, v in data.items()}
        except (FileNotFoundError, json.JSONDecodeError):
            self._active = {}

    def _save_active(self) -> None:
        self._active_path().write_text(json.dumps(self._active, indent=2))

    def default_id(self, size: int) -> str:
        return f"{size}x{size}"

    def resolve(self, size: int) -> Path:
        """Directory serving inference for `size` (active or default)."""
        with self._lock:
            model_id = self._active.get(str(size), self.default_id(size))
        return self.models_root / model_id

    def set_active(self, size: int, model_id: str) -> Path:
        target = (self.models_root / model_id).resolve()
        root = self.models_root.resolve()
        if root not in target.parents and target != root:
            raise ValueError("model_dir must stay inside models/")
        config_path = target / "config.json"
        if not config_path.exists():
            raise ValueError(f"{model_id} has no config.json (not a trained model dir)")
        config = json.loads(config_path.read_text())
        if int(config.get("size", -1)) != int(size):
            raise ValueError(
                f"{model_id} was trained for size {config.get('size')}, not {size}")
        with self._lock:
            self._active[str(size)] = model_id
            self._save_active()
            self._predictors = {
                k: v for k, v in self._predictors.items() if k[0] != int(size)}
        return target

    # -- scanning --------------------------------------------------------

    def scan(self) -> list[ModelInfo]:
        with self._lock:
            active = dict(self._active)
        infos: list[ModelInfo] = []
        if not self.models_root.exists():
            return infos
        for config_path in sorted(self.models_root.rglob("config.json")):
            if "jobs" in config_path.parts:
                continue
            model_dir = config_path.parent
            model_id = model_dir.relative_to(self.models_root).as_posix()
            try:
                config = json.loads(config_path.read_text())
            except json.JSONDecodeError:
                continue
            size = int(config.get("size", 0))
            infos.append(ModelInfo(
                id=model_id, size=size,
                pool_size=int(config.get("pool_size", 0)),
                num_clues=int(config.get("num_clues", 0)),
                seed=int(config.get("seed", 0)),
                checkpoints={
                    name: (model_dir / fname).exists()
                    for name, fname in CHECKPOINT_FILES.items()
                },
                has_evaluation=(model_dir / "evaluation.json").exists() or any(
                    model_dir.glob("evaluation_*.json")),
                has_config=True,
                active=active.get(str(size)) == model_id or (
                    str(size) not in active and model_id == self.default_id(size)),
            ))
        return sorted(infos, key=lambda m: (m.size, m.id))

    def evaluation_path(self, size: int) -> Path | None:
        model_dir = self.resolve(size)
        direct = model_dir / "evaluation.json"
        if direct.exists():
            return direct
        per_algo = sorted(model_dir.glob("evaluation_*.json"))
        return per_algo[0] if per_algo else None

    def read_evaluation(self, size: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """(config, evaluation rows) for the model serving `size`."""
        model_dir = self.resolve(size)
        config_path = model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"No trained model for {size}x{size} yet")
        config = json.loads(config_path.read_text())
        eval_path = self.evaluation_path(size)
        if eval_path is None:
            raise FileNotFoundError(
                f"{model_dir.name} has no evaluation.json yet — train or evaluate first")
        rows = json.loads(eval_path.read_text())
        return config, rows if isinstance(rows, list) else [rows]

    # -- predictor cache ---------------------------------------------------

    def get_predictor(self, size: int, agent: str) -> Predictor:
        model_dir = self.resolve(size)
        key = (int(size), agent, model_dir.as_posix())
        with self._lock:
            cached = self._predictors.get(key)
        if cached is not None:
            return cached
        predictor = load_predictor(agent, model_dir, int(size))
        with self._lock:
            self._predictors[key] = predictor
        return predictor

    def clear_cache(self, model_dir: Path | None = None) -> int:
        """Drop cached predictors (whole cache, or one model dir). Returns count."""
        with self._lock:
            if model_dir is None:
                n = len(self._predictors)
                self._predictors.clear()
                return n
            prefix = model_dir.as_posix()
            keys = [k for k in self._predictors if k[2] == prefix]
            for k in keys:
                del self._predictors[k]
            return len(keys)
