"""Background training jobs for the FastAPI server.

Each job mirrors the terminal flow (``python main.py train ...``): it trains
one or all algorithms with live progress events, evaluates on training +
held-out splits, and writes ``evaluation.json`` next to the checkpoints.
Job records persist under ``<model_dir>/jobs/<job_id>.json`` so history and
training curves survive restarts.

Only one job trains at a time — full training saturates the CPU, and a second
concurrent run would just slow both down.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.rl_algo import RLAlgorithms, TrainingCancelled

ALGORITHMS = ("double_q", "ddqn", "ppo")
JOB_CHOICES = ("all", "random", *ALGORITHMS)

MAX_POINTS_PER_ALGO = 400
MAX_LOGS = 300


@dataclass
class TrainingConfig:
    algorithm: str = "all"
    size: int = 4
    steps: int = 102400
    episodes: int = 1000
    pool_size: int = 128
    num_clues: int | None = None
    seed: int = 42
    model_dir: str | None = None  # relative to models/, e.g. "experiments/9x9_clues_65"
    force: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm, "size": self.size, "steps": self.steps,
            "episodes": self.episodes, "pool_size": self.pool_size,
            "num_clues": self.num_clues, "seed": self.seed,
            "model_dir": self.model_dir, "force": self.force,
        }


@dataclass
class JobRecord:
    job_id: str
    config: TrainingConfig
    status: str = "queued"  # queued | running | done | error | cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    current_algorithm: str | None = None
    model_id: str | None = None
    points: list[dict[str, Any]] = field(default_factory=list)
    logs: deque = field(default_factory=lambda: deque(maxlen=MAX_LOGS))
    results: list[dict[str, Any]] | None = None
    error: str | None = None
    cancel_requested: bool = False

    def summary(self) -> dict[str, Any]:
        last = self.points[-1] if self.points else None
        return {
            "job_id": self.job_id, "config": self.config.to_dict(),
            "status": self.status, "created_at": self.created_at,
            "started_at": self.started_at, "finished_at": self.finished_at,
            "current_algorithm": self.current_algorithm,
            "model_id": self.model_id, "error": self.error,
            "points": len(self.points),
            "last_point": last,
            "results": self.results,
        }

    def detail(self) -> dict[str, Any]:
        body = self.summary()
        body["points_series"] = self.points
        body["logs"] = list(self.logs)
        return body

    def persist_payload(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id, "config": self.config.to_dict(),
            "status": self.status, "created_at": self.created_at,
            "started_at": self.started_at, "finished_at": self.finished_at,
            "current_algorithm": self.current_algorithm,
            "model_id": self.model_id, "points": self.points,
            "logs": list(self.logs), "results": self.results,
            "error": self.error,
        }


class JobManager:
    def __init__(self, models_root: Path, on_trained=None) -> None:
        self.models_root = models_root
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._running_id: str | None = None
        # Called with the model dir when a job finishes training new
        # checkpoints, so the predictor cache drops stale entries.
        self._on_trained = on_trained
        self._load_persisted()

    # -- persistence -----------------------------------------------------

    def _jobs_dir(self, model_dir: Path) -> Path:
        path = model_dir / "jobs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _persist(self, job: JobRecord) -> None:
        if job.model_id is None:
            return
        try:
            path = self._jobs_dir(self.models_root / job.model_id)
            (path / f"{job.job_id}.json").write_text(
                json.dumps(job.persist_payload(), indent=2))
        except OSError:
            pass  # persistence is best-effort; the live record stays in memory

    def _load_persisted(self) -> None:
        if not self.models_root.exists():
            return
        for path in sorted(self.models_root.rglob("jobs/*.json")):
            try:
                data = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            try:
                config = TrainingConfig(**{
                    k: v for k, v in data.get("config", {}).items()
                    if k in TrainingConfig.__dataclass_fields__})
                job = JobRecord(
                    job_id=data.get("job_id", path.stem), config=config,
                    status="cancelled" if data.get("status") in ("queued", "running")
                    else data.get("status", "done"),
                    created_at=data.get("created_at", 0.0),
                    started_at=data.get("started_at"),
                    finished_at=data.get("finished_at"),
                    current_algorithm=data.get("current_algorithm"),
                    model_id=data.get("model_id"),
                    points=data.get("points", [])[-MAX_POINTS_PER_ALGO * 3:],
                    results=data.get("results"),
                    error=data.get("error"),
                )
                job.logs.extend(data.get("logs", [])[-MAX_LOGS:])
                # A job that was mid-flight when the server stopped is not
                # resumable; mark it so the UI tells the truth.
                if data.get("status") in ("queued", "running"):
                    job.error = "Server stopped while this job was running."
                self._jobs[job.job_id] = job
            except (TypeError, AttributeError):
                continue

    # -- public API -------------------------------------------------------

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at,
                          reverse=True)
            return [j.summary() for j in jobs]

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(self, config: TrainingConfig) -> JobRecord:
        with self._lock:
            if self._running_id is not None:
                raise RuntimeError("Another training job is already running")
            job = JobRecord(job_id=uuid.uuid4().hex[:12], config=config)
            self._jobs[job.job_id] = job
            self._running_id = job.job_id
        thread = threading.Thread(target=self._run, args=(job,), daemon=True,
                                  name=f"train-{job.job_id}")
        thread.start()
        return job

    def cancel(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("queued", "running"):
                job.cancel_requested = True
                job.logs.append("Cancellation requested…")
            return job

    # -- worker ------------------------------------------------------------

    def _resolve_model_dir(self, config: TrainingConfig) -> tuple[Path, str]:
        if config.model_dir:
            candidate = (self.models_root / config.model_dir).resolve()
            root = self.models_root.resolve()
            if root not in candidate.parents and candidate != root:
                raise ValueError("model_dir must stay inside models/")
            model_id = candidate.relative_to(root).as_posix()
            return candidate, model_id
        model_id = f"{config.size}x{config.size}"
        return self.models_root / model_id, model_id

    def _run(self, job: JobRecord) -> None:
        config = job.config
        job.started_at = time.time()
        job.status = "running"
        try:
            model_dir, model_id = self._resolve_model_dir(config)
            job.model_id = model_id
            job.logs.append(
                f"Training {config.algorithm} | size={config.size} "
                f"steps={config.steps} pool={config.pool_size} "
                f"clues={config.num_clues} → models/{model_id}")
            runner = RLAlgorithms(
                size=config.size, seed=config.seed,
                pool_size=config.pool_size, num_clues=config.num_clues,
                model_dir=model_dir)
        except Exception as exc:  # config errors fail fast, before training
            self._finish(job, "error", error=str(exc))
            return

        names: tuple[str, ...] = (
            RLAlgorithms.names if config.algorithm == "all"
            else (config.algorithm,))
        trained_any = False
        try:
            for name in names:
                if name == "random":
                    continue
                if job.cancel_requested:
                    raise TrainingCancelled("cancelled before " + name)
                checkpoint = runner.checkpoint(name)
                if checkpoint.exists() and not config.force:
                    job.logs.append(
                        f"Skipping {name}: checkpoint exists (use force to retrain)")
                    continue
                job.current_algorithm = name
                job.logs.append(f"Training {name} ({config.steps} steps)…")
                runner.train(
                    name, config.steps, config.force,
                    progress=lambda event: self._on_progress(job, event),
                    should_stop=lambda: job.cancel_requested,
                )
                trained_any = True
                job.logs.append(f"Finished {name}")
            job.current_algorithm = None

            if job.cancel_requested:
                raise TrainingCancelled("cancelled before evaluation")

            # Same evaluation flow as the terminal: "all" also scores random.
            eval_names: tuple[str, ...] = (
                ("random", *names) if config.algorithm == "all" else names)
            results = []
            for name in eval_names:
                if job.cancel_requested:
                    raise TrainingCancelled("cancelled during evaluation")
                model = None if name == "random" else runner.load(name)
                for held_out in (False, True):
                    job.logs.append(
                        f"Evaluating {name} on "
                        f"{'held-out' if held_out else 'training'} "
                        f"({config.episodes} episodes)…")
                    result = runner.evaluate(
                        name, model, episodes=config.episodes,
                        held_out=held_out)
                    job.logs.append(
                        f"{name} {'held-out' if held_out else 'training'}: "
                        f"solved {result['solved']}/{result['episodes']} "
                        f"({result['success_rate']:.1%})")
                    results.append(result)
            result_file = ("evaluation.json" if config.algorithm == "all"
                           else f"evaluation_{config.algorithm}.json")
            (runner.model_dir / result_file).write_text(
                json.dumps(results, indent=2))
            job.results = results
            self._finish(job, "done")
            if trained_any and self._on_trained is not None:
                self._on_trained(model_dir)
        except TrainingCancelled as exc:
            self._finish(job, "cancelled", error=str(exc))
        except Exception:
            self._finish(job, "error", error=traceback.format_exc(limit=3))

    def _on_progress(self, job: JobRecord, event: dict[str, Any]) -> None:
        event = {"t": time.time(), **event}
        with self._lock:
            algo_points = [p for p in job.points
                           if p.get("algorithm") == event.get("algorithm")]
            if len(algo_points) >= MAX_POINTS_PER_ALGO:
                # Keep the series bounded: drop the oldest point of this algo.
                for i, p in enumerate(job.points):
                    if p.get("algorithm") == event.get("algorithm"):
                        del job.points[i]
                        break
            job.points.append(event)

    def _finish(self, job: JobRecord, status: str, error: str | None = None) -> None:
        job.status = status
        job.finished_at = time.time()
        job.current_algorithm = None
        if error is not None:
            job.error = error
            job.logs.append(f"{status.upper()}: {error.splitlines()[0][:300]}")
        else:
            job.logs.append(f"Job {status}.")
        with self._lock:
            if self._running_id == job.job_id:
                self._running_id = None
        self._persist(job)
