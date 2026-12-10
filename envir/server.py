"""Sudoku RL backend: play endpoints for the UI + training jobs.

Run from this directory::

    python -m uvicorn server:app --port 8000

Game endpoints mirror ``frontend/src/api/backend.ts`` exactly (same JSON
shapes, including ``boxRows``/``puzzleId`` camelCase). Training endpoints
power the Train view: start jobs, poll live progress, and switch the active
model dir per board size.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from envir import Sudoku
from jobs import JOB_CHOICES, JobManager, TrainingConfig
from store import AGENT_CATALOG, SUPPORTED_SIZES, ModelRegistry, PuzzleStore

HERE = Path(__file__).resolve().parent

DIFFICULTY_HOLES = {"easy": 0.42, "medium": 0.52, "hard": 0.60, "expert": 0.66}


# ---------------------------------------------------------------------------
# Board helpers (pure numpy, no puzzle store needed)
# ---------------------------------------------------------------------------

def _box_of(size: int) -> tuple[int, int]:
    return SUPPORTED_SIZES[size]


def find_conflicts(grid: np.ndarray, size: int) -> list[dict[str, int]]:
    box_rows, box_cols = _box_of(size)
    bad: set[tuple[int, int]] = set()

    def scan(cells: list[tuple[int, int]]) -> None:
        seen: dict[int, list[tuple[int, int]]] = {}
        for r, c in cells:
            v = int(grid[r, c])
            if v == 0:
                continue
            seen.setdefault(v, []).append((r, c))
        for positions in seen.values():
            if len(positions) > 1:
                bad.update(positions)

    for r in range(size):
        scan([(r, c) for c in range(size)])
    for c in range(size):
        scan([(r, c) for r in range(size)])
    for br in range(0, size, box_rows):
        for bc in range(0, size, box_cols):
            scan([(r, c)
                  for r in range(br, br + box_rows)
                  for c in range(bc, bc + box_cols)])
    return [{"row": r, "col": c} for r, c in sorted(bad)]


def is_placement_legal(grid: np.ndarray, size: int, row: int, col: int,
                       value: int) -> bool:
    if not 1 <= value <= size:
        return False
    if any(int(grid[row, c]) == value for c in range(size) if c != col):
        return False
    if any(int(grid[r, col]) == value for r in range(size) if r != row):
        return False
    box_rows, box_cols = _box_of(size)
    br, bc = (row // box_rows) * box_rows, (col // box_cols) * box_cols
    for r in range(br, br + box_rows):
        for c in range(bc, bc + box_cols):
            if (r != row or c != col) and int(grid[r, c]) == value:
                return False
    return True


def coerce_grid(raw: Any, size: int) -> np.ndarray:
    try:
        grid = np.asarray(raw, dtype=np.int32)
    except (ValueError, TypeError):
        raise HTTPException(400, f"grid must be a {size}x{size} int matrix")
    if grid.shape != (size, size):
        raise HTTPException(400, f"grid must be {size}x{size}")
    if bool((grid < 0).any()) or bool((grid > size).any()):
        raise HTTPException(400, f"grid values must be 0..{size}")
    return grid


def generate_puzzle(size: int, num_clues: int, seed: int,
                    ) -> tuple[list[list[int]], list[list[int]]]:
    """Solution + carved puzzle, retrying dead-end starts like env.reset."""
    cells = size * size
    for attempt in range(25):
        env = Sudoku(num_rows=size, num_cols=size, num_symbols=size,
                     num_clues=num_clues)
        env.reset(seed=seed + attempt)
        solution = env.generate_solution()
        puzzle = solution.copy()
        empty = env.np_random.choice(cells, size=cells - num_clues,
                                     replace=False)
        puzzle.flat[empty] = 0
        env.board = puzzle.astype(np.int32)
        if not env.is_dead_end(env.action_masks()):
            return puzzle.tolist(), solution.tolist()
        env.close()
    raise HTTPException(500, "Puzzle generator kept hitting dead ends, retry")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class Strict(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ValidateSizeRequest(Strict):
    size: int


class FetchPuzzleRequest(Strict):
    size: int
    difficulty: Literal["easy", "medium", "hard", "expert"] = "medium"
    seed: int | None = None


class ValidateMoveRequest(Strict):
    puzzleId: str | None = None
    size: int
    grid: list[list[int]]
    row: int
    col: int
    value: int


class HintRequest(Strict):
    puzzleId: str | None = None
    size: int
    grid: list[list[int]]


class AgentMoveRequest(Strict):
    puzzleId: str | None = None
    size: int
    grid: list[list[int]]
    history: list[dict[str, Any]] | None = None
    agentId: str | None = None


class SetActiveModelRequest(Strict):
    size: int
    model_dir: str = Field(alias="model_dir")

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class StartTrainingRequest(Strict):
    algorithm: str = "all"
    size: int = 4
    steps: int = 102400
    episodes: int = 1000
    pool_size: int = Field(default=128, alias="pool_size")

    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    num_clues: int | None = None
    seed: int = 42
    model_dir: str | None = None
    force: bool = False


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def create_app(models_root: Path | None = None) -> FastAPI:
    app = FastAPI(title="Sudoku RL backend")
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    root = models_root or Path(
        os.environ.get("SUDOKU_MODELS_DIR", HERE / "models"))
    registry = ModelRegistry(Path(root))
    puzzles = PuzzleStore()
    jobs = JobManager(Path(root), on_trained=registry.clear_cache)
    app.state.registry = registry
    app.state.puzzles = puzzles
    app.state.jobs = jobs

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException):
        # The frontend reads `body.message` on failures.
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
        return JSONResponse(status_code=exc.status_code, content={"message": detail})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        field = ".".join(str(p) for p in first.get("loc", [])[1:])
        return JSONResponse(status_code=422, content={
            "message": f"Invalid {field or 'request'}: {first.get('msg', '')}"})

    def require_size(size: int) -> tuple[int, int]:
        if size not in SUPPORTED_SIZES:
            raise HTTPException(
                400, "Only 4×4, 6×6, and 9×9 boards have trained agents")
        return SUPPORTED_SIZES[size]

    # -- health ------------------------------------------------------

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    # -- sudoku --------------------------------------------------------

    @app.post("/api/sudoku/validate-size")
    def validate_size(req: ValidateSizeRequest):
        if req.size in SUPPORTED_SIZES:
            box_rows, box_cols = SUPPORTED_SIZES[req.size]
            return {"valid": True, "size": req.size,
                    "boxRows": box_rows, "boxCols": box_cols,
                    "message": f"{req.size}×{req.size} with "
                               f"{box_rows}×{box_cols} boxes."}
        suggestions = sorted(SUPPORTED_SIZES,
                             key=lambda n: abs(n - (req.size or 9)))[:3]
        return {"valid": False, "size": req.size, "boxRows": 0, "boxCols": 0,
                "message": "Only 4×4, 6×6, and 9×9 boards have trained agents.",
                "suggestions": suggestions}

    @app.get("/api/sudoku/rules")
    def rules(size: int):
        box_rows, box_cols = require_size(size)
        return {
            "size": size,
            "title": f"How to play {size}×{size}",
            "rules": [
                f"Fill every row with the digits 1–{size}, each exactly once.",
                f"Fill every column with the digits 1–{size}, each exactly once.",
                f"Fill every {box_rows}×{box_cols} box with the digits "
                f"1–{size}, each exactly once.",
            ],
            "tips": [
                "Scan for rows, columns, or boxes that are nearly complete first.",
                "Use Notes mode to pencil in candidates for tricky cells.",
                "Select a digit on the number pad to highlight all its occurrences.",
                "Stuck? Ask for a hint — it always plays a correct digit.",
            ],
        }

    @app.post("/api/sudoku/puzzle")
    def puzzle(req: FetchPuzzleRequest):
        require_size(req.size)
        cells = req.size * req.size
        clues = int(round(cells * (1 - DIFFICULTY_HOLES[req.difficulty])))
        clues = min(cells - 1, max(1, clues))
        seed = req.seed if req.seed is not None else int.from_bytes(
            os.urandom(4), "little")
        board, solution = generate_puzzle(req.size, clues, seed)
        record = puzzles.new(req.size, req.difficulty, board, solution)
        box_rows, box_cols = SUPPORTED_SIZES[req.size]
        return {"puzzleId": record.puzzle_id, "size": req.size,
                "boxRows": box_rows, "boxCols": box_cols,
                "difficulty": req.difficulty, "puzzle": board,
                "solution": solution}

    @app.post("/api/sudoku/validate-move")
    def validate_move(req: ValidateMoveRequest):
        require_size(req.size)
        grid = coerce_grid(req.grid, req.size)
        if not (0 <= req.row < req.size and 0 <= req.col < req.size):
            raise HTTPException(400, "row/col out of range")
        legal = is_placement_legal(grid, req.size, req.row, req.col, req.value)
        after = grid.copy()
        after[req.row, req.col] = req.value
        conflicts = find_conflicts(after, req.size)
        completed = bool((after != 0).all()) and not conflicts
        body: dict[str, Any] = {"legal": legal, "conflicts": conflicts,
                                "completed": completed}
        record = puzzles.get(req.puzzleId)
        if record is not None:
            body["correct"] = (
                record.solution[req.row][req.col] == req.value)
        return body

    @app.post("/api/sudoku/hint")
    def hint(req: HintRequest):
        require_size(req.size)
        grid = coerce_grid(req.grid, req.size)
        empties = [(r, c) for r in range(req.size) for c in range(req.size)
                   if grid[r, c] == 0]
        if not empties:
            raise HTTPException(409, "The board is already complete.")
        env = Sudoku(num_rows=req.size, num_cols=req.size,
                     num_symbols=req.size)
        env.board = grid.copy()

        def candidates(r: int, c: int) -> list[int]:
            return [v for v in range(1, req.size + 1)
                    if is_placement_legal(grid, req.size, r, c, v)]

        best = min(empties, key=lambda cell: len(candidates(*cell)))
        options = candidates(*best)
        record = puzzles.get(req.puzzleId)
        value = (record.solution[best[0]][best[1]]
                 if record is not None else (options[0] if options else 1))
        return {"row": best[0], "col": best[1], "value": value,
                "explanation": ("Only one digit fits here."
                                if len(options) <= 1 else
                                f"This cell has the fewest options ({len(options)}).")}

    # -- agents --------------------------------------------------------

    @app.get("/api/agents")
    def agents():
        return list(AGENT_CATALOG)

    @app.post("/api/agent/next-move")
    def next_move(req: AgentMoveRequest):
        require_size(req.size)
        agent = req.agentId or "ddqn"
        if agent not in ("double_q", "ddqn", "ppo"):
            raise HTTPException(400, f"Unknown agent '{agent}'")
        grid = coerce_grid(req.grid, req.size)
        if bool((grid != 0).all()):
            return {"move": None, "done": True}
        env = Sudoku(num_rows=req.size, num_cols=req.size,
                     num_symbols=req.size)
        env.board = grid.copy()
        mask = env.action_masks()
        if not bool(mask.any()):
            return {"move": None, "done": True}
        try:
            predictor = registry.get_predictor(req.size, agent)
        except FileNotFoundError as exc:
            raise HTTPException(400, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        rng = np.random.default_rng()
        action = predictor.predict(grid, mask, rng)
        row, col, symbol = env.action(int(action))
        return {"move": {"row": row, "col": col, "value": symbol},
                "done": False}

    @app.get("/api/agents/metrics")
    def metrics(size: int = 4):
        require_size(size)
        try:
            config, rows = registry.read_evaluation(size)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
        model_dir = registry.resolve(size)
        try:
            model_id = model_dir.resolve().relative_to(
                registry.models_root.resolve()).as_posix()
        except ValueError:
            model_id = model_dir.name
        return {
            "size": int(config.get("size", size)),
            "pool_size": int(config.get("pool_size", 0)),
            "num_clues": int(config.get("num_clues", 0)),
            "model_id": model_id,
            "evaluations": rows,
            "training_curves": training_curves_for(
                jobs, registry, size),
            "simulated": False,
        }

    # -- models --------------------------------------------------------

    @app.get("/api/models")
    def models():
        return [m.to_dict() for m in registry.scan()]

    @app.post("/api/models/active")
    def set_active(req: SetActiveModelRequest):
        require_size(req.size)
        try:
            target = registry.set_active(req.size, req.model_dir)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"size": req.size,
                "model_dir": target.relative_to(registry.models_root).as_posix()}

    @app.post("/api/models/reload")
    def reload():
        return {"cleared": registry.clear_cache()}

    # -- training ------------------------------------------------------

    @app.post("/api/training/jobs", status_code=201)
    def start_job(req: StartTrainingRequest):
        if req.algorithm not in JOB_CHOICES:
            raise HTTPException(
                400, f"algorithm must be one of {', '.join(JOB_CHOICES)}")
        require_size(req.size)
        if req.steps <= 0 or req.steps % 512:
            raise HTTPException(
                400, "steps must be a positive multiple of 512")
        if not 1 <= req.episodes <= 100_000:
            raise HTTPException(400, "episodes must be 1..100000")
        if req.pool_size < 1:
            raise HTTPException(400, "pool_size must be positive")
        cells = req.size * req.size
        if req.num_clues is not None and not 0 <= req.num_clues < cells:
            raise HTTPException(400, f"num_clues must be 0..{cells - 1}")
        config = TrainingConfig(
            algorithm=req.algorithm, size=req.size, steps=req.steps,
            episodes=req.episodes, pool_size=req.pool_size,
            num_clues=req.num_clues, seed=req.seed,
            model_dir=req.model_dir, force=req.force)
        try:
            job = jobs.start(config)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return {"job_id": job.job_id, "status": job.status}

    @app.get("/api/training/jobs")
    def list_jobs():
        return jobs.list()

    @app.get("/api/training/jobs/{job_id}")
    def job_detail(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"Unknown job {job_id}")
        return job.detail()

    @app.post("/api/training/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        job = jobs.cancel(job_id)
        if job is None:
            raise HTTPException(404, f"Unknown job {job_id}")
        return {"job_id": job.job_id, "status": job.status}

    return app


def training_curves_for(jobs: JobManager, registry: ModelRegistry,
                        size: int) -> list[dict[str, Any]]:
    """Latest job with points for the model serving `size`, grouped by algo."""
    model_dir = registry.resolve(size)
    try:
        model_id = model_dir.resolve().relative_to(
            registry.models_root.resolve()).as_posix()
    except ValueError:
        return []
    best: dict[str, Any] | None = None
    for summary in jobs.list():
        if summary.get("model_id") != model_id or not summary.get("points"):
            continue
        if best is None or summary["created_at"] > best["created_at"]:
            best = summary
    if best is None:
        return []
    job = jobs.get(best["job_id"])
    if job is None:
        return []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for point in job.points:
        algo = str(point.get("algorithm", ""))
        if algo not in ("double_q", "ddqn", "ppo"):
            continue
        grouped.setdefault(algo, []).append({
            "timesteps": point.get("step", 0),
            # Success rate is not tracked mid-training; the reward curve
            # and the final evaluation table carry the signal instead.
            "success_rate": None,
            "average_reward": point.get("mean_reward"),
        })
    return [{"agentId": algo, "points": pts}
            for algo, pts in sorted(grouped.items())]


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
