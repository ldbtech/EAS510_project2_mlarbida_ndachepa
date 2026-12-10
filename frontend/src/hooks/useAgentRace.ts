import { useCallback, useEffect, useRef, useState } from "react";
import type { SudokuBackend } from "../api/backend";
import { messageOfGameError } from "./gameErrors";
import { AGENT_IDS, type AgentId } from "../types/agents";
import type {
  BoardSpec,
  Difficulty,
  Grid,
} from "../types/sudoku";
import {
  candidatesFor,
  cloneGrid,
  specForSize,
} from "../lib/sudoku";

export const MIN_RACE_SPEED = 1;
export const MAX_RACE_SPEED = 12;
export const DEFAULT_RACE_SPEED = 4;

/** Frontend-only skill profile until FastAPI streams real race moves. */
const RACE_PROFILES: Record<
  AgentId,
  { correct: number; skip: number }
> = {
  double_q: { correct: 0.82, skip: 0.16 },
  ddqn: { correct: 0.9, skip: 0.08 },
  ppo: { correct: 0.96, skip: 0.03 },
};

export type RacePhase = "idle" | "loading" | "ready" | "running" | "paused" | "finished";

export interface RacerState {
  agentId: AgentId;
  grid: Grid;
  moves: number;
  correctMoves: number;
  mistakes: number;
  solved: boolean;
  /** Tick index when solved, null while racing. */
  solvedAtTick: number | null;
  /** Share of cells correct after each tick (0..1), for the live chart. */
  progress: number[];
}

export interface AgentRace {
  phase: RacePhase;
  spec: BoardSpec | null;
  difficulty: Difficulty;
  puzzle: Grid | null;
  racers: RacerState[];
  tick: number;
  elapsed: number;
  speed: number;
  error: string | null;
  winner: AgentId | null;
  setSpeed: (ticksPerSecond: number) => void;
  newRace: (size: number, difficulty: Difficulty) => Promise<void>;
  start: () => void;
  pause: () => void;
  reset: () => void;
}

function emptyProgress(): number[] {
  return [0];
}

function initialRacer(agentId: AgentId, puzzle: Grid): RacerState {
  return {
    agentId,
    grid: cloneGrid(puzzle),
    moves: 0,
    correctMoves: 0,
    mistakes: 0,
    solved: false,
    solvedAtTick: null,
    progress: emptyProgress(),
  };
}

function shareCorrect(grid: Grid, solution: Grid): number {
  let good = 0;
  let total = 0;
  for (let r = 0; r < grid.length; r += 1) {
    for (let c = 0; c < grid[r].length; c += 1) {
      total += 1;
      if (grid[r][c] !== 0 && grid[r][c] === solution[r][c]) good += 1;
    }
  }
  return total === 0 ? 0 : good / total;
}

function isSolved(grid: Grid, solution: Grid): boolean {
  for (let r = 0; r < grid.length; r += 1) {
    for (let c = 0; c < grid[r].length; c += 1) {
      if (grid[r][c] !== solution[r][c]) return false;
    }
  }
  return true;
}

/**
 * Simulates all three agents solving the same puzzle in lockstep.
 *
 * Frontend-only for now: each tick every unfinished racer makes one local
 * move using its skill profile. When FastAPI lands, `newRace` will open one
 * shared puzzle and `tick` will be replaced by batched
 * `POST /api/agent/next-move` calls (or a websocket) per agent id.
 */
export function useAgentRace(backend: SudokuBackend): AgentRace {
  const [phase, setPhase] = useState<RacePhase>("idle");
  const [spec, setSpec] = useState<BoardSpec | null>(null);
  const [difficulty, setDifficulty] = useState<Difficulty>("easy");
  const [puzzle, setPuzzle] = useState<Grid | null>(null);
  const [solution, setSolution] = useState<Grid | null>(null);
  const [racers, setRacers] = useState<RacerState[]>([]);
  const [tick, setTick] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [speed, setSpeedState] = useState(DEFAULT_RACE_SPEED);
  const [error, setError] = useState<string | null>(null);

  const timerRef = useRef<number | null>(null);
  const clockRef = useRef<number | null>(null);
  const stateRef = useRef({ racers, solution, spec, phase });
  stateRef.current = { racers, solution, spec, phase };

  const stopTimers = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (clockRef.current !== null) {
      window.clearInterval(clockRef.current);
      clockRef.current = null;
    }
  }, []);

  useEffect(() => stopTimers, [stopTimers]);

  const setSpeed = useCallback((ticksPerSecond: number) => {
    setSpeedState(
      Math.min(MAX_RACE_SPEED, Math.max(MIN_RACE_SPEED, ticksPerSecond)),
    );
  }, []);

  const stepRacer = useCallback(
    (racer: RacerState, nextTick: number): RacerState => {
      const { solution: sol, spec: sp } = stateRef.current;
      if (racer.solved || !sol || !sp) return racer;
      const profile = RACE_PROFILES[racer.agentId];
      const grid = cloneGrid(racer.grid);
      let { moves, correctMoves, mistakes } = racer;

      // Occasional "thinking" pause spreads finish times per agent.
      if (Math.random() < profile.skip) {
        return {
          ...racer,
          progress: [...racer.progress, shareCorrect(grid, sol)],
        };
      }

      // Prefer empty cells; when full but wrong, fix a wrong cell instead.
      const empties: Array<{ row: number; col: number }> = [];
      const wrong: Array<{ row: number; col: number }> = [];
      for (let r = 0; r < sp.size; r += 1) {
        for (let c = 0; c < sp.size; c += 1) {
          if (grid[r][c] === 0) empties.push({ row: r, col: c });
          else if (grid[r][c] !== sol[r][c]) wrong.push({ row: r, col: c });
        }
      }
      const pool = empties.length > 0 ? empties : wrong;
      if (pool.length === 0) {
        return { ...racer, solved: true, solvedAtTick: nextTick };
      }
      // Most-constrained-first pick, like the mock policy.
      let best = pool[0];
      let bestCount = Number.POSITIVE_INFINITY;
      for (const cell of pool) {
        const n = candidatesFor(grid, sp, cell.row, cell.col).length;
        if (grid[cell.row][cell.col] !== 0 || n < bestCount) {
          best = cell;
          bestCount = n;
          if (n <= 1 && grid[cell.row][cell.col] === 0) break;
        }
      }
      const solutionValue = sol[best.row][best.col];
      let value: number;
      if (Math.random() < profile.correct) {
        value = solutionValue;
      } else {
        const cands = candidatesFor(grid, sp, best.row, best.col).filter(
          (v) => v !== solutionValue,
        );
        value =
          cands.length > 0
            ? cands[Math.floor(Math.random() * cands.length)]
            : 1 + Math.floor(Math.random() * sp.size);
        if (value === solutionValue) {
          value = (value % sp.size) + 1;
        }
      }
      grid[best.row][best.col] = value;
      moves += 1;
      if (value === solutionValue) correctMoves += 1;
      else mistakes += 1;
      const solved = isSolved(grid, sol);
      return {
        ...racer,
        grid,
        moves,
        correctMoves,
        mistakes,
        solved,
        solvedAtTick: solved ? nextTick : null,
        progress: [...racer.progress, shareCorrect(grid, sol)],
      };
    },
    [],
  );

  const tickOnce = useCallback(() => {
    const nextTick = tick + 1;
    setTick(nextTick);
    setRacers((prev) => {
      const next = prev.map((r) => stepRacer(r, nextTick));
      if (next.length > 0 && next.every((r) => r.solved)) {
        stopTimers();
        setPhase("finished");
      }
      return next;
    });
  }, [tick, stepRacer, stopTimers]);

  // Drive the lockstep loop off the tick counter so speed changes apply live.
  useEffect(() => {
    if (phase !== "running") return;
    const delay = Math.round(1000 / speed);
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      tickOnce();
    }, delay);
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [phase, tick, speed, tickOnce]);

  const newRace = useCallback(
    async (size: number, nextDifficulty: Difficulty): Promise<void> => {
      stopTimers();
      setPhase("loading");
      setError(null);
      setTick(0);
      setElapsed(0);
      try {
        const res = await backend.fetchPuzzle({
          size,
          difficulty: nextDifficulty,
        });
        const nextSpec = specForSize(res.size);
        if (!nextSpec) throw new Error(`Unsupported size ${res.size}.`);
        setSpec(nextSpec);
        setDifficulty(nextDifficulty);
        setPuzzle(res.puzzle);
        setSolution(res.solution);
        setRacers(AGENT_IDS.map((id) => initialRacer(id, res.puzzle)));
        setPhase("ready");
      } catch (err) {
        setError(messageOfGameError(err));
        setPhase(puzzle ? "ready" : "idle");
      }
    },
    [backend, puzzle, stopTimers],
  );

  const start = useCallback(() => {
    if (!puzzle || racers.length === 0) return;
    if (phase !== "ready" && phase !== "paused") return;
    setPhase("running");
    if (clockRef.current === null) {
      clockRef.current = window.setInterval(() => {
        setElapsed((s) => s + 1);
      }, 1000);
    }
  }, [puzzle, racers.length, phase]);

  const pause = useCallback(() => {
    if (phase !== "running") return;
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (clockRef.current !== null) {
      window.clearInterval(clockRef.current);
      clockRef.current = null;
    }
    setPhase("paused");
  }, [phase]);

  const reset = useCallback(() => {
    stopTimers();
    setTick(0);
    setElapsed(0);
    setError(null);
    if (puzzle) {
      setRacers(AGENT_IDS.map((id) => initialRacer(id, puzzle)));
      setPhase("ready");
    } else {
      setPhase("idle");
    }
  }, [puzzle, stopTimers]);

  const winner =
    racers.length > 0 && racers.every((r) => r.solved)
      ? [...racers].sort(
          (a, b) => (a.solvedAtTick ?? 0) - (b.solvedAtTick ?? 0),
        )[0].agentId
      : null;

  return {
    phase,
    spec,
    difficulty,
    puzzle,
    racers,
    tick,
    elapsed,
    speed,
    error,
    winner,
    setSpeed,
    newRace,
    start,
    pause,
    reset,
  };
}
