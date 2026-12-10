import type { AgentId } from "../types/agents";
import { isAgentId } from "../types/agents";
import type { BoardSpec, Difficulty, Grid } from "../types/sudoku";

/** One finished race, as saved to history and to exported JSON files. */
export interface SavedRacer {
  agentId: AgentId;
  grid: Grid;
  moves: number;
  correctMoves: number;
  mistakes: number;
  solved: boolean;
  solvedAtTick: number | null;
  progress: number[];
}

export interface SavedRace {
  version: 1;
  kind: "sudoku-race";
  id: string;
  savedAt: number;
  size: number;
  boxRows: number;
  boxCols: number;
  difficulty: Difficulty;
  puzzle: Grid;
  tick: number;
  elapsed: number;
  racers: SavedRacer[];
  winner: AgentId | null;
}

const STORAGE_KEY = "sudoku-race-history-v1";
const HISTORY_LIMIT = 10;

function isGrid(value: unknown, size: number): value is Grid {
  return (
    Array.isArray(value) &&
    value.length === size &&
    value.every(
      (row) =>
        Array.isArray(row) &&
        row.length === size &&
        row.every(
          (v) => Number.isInteger(v) && (v as number) >= 0 && (v as number) <= size,
        ),
    )
  );
}

/** Strict shape check so a wrong JSON file fails with a clear message. */
export function parseSavedRace(data: unknown): SavedRace {
  const fail = () => {
    throw new Error("That file is not a saved race.");
  };
  if (typeof data !== "object" || data === null) fail();
  const r = data as Record<string, unknown>;
  if (r.version !== 1 || r.kind !== "sudoku-race") fail();
  if (typeof r.id !== "string" || typeof r.savedAt !== "number") fail();
  if (![4, 6, 9].includes(r.size as number)) fail();
  const size = r.size as number;
  const spec: BoardSpec = {
    size,
    boxRows: r.boxRows as number,
    boxCols: r.boxCols as number,
  };
  if (!Number.isInteger(spec.boxRows) || !Number.isInteger(spec.boxCols)) fail();
  if (!isGrid(r.puzzle, size)) fail();
  if (!Array.isArray(r.racers) || r.racers.length === 0) fail();
  for (const racer of r.racers as Array<Record<string, unknown>>) {
    if (!isAgentId(racer.agentId)) fail();
    if (!isGrid(racer.grid, size)) fail();
    for (const key of ["moves", "correctMoves", "mistakes"] as const) {
      if (!Number.isInteger(racer[key]) || (racer[key] as number) < 0) fail();
    }
    if (typeof racer.solved !== "boolean") fail();
    if (
      racer.solvedAtTick !== null &&
      (!Number.isInteger(racer.solvedAtTick) ||
        (racer.solvedAtTick as number) < 0)
    ) {
      fail();
    }
    if (
      !Array.isArray(racer.progress) ||
      !racer.progress.every((v) => typeof v === "number")
    ) {
      fail();
    }
  }
  if (r.winner !== null && !isAgentId(r.winner)) fail();
  return data as SavedRace;
}

export function loadRaceHistory(): SavedRace[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const out: SavedRace[] = [];
    for (const entry of parsed) {
      try {
        out.push(parseSavedRace(entry));
      } catch {
        // Skip corrupt entries instead of dropping all history.
      }
    }
    return out.sort((a, b) => b.savedAt - a.savedAt);
  } catch {
    return [];
  }
}

function storeRaceHistory(races: SavedRace[]): void {
  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(races.slice(0, HISTORY_LIMIT)),
  );
}

/** Adds (or replaces by id) and returns the trimmed history. */
export function saveRaceToHistory(race: SavedRace): SavedRace[] {
  const rest = loadRaceHistory().filter((r) => r.id !== race.id);
  const next = [race, ...rest].slice(0, HISTORY_LIMIT);
  storeRaceHistory(next);
  return next;
}

export function deleteRaceFromHistory(id: string): SavedRace[] {
  const next = loadRaceHistory().filter((r) => r.id !== id);
  storeRaceHistory(next);
  return next;
}

export function raceFilename(race: SavedRace): string {
  const date = new Date(race.savedAt).toISOString().slice(0, 19).replace(/[:T]/g, "-");
  return `race-${race.size}x${race.size}-${race.difficulty}-${date}.json`;
}
