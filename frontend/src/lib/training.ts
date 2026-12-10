import type {
  JobProgressPoint,
  ModelSummary,
  TrainingJobDetail,
} from "../api/backend";

/**
 * The backend refuses to mix hyperparams in one model dir
 * (`RLAlgorithms.__init__` compares config.json), so the UI resolves a
 * conflict-free target dir *before* starting a job instead of failing it.
 */

export interface TrainingSettings {
  pool_size: number;
  seed: number;
  /** Null = backend default (half the cells). */
  num_clues: number | null;
}

/** Backend default: size*size // 2 (mirrors RLAlgorithms.__init__). */
export function autoClues(size: number): number {
  return Math.floor((size * size) / 2);
}

export function defaultModelId(size: number): string {
  return `${size}x${size}`;
}

export function effectiveClues(size: number, numClues: number | null): number {
  return numClues ?? autoClues(size);
}

export interface DirConflict {
  model: ModelSummary;
  /** Human-readable mismatches, e.g. "pool 128 (wanted 1024)". */
  mismatches: string[];
}

/** Null when the target dir is fresh or matches the requested settings. */
export function findDirConflict(
  models: ModelSummary[],
  size: number,
  settings: TrainingSettings,
  modelDir: string | null,
): DirConflict | null {
  const id = (modelDir ?? "").trim() || defaultModelId(size);
  const existing = models.find((m) => m.id === id);
  if (!existing || !existing.has_config) return null;
  const mismatches: string[] = [];
  if (existing.pool_size !== settings.pool_size) {
    mismatches.push(
      `pool ${existing.pool_size} (wanted ${settings.pool_size})`,
    );
  }
  if (existing.seed !== settings.seed) {
    mismatches.push(`seed ${existing.seed} (wanted ${settings.seed})`);
  }
  const wantClues = effectiveClues(size, settings.num_clues);
  if (existing.num_clues !== wantClues) {
    mismatches.push(`clues ${existing.num_clues} (wanted ${wantClues})`);
  }
  if (existing.size !== size) {
    mismatches.push(`size ${existing.size} (wanted ${size})`);
  }
  return mismatches.length > 0 ? { model: existing, mismatches } : null;
}

/**
 * Fresh `experiments/…` id for the requested settings, suffixed until it
 * names a dir with no config yet.
 */
export function suggestModelDir(
  models: ModelSummary[],
  size: number,
  settings: TrainingSettings,
): string {
  const ids = new Set(models.map((m) => m.id));
  const clues = effectiveClues(size, settings.num_clues);
  const base =
    `experiments/${size}x${size}_pool_${settings.pool_size}` +
    (settings.num_clues !== null ? `_clues_${clues}` : "");
  if (!ids.has(base)) return base;
  let n = 2;
  while (ids.has(`${base}_${n}`)) n += 1;
  return `${base}_${n}`;
}

/** Strict shape check for an imported training-run JSON file. */
export function parseTrainingExport(data: unknown): TrainingJobDetail {
  const fail = (): never => {
    throw new Error("That file is not an exported training run.");
  };
  if (typeof data !== "object" || data === null) fail();
  const d = data as Record<string, unknown>;
  if (typeof d.job_id !== "string") fail();
  if (typeof d.config !== "object" || d.config === null) fail();
  if (!Array.isArray(d.points_series)) fail();
  for (const p of d.points_series as Array<Record<string, unknown>>) {
    if (typeof p !== "object" || p === null) fail();
    if (typeof p.algorithm !== "string") fail();
    if (typeof p.step !== "number" || typeof p.steps_total !== "number") {
      fail();
    }
  }
  return {
    job_id: d.job_id as string,
    config: d.config as TrainingJobDetail["config"],
    status: (d.status as TrainingJobDetail["status"]) ?? "done",
    created_at: (d.created_at as number) ?? 0,
    started_at: (d.started_at as number | null) ?? null,
    finished_at: (d.finished_at as number | null) ?? null,
    current_algorithm: null,
    model_id: (d.model_id as string | null) ?? null,
    error: null,
    points: (d.points_series as unknown[]).length,
    last_point:
      ((d.points_series as JobProgressPoint[])[
        (d.points_series as unknown[]).length - 1
      ] ?? null),
    results: (d.results as TrainingJobDetail["results"]) ?? null,
    points_series: d.points_series as JobProgressPoint[],
    logs: Array.isArray(d.logs)
      ? (d.logs as unknown[]).map(String)
      : [],
  };
}

export function trainingFilename(detail: TrainingJobDetail): string {
  const date = detail.created_at
    ? new Date(detail.created_at * 1000)
        .toISOString()
        .slice(0, 19)
        .replace(/[:T]/g, "-")
    : "unknown-date";
  return `training-${detail.config.algorithm}-${detail.config.size}x${detail.config.size}-${date}.json`;
}
