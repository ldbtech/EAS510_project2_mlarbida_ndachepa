/**
 * Backend contract. Every network call the app makes flows through
 * `SudokuBackend`, so swapping the mock for the real service touches
 * exactly one file (`api/index.ts`) and zero components.
 */
import type {
  AgentMove,
  BoardSpec,
  CellPosition,
  Difficulty,
  Grid,
} from "../types/sudoku";
import type { AgentId } from "../types/agents";

export class BackendError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "BackendError";
    this.status = status;
  }
}

// --- Board size validation -----------------------------------------------

export interface ValidateSizeRequest {
  size: number;
}

export interface ValidateSizeResponse {
  valid: boolean;
  size: number;
  boxRows: number;
  boxCols: number;
  message?: string;
  suggestions?: number[];
}

export function specFromValidation(res: ValidateSizeResponse): BoardSpec {
  return { size: res.size, boxRows: res.boxRows, boxCols: res.boxCols };
}

// --- Rules ----------------------------------------------------------------

export interface RulesResponse {
  size: number;
  title: string;
  rules: string[];
  tips: string[];
}

// --- Puzzles ---------------------------------------------------------------

export interface FetchPuzzleRequest {
  size: number;
  difficulty: Difficulty;
  seed?: number;
}

export interface FetchPuzzleResponse {
  puzzleId: string;
  size: number;
  boxRows: number;
  boxCols: number;
  difficulty: Difficulty;
  puzzle: Grid;
  /**
   * Full solution. The mock returns it; a strict production backend may
   * withhold it (return an empty grid) and validate moves server-side —
   * the app treats `solution` as optional.
   */
  solution: Grid;
}

// --- Move validation ---------------------------------------------------------

export interface ValidateMoveRequest {
  puzzleId?: string;
  size: number;
  grid: Grid;
  row: number;
  col: number;
  value: number;
}

export interface ValidateMoveResponse {
  /** Placement breaks no row/column/box rule. */
  legal: boolean;
  /** ...but is it the solution's digit? Unknown backends omit this. */
  correct?: boolean;
  conflicts: CellPosition[];
  completed: boolean;
  message?: string;
}

// --- Hints -------------------------------------------------------------------

export interface HintRequest {
  puzzleId?: string;
  size: number;
  grid: Grid;
}

export interface HintResponse extends CellPosition {
  value: number;
  explanation?: string;
}

// --- Reinforcement-learning agent ----------------------------------------------

export interface AgentMoveRequest {
  puzzleId?: string;
  size: number;
  grid: Grid;
  history?: AgentMove[];
  /**
   * Which trained policy should pick the move. The mock backend simulates a
   * distinct skill profile per agent; the FastAPI backend will route to the
   * matching checkpoint (`double_q.npz`, `ddqn.pt`, `ppo.zip`).
   */
  agentId?: AgentId;
}

export interface AgentMoveResponse {
  /** Null when the puzzle is complete — `done` is true instead. */
  move: AgentMove | null;
  done: boolean;
}

// --- Agent performance ------------------------------------------------------

export type MetricsSplit = "training" | "held_out";

export interface AgentInfo {
  id: AgentId;
  label: string;
  blurb: string;
  /** Checkpoint filename on the backend, e.g. "ddqn.pt". */
  checkpoint: string;
}

/**
 * One row of `evaluation.json`: how one algorithm did on one split.
 * Field names mirror `RLAlgorithms.evaluate()` in `envir/agents/rl_algo.py`.
 */
export interface EvaluationRow {
  algorithm: string;
  split: MetricsSplit;
  episodes: number;
  solved: number;
  dead_ends: number;
  truncated: number;
  success_rate: number;
  average_reward: number;
  average_steps: number;
  invalid_move_rate: number;
  evaluation_seconds: number;
}

export interface TrainingPoint {
  timesteps: number;
  /** Null when the backend only tracked reward mid-training. */
  success_rate: number | null;
  average_reward: number | null;
}

export interface AgentTrainingCurve {
  agentId: AgentId;
  points: TrainingPoint[];
}

export interface AgentMetricsResponse {
  /** Board size these metrics were measured on. */
  size: number;
  pool_size: number;
  num_clues: number;
  /** Model dir these numbers came from (live backend) or "bundled-preview". */
  model_id: string;
  /** Flat evaluation rows (agent × split). */
  evaluations: EvaluationRow[];
  /** Synthetic-until-FastAPI training curves per agent. */
  training_curves: AgentTrainingCurve[];
  /** True while the backend has no real numbers yet. */
  simulated: boolean;
}

// --- Models ---------------------------------------------------------------

export interface ModelSummary {
  /** Relative path under models/, e.g. "4x4" or "experiments/pool_1024". */
  id: string;
  size: number;
  pool_size: number;
  num_clues: number;
  seed: number;
  checkpoints: Record<string, boolean>;
  has_evaluation: boolean;
  has_config: boolean;
  active: boolean;
}

// --- Training jobs ----------------------------------------------------------

export type TrainingStatus =
  | "queued"
  | "running"
  | "done"
  | "error"
  | "cancelled";

export interface TrainingJobConfig {
  algorithm: string;
  size: number;
  steps: number;
  episodes: number;
  pool_size: number;
  num_clues: number | null;
  seed: number;
  model_dir: string | null;
  force: boolean;
}

export interface StartTrainingRequest {
  algorithm: string;
  size: number;
  steps: number;
  episodes: number;
  pool_size: number;
  num_clues?: number | null;
  seed?: number;
  model_dir?: string | null;
  force?: boolean;
}

/** One live progress event from a training loop. Fields vary by algorithm. */
export interface JobProgressPoint {
  t: number;
  algorithm: string;
  step: number;
  steps_total: number;
  episodes?: number;
  epsilon?: number;
  mean_reward?: number | null;
  mean_ep_length?: number | null;
  q_states?: number;
  epoch?: number;
}

export interface TrainingJobSummary {
  job_id: string;
  config: TrainingJobConfig;
  status: TrainingStatus;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  current_algorithm: string | null;
  model_id: string | null;
  error: string | null;
  points: number;
  last_point: JobProgressPoint | null;
  results: EvaluationRow[] | null;
}

export interface TrainingJobDetail extends TrainingJobSummary {
  points_series: JobProgressPoint[];
  logs: string[];
}

export interface SudokuBackend {
  readonly id: "mock" | "http";

  validateBoardSize(req: ValidateSizeRequest): Promise<ValidateSizeResponse>;
  fetchRules(size: number): Promise<RulesResponse>;
  fetchPuzzle(req: FetchPuzzleRequest): Promise<FetchPuzzleResponse>;
  validateMove(req: ValidateMoveRequest): Promise<ValidateMoveResponse>;
  requestHint(req: HintRequest): Promise<HintResponse>;
  requestAgentMove(req: AgentMoveRequest): Promise<AgentMoveResponse>;
  /** Trained policies available for solving. */
  listAgents(): Promise<AgentInfo[]>;
  /** Training + evaluation metrics for the performance dashboard. */
  fetchAgentMetrics(size?: number): Promise<AgentMetricsResponse>;
  /** Model dirs found under models/, with checkpoint + active flags. */
  listModels(): Promise<ModelSummary[]>;
  /** Choose which model dir serves inference for a board size. */
  setActiveModel(size: number, model_dir: string): Promise<void>;
  /** Drop cached checkpoints (e.g. after terminal training). */
  reloadModels(): Promise<void>;
  /** Start a background training job (live backend only). */
  startTrainingJob(req: StartTrainingRequest): Promise<{ job_id: string }>;
  listTrainingJobs(): Promise<TrainingJobSummary[]>;
  getTrainingJob(jobId: string): Promise<TrainingJobDetail>;
  cancelTrainingJob(jobId: string): Promise<void>;
}
