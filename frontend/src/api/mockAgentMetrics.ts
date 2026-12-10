/**
 * Mock performance data for the RL dashboard. Evaluation rows are the real
 * numbers from `envir/models/4x4/evaluation.json` (4x4, pool 128, seed 42),
 * copied here so the frontend works offline. Training curves are smooth
 * synthetic interpolations that end at the measured training success rates —
 * the FastAPI backend will replace them with logged checkpoints.
 */
import type {
  AgentMetricsResponse,
  EvaluationRow,
  TrainingPoint,
} from "./backend";
import { AGENT_IDS, type AgentId } from "../types/agents";

const EVALUATIONS_4X4: EvaluationRow[] = [
  {
    algorithm: "double_q",
    split: "training",
    episodes: 128,
    solved: 124,
    dead_ends: 4,
    truncated: 0,
    success_rate: 0.96875,
    average_reward: 17.4375,
    average_steps: 7.90625,
    invalid_move_rate: 0,
    evaluation_seconds: 0.0752,
  },
  {
    algorithm: "double_q",
    split: "held_out",
    episodes: 1000,
    solved: 463,
    dead_ends: 537,
    truncated: 0,
    success_rate: 0.463,
    average_reward: 6.695,
    average_steps: 4.75,
    invalid_move_rate: 0,
    evaluation_seconds: 0.3845,
  },
  {
    algorithm: "ddqn",
    split: "training",
    episodes: 128,
    solved: 127,
    dead_ends: 1,
    truncated: 0,
    success_rate: 0.9921875,
    average_reward: 17.8515625,
    average_steps: 7.96875,
    invalid_move_rate: 0,
    evaluation_seconds: 0.1253,
  },
  {
    algorithm: "ddqn",
    split: "held_out",
    episodes: 1000,
    solved: 555,
    dead_ends: 445,
    truncated: 0,
    success_rate: 0.555,
    average_reward: 8.701,
    average_steps: 5.376,
    invalid_move_rate: 0,
    evaluation_seconds: 0.6292,
  },
  {
    algorithm: "ppo",
    split: "training",
    episodes: 128,
    solved: 128,
    dead_ends: 0,
    truncated: 0,
    success_rate: 1.0,
    average_reward: 18.0,
    average_steps: 8.0,
    invalid_move_rate: 0,
    evaluation_seconds: 0.2257,
  },
  {
    algorithm: "ppo",
    split: "held_out",
    episodes: 1000,
    solved: 530,
    dead_ends: 470,
    truncated: 0,
    success_rate: 0.53,
    average_reward: 8.154,
    average_steps: 5.204,
    invalid_move_rate: 0,
    evaluation_seconds: 1.0911,
  },
];

/** Endpoints the synthetic curves converge to (measured training numbers). */
const CURVE_TARGETS: Record<AgentId, { success: number; reward: number }> = {
  double_q: { success: 0.96875, reward: 17.4375 },
  ddqn: { success: 0.9921875, reward: 17.8515625 },
  ppo: { success: 1.0, reward: 18.0 },
};

/** Learning-curve steepness per agent: PPO climbs fastest, tabular slowest. */
const CURVE_RATES: Record<AgentId, number> = {
  double_q: 2.6,
  ddqn: 3.4,
  ppo: 4.2,
};

function trainingCurve(agentId: AgentId): TrainingPoint[] {
  const target = CURVE_TARGETS[agentId];
  const rate = CURVE_RATES[agentId];
  const total = 102400;
  const buckets = 16;
  const points: TrainingPoint[] = [];
  for (let i = 1; i <= buckets; i += 1) {
    const t = i / buckets;
    const growth = 1 - Math.exp(-rate * t);
    const settle = 1 - Math.exp(-rate);
    const k = growth / settle;
    // Small deterministic wiggle so the lines look like logged data.
    const wiggle = Math.sin(i * 1.7 + rate) * 0.008 * (1 - t);
    points.push({
      timesteps: Math.round((total * i) / buckets),
      success_rate: Math.min(
        1,
        Math.max(0, 0.42 + (target.success - 0.42) * k + wiggle),
      ),
      average_reward: Math.max(
        0,
        5.8 + (target.reward - 5.8) * k + wiggle * 20,
      ),
    });
  }
  return points;
}

export function mockAgentMetrics(): AgentMetricsResponse {
  return {
    size: 4,
    pool_size: 128,
    num_clues: 8,
    model_id: "bundled-preview",
    evaluations: EVALUATIONS_4X4,
    training_curves: AGENT_IDS.map((agentId) => ({
      agentId,
      points: trainingCurve(agentId),
    })),
    simulated: true,
  };
}
