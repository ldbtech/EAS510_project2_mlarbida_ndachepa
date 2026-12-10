/** RL agent identities shared by the whole frontend. No React, no backend imports. */

/**
 * Trained RL policies. Must match `RLAlgorithms.names` in
 * `envir/agents/rl_algo.py` — the FastAPI backend will accept these ids
 * verbatim, so keep them in sync.
 */
export type AgentId = "double_q" | "ddqn" | "ppo";

export const AGENT_IDS: AgentId[] = ["double_q", "ddqn", "ppo"];

export interface AgentMeta {
  id: AgentId;
  /** Short label for chips and chart legends. */
  short: string;
  /** Full display name. */
  label: string;
  /** One-line description for the picker. */
  blurb: string;
  /** Brand color used consistently in charts, badges, and race lanes. */
  color: string;
  /** Dark-mode-friendly variant of `color`. */
  darkColor: string;
}

export const AGENT_META: Record<AgentId, AgentMeta> = {
  double_q: {
    id: "double_q",
    short: "Dbl-Q",
    label: "Double Q",
    blurb: "Tabular double Q-learning baseline.",
    color: "#2563eb",
    darkColor: "#60a5fa",
  },
  ddqn: {
    id: "ddqn",
    short: "DDQN",
    label: "Double DQN",
    blurb: "Deep Q-network with a target net.",
    color: "#7c3aed",
    darkColor: "#a78bfa",
  },
  ppo: {
    id: "ppo",
    short: "PPO",
    label: "Maskable PPO",
    blurb: "Policy-gradient with action masking.",
    color: "#059669",
    darkColor: "#34d399",
  },
};

export function agentLabel(id: AgentId): string {
  return AGENT_META[id].label;
}

export function isAgentId(value: unknown): value is AgentId {
  return (
    value === "double_q" || value === "ddqn" || value === "ppo"
  );
}
