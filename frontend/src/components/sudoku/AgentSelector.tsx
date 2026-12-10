import { Bot } from "lucide-react";
import { AGENT_IDS, AGENT_META, type AgentId } from "../../types/agents";
import { cn } from "../ui/cn";

export interface AgentSelectorProps {
  value: AgentId;
  onChange: (id: AgentId) => void;
  disabled?: boolean;
  compact?: boolean;
}

/**
 * Trained-policy picker. The selected id flows into `requestAgentMove` so the
 * backend (mock today, FastAPI checkpoints tomorrow) solves with that agent.
 */
export function AgentSelector({
  value,
  onChange,
  disabled = false,
  compact = false,
}: AgentSelectorProps) {
  return (
    <div
      role="radiogroup"
      aria-label="Solving agent"
      className={cn(
        "grid gap-2",
        compact ? "grid-cols-3" : "grid-cols-1 sm:grid-cols-3",
      )}
    >
      {AGENT_IDS.map((id) => {
        const meta = AGENT_META[id];
        const selected = id === value;
        return (
          <button
            key={id}
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={disabled}
            onClick={() => onChange(id)}
            className={cn(
              "flex cursor-pointer items-center gap-2.5 rounded-2xl border p-3 text-left transition-all duration-150",
              "outline-none focus-visible:ring-2 focus-visible:ring-blue-500",
              "disabled:cursor-not-allowed disabled:opacity-50",
              selected
                ? "border-blue-600/50 bg-blue-600/[0.07] shadow-[0_1px_3px_rgba(37,99,235,0.15)] dark:border-blue-500/50 dark:bg-blue-500/10"
                : "border-black/[0.07] bg-black/[0.02] hover:bg-black/[0.045] dark:border-white/10 dark:bg-white/[0.04] dark:hover:bg-white/[0.07]",
            )}
          >
            <span
              aria-hidden
              className="grid size-8 shrink-0 place-items-center rounded-xl text-white"
              style={{ backgroundColor: meta.color }}
            >
              <Bot className="size-4" />
            </span>
            <span className="min-w-0">
              <span className="block truncate text-[13px] font-bold text-zinc-900 dark:text-white">
                {compact ? meta.short : meta.label}
              </span>
              {!compact && (
                <span className="block truncate text-xs text-zinc-500 dark:text-zinc-400">
                  {meta.blurb}
                </span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
}
