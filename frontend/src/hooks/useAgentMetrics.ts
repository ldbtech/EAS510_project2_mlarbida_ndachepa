import { useCallback, useEffect, useState } from "react";
import type {
  AgentMetricsResponse,
  SudokuBackend,
} from "../api/backend";
import { messageOfGameError } from "./gameErrors";

export interface AgentMetricsState {
  data: AgentMetricsResponse | null;
  loading: boolean;
  error: string | null;
  reload: () => void;
}

/**
 * Loads RL performance metrics through the backend contract: bundled preview
 * numbers on the mock backend, the active model dir's evaluation on FastAPI.
 */
export function useAgentMetrics(
  backend: SudokuBackend,
  size = 4,
): AgentMetricsState {
  const [data, setData] = useState<AgentMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    backend
      .fetchAgentMetrics(size)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setData(null);
          setError(messageOfGameError(err));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [backend, size, nonce]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);

  return { data, loading, error, reload };
}
