import { useCallback, useEffect, useState } from "react";
import type { ModelSummary, SudokuBackend } from "../api/backend";
import { messageOfGameError } from "./gameErrors";

export interface ModelsState {
  models: ModelSummary[];
  loading: boolean;
  error: string | null;
  actionError: string | null;
  acting: boolean;
  reload: () => void;
  setActive: (size: number, modelDir: string) => Promise<boolean>;
  reloadCheckpoints: () => Promise<void>;
}

/** Model registry: which checkpoints exist and which serve each size. */
export function useModels(backend: SudokuBackend): ModelsState {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [acting, setActing] = useState(false);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    backend
      .listModels()
      .then((res) => {
        if (!cancelled) setModels(res);
      })
      .catch((err) => {
        if (!cancelled) setError(messageOfGameError(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [backend, nonce]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);

  const setActive = useCallback(
    async (size: number, modelDir: string): Promise<boolean> => {
      setActing(true);
      setActionError(null);
      try {
        await backend.setActiveModel(size, modelDir);
        setNonce((n) => n + 1);
        return true;
      } catch (err) {
        setActionError(messageOfGameError(err));
        return false;
      } finally {
        setActing(false);
      }
    },
    [backend],
  );

  const reloadCheckpoints = useCallback(async () => {
    setActing(true);
    setActionError(null);
    try {
      await backend.reloadModels();
      setNonce((n) => n + 1);
    } catch (err) {
      setActionError(messageOfGameError(err));
    } finally {
      setActing(false);
    }
  }, [backend]);

  return {
    models,
    loading,
    error,
    actionError,
    acting,
    reload,
    setActive,
    reloadCheckpoints,
  };
}
