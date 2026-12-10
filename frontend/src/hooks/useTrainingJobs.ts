import { useCallback, useEffect, useState } from "react";
import type {
  SudokuBackend,
  TrainingJobDetail,
  TrainingJobSummary,
} from "../api/backend";
import { messageOfGameError } from "./gameErrors";

export interface TrainingJobsState {
  jobs: TrainingJobSummary[];
  loading: boolean;
  error: string | null;
  reload: () => void;
}

/** Polls the job list while the Train view is open. */
export function useTrainingJobs(
  backend: SudokuBackend,
  pollMs = 2000,
): TrainingJobsState {
  const [jobs, setJobs] = useState<TrainingJobSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    if (backend.id === "mock") {
      setLoading(false);
      return;
    }
    let cancelled = false;
    let timer: number | null = null;
    const fetchList = async (first: boolean) => {
      if (first) setLoading(true);
      try {
        const res = await backend.listTrainingJobs();
        if (!cancelled) {
          setJobs(res);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) setError(messageOfGameError(err));
      } finally {
        if (!cancelled) {
          setLoading(false);
          timer = window.setTimeout(() => void fetchList(false), pollMs);
        }
      }
    };
    void fetchList(true);
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [backend, pollMs, nonce]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);
  return { jobs, loading, error, reload };
}

export interface TrainingJobState {
  job: TrainingJobDetail | null;
  loading: boolean;
  error: string | null;
}

/**
 * Polls one job's detail (progress series + logs). Stops polling once the
 * job reaches a terminal status.
 */
export function useTrainingJob(
  backend: SudokuBackend,
  jobId: string | null,
  pollMs = 2000,
): TrainingJobState {
  const [job, setJob] = useState<TrainingJobDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setJob(null);
    setError(null);
    if (jobId === null || backend.id === "mock") return;
    let cancelled = false;
    let timer: number | null = null;
    setLoading(true);
    const fetchDetail = async () => {
      try {
        const res = await backend.getTrainingJob(jobId);
        if (cancelled) return;
        setJob(res);
        setError(null);
        setLoading(false);
        if (res.status === "running" || res.status === "queued") {
          timer = window.setTimeout(() => void fetchDetail(), pollMs);
        }
      } catch (err) {
        if (cancelled) return;
        setError(messageOfGameError(err));
        setLoading(false);
      }
    };
    void fetchDetail();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [backend, jobId, pollMs]);

  return { job, loading, error };
}
