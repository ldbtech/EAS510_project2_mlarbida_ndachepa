import { useCallback, useEffect, useRef, useState } from "react";
import { FlaskConical, RefreshCw } from "lucide-react";
import { BackendError, type SudokuBackend } from "../../api/backend";
import {
  defaultModelId,
  findDirConflict,
  suggestModelDir,
} from "../../lib/training";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card, SectionTitle } from "../ui/Card";
import { useTrainingJob } from "../../hooks/useTrainingJobs";
import { messageOfGameError } from "../../hooks/gameErrors";
import { JobDetailCard } from "../train/TrainView";

/** Defaults mirror the terminal flow: full training, default model dir. */
const AUTO_TRAIN = {
  algorithm: "all",
  steps: 102400,
  episodes: 1000,
  pool_size: 1024,
  seed: 42,
} as const;

type Phase = "init" | "waiting" | "live" | "failed";

export interface MissingModelPanelProps {
  backend: SudokuBackend;
  size: number;
  /** Called when training finishes so the parent reloads real metrics. */
  onReady: () => void;
}

/**
 * Self-healing empty state for Performance: when the live backend has no
 * trained model for a size, it attaches to the running job for that size if
 * there is one, otherwise starts full training automatically — then plots
 * the run live and reloads the real dashboard when it finishes.
 */
export function MissingModelPanel({
  backend,
  size,
  onReady,
}: MissingModelPanelProps) {
  const [jobId, setJobId] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>("init");
  const [error, setError] = useState<string | null>(null);
  const [busyNote, setBusyNote] = useState<string | null>(null);
  const [targetDir, setTargetDir] = useState<string | null>(null);
  const [activating, setActivating] = useState(false);
  const [nonce, setNonce] = useState(0);
  const startedRef = useRef(false);
  const activatedRef = useRef(false);
  const { job } = useTrainingJob(backend, jobId);

  /**
   * The default dir may already hold a model trained with different
   * settings (e.g. pool 128 vs our pool 1024) — the backend refuses to
   * mix them, so resolve a fresh experiments dir in that case.
   */
  const resolveDir = useCallback(async (): Promise<string | null> => {
    const models = await backend.listModels();
    const conflict = findDirConflict(
      models,
      size,
      {
        pool_size: AUTO_TRAIN.pool_size,
        seed: AUTO_TRAIN.seed,
        num_clues: null,
      },
      null,
    );
    if (conflict === null) return null;
    const fresh = suggestModelDir(models, size, {
      pool_size: AUTO_TRAIN.pool_size,
      seed: AUTO_TRAIN.seed,
      num_clues: null,
    });
    setTargetDir(fresh);
    return fresh;
  }, [backend, size]);

  const tryStart = useCallback(async () => {
    try {
      const modelDir = await resolveDir();
      const res = await backend.startTrainingJob({
        ...AUTO_TRAIN,
        size,
        num_clues: null,
        model_dir: modelDir,
        force: false,
      });
      setJobId(res.job_id);
      setBusyNote(null);
      setPhase("live");
      return true;
    } catch (err) {
      if (err instanceof BackendError && err.status === 409) {
        setPhase("waiting");
        return false;
      }
      setError(messageOfGameError(err));
      setPhase("failed");
      return false;
    }
  }, [backend, size, resolveDir]);

  // Once per size: attach to an active job for it, else start training.
  useEffect(() => {
    if (startedRef.current) return;
    startedRef.current = true;
    (async () => {
      try {
        const jobs = await backend.listTrainingJobs();
        const active = jobs.find(
          (j) =>
            j.config.size === size &&
            (j.status === "running" || j.status === "queued"),
        );
        if (active) {
          setJobId(active.job_id);
          setPhase("live");
          return;
        }
        const busy = jobs.find(
          (j) => j.status === "running" || j.status === "queued",
        );
        if (busy) {
          setBusyNote(
            `Job ${busy.job_id.slice(0, 8)} (${busy.config.size}×${busy.config.size}) is training — starting automatically when it finishes.`,
          );
        }
        await tryStart();
      } catch (err) {
        setError(messageOfGameError(err));
        setPhase("failed");
      }
    })();
  }, [backend, size, tryStart, nonce]);

  // While another job holds the trainer, wait for it then start.
  useEffect(() => {
    if (phase !== "waiting") return;
    let stopped = false;
    let timer: number | null = null;
    const tick = async () => {
      if (stopped) return;
      try {
        const jobs = await backend.listTrainingJobs();
        const mine = jobs.find(
          (j) =>
            j.config.size === size &&
            (j.status === "running" || j.status === "queued"),
        );
        if (mine) {
          setJobId(mine.job_id);
          setBusyNote(null);
          setPhase("live");
          return;
        }
        const busy = jobs.some(
          (j) => j.status === "running" || j.status === "queued",
        );
        if (!busy) {
          const ok = await tryStart();
          if (ok || stopped) return;
        }
        timer = window.setTimeout(tick, 3000);
      } catch (err) {
        if (stopped) return;
        setError(messageOfGameError(err));
        setPhase("failed");
      }
    };
    timer = window.setTimeout(tick, 3000);
    return () => {
      stopped = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [phase, backend, size, tryStart]);

  // Training finished → serve the fresh model, then reload the dashboard.
  // Without activation, metrics would 404 again and auto-train would loop.
  const done = job?.status === "done";
  useEffect(() => {
    if (!done || !job?.model_id || activatedRef.current) return;
    activatedRef.current = true;
    setActivating(true);
    (async () => {
      try {
        await backend.setActiveModel(size, job.model_id as string);
        onReady();
      } catch (err) {
        setError(
          `Training finished but activating models/${job.model_id} failed: ${messageOfGameError(err)} Activate it from the Train view.`,
        );
        setPhase("failed");
      } finally {
        setActivating(false);
      }
    })();
  }, [done, job, backend, size, onReady]);

  const retry = () => {
    setJobId(null);
    setError(null);
    setBusyNote(null);
    setTargetDir(null);
    setPhase("init");
    startedRef.current = false;
    activatedRef.current = false;
    setNonce((n) => n + 1);
  };

  const stopped =
    job?.status === "cancelled" || job?.status === "error";

  return (
    <div className="space-y-4">
      <Card>
        <div className="flex items-center gap-2">
          <FlaskConical
            className="size-4 text-blue-600 dark:text-blue-400"
            aria-hidden
          />
          <SectionTitle>
            No trained model for {size}×{size} — training now
          </SectionTitle>
          {phase === "live" && job && (
            <Badge variant={job.status === "done" ? "success" : "info"} dot={job.status === "running"}>
              {job.status === "done"
                ? activating
                  ? "Activating model…"
                  : "Done — loading results"
                : job.status}
            </Badge>
          )}
          {phase === "waiting" && <Badge variant="warning">Queued</Badge>}
        </div>
        <p className="mt-2 max-w-2xl text-[13px] leading-5 text-zinc-600 dark:text-zinc-300">
          Performance needs real checkpoints, so training started
          automatically: all three agents,{" "}
          {AUTO_TRAIN.steps.toLocaleString()} steps, pool{" "}
          {AUTO_TRAIN.pool_size}, {AUTO_TRAIN.episodes} eval episodes
          {targetDir !== null && (
            <>
              {" "}into <strong>models/{targetDir}</strong> (models/
              {defaultModelId(size)} already holds different settings)
            </>
          )}
          . Watch it live below — the dashboard appears when it finishes.
          Need different settings? Cancel it and start a custom run from
          the Train view.
        </p>
        {busyNote && phase === "waiting" && (
          <p className="mt-2 text-[13px] text-zinc-500 dark:text-zinc-400">
            {busyNote}
          </p>
        )}
        {phase === "failed" && (
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <p role="alert" className="text-[13px] font-medium text-red-600 dark:text-red-400">
              {error ?? "Could not start training."}
            </p>
            <Button
              size="sm"
              variant="tonal"
              onClick={retry}
              icon={<RefreshCw className="size-4" aria-hidden />}
            >
              Retry
            </Button>
          </div>
        )}
        {stopped && (
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <p className="text-[13px] text-zinc-600 dark:text-zinc-300">
              Training {job?.status} before producing checkpoints — nothing
              to plot yet.
            </p>
            <Button
              size="sm"
              variant="tonal"
              onClick={retry}
              icon={<RefreshCw className="size-4" aria-hidden />}
            >
              Train again
            </Button>
          </div>
        )}
      </Card>

      {jobId !== null && (
        <JobDetailCard
          backend={backend}
          jobId={jobId}
          onChanged={() => {}}
        />
      )}
    </div>
  );
}
