import { useEffect, useMemo, useRef, useState } from "react";
import {
  FlaskConical,
  HardDriveDownload,
  Play,
  RefreshCw,
  Square,
} from "lucide-react";
import type {
  ModelSummary,
  SudokuBackend,
  TrainingJobSummary,
  TrainingStatus,
} from "../../api/backend";
import {
  findDirConflict,
  suggestModelDir,
  type TrainingSettings,
} from "../../lib/training";
import { AGENT_IDS, AGENT_META } from "../../types/agents";
import { Badge, type BadgeVariant } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card, SectionTitle } from "../ui/Card";
import { Field, Input } from "../ui/Field";
import { SegmentedControl } from "../ui/SegmentedControl";
import { ProgressBar } from "../ui/Stat";
import { Switch } from "../ui/Switch";
import { MultiLineChart } from "../charts/SimpleCharts";
import { useModels } from "../../hooks/useModels";
import { useTrainingJob, useTrainingJobs } from "../../hooks/useTrainingJobs";
import { messageOfGameError } from "../../hooks/gameErrors";

export interface TrainViewProps {
  backend: SudokuBackend;
}

type TrainAlgorithm = "all" | "double_q" | "ddqn" | "ppo";
type CurveMetric = "reward" | "epsilon";

const STATUS_BADGE: Record<TrainingStatus, BadgeVariant> = {
  queued: "neutral",
  running: "info",
  done: "success",
  error: "danger",
  cancelled: "warning",
};

function shortId(id: string): string {
  return id.slice(0, 8);
}

function stamp(t: number | null): string {
  if (!t) return "—";
  return new Date(t * 1000).toLocaleString();
}

function pct(success: number): string {
  return `${(success * 100).toFixed(1)}%`;
}

/**
 * Training + models console. Starts background jobs on the FastAPI backend,
 * streams their progress into live charts, and picks which model dir serves
 * each board size. On the mock backend it explains how to connect instead.
 */
export function TrainView({ backend }: TrainViewProps) {
  const isMock = backend.id === "mock";
  const { jobs, loading, error, reload } = useTrainingJobs(backend);
  const models = useModels(backend);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  // Auto-select the newest job; keep the user's pick while it exists.
  useEffect(() => {
    if (selectedId === null && jobs.length > 0) {
      setSelectedId(jobs[0].job_id);
    } else if (
      selectedId !== null &&
      jobs.length > 0 &&
      !jobs.some((j) => j.job_id === selectedId)
    ) {
      setSelectedId(jobs[0].job_id);
    }
  }, [jobs, selectedId]);

  if (isMock) {
    return (
      <Card className="text-center">
        <FlaskConical
          className="mx-auto size-8 text-blue-600 dark:text-blue-400"
          aria-hidden
        />
        <SectionTitle className="mt-3 text-center">
          Live training needs the FastAPI backend
        </SectionTitle>
        <p className="mx-auto mt-2 max-w-xl text-sm leading-6 text-zinc-600 dark:text-zinc-300">
          This view starts real training runs and streams their progress, so
          it only works against the Python server — the mock backend has
          nothing to train. Start it, then point the frontend at it:
        </p>
        <pre className="mx-auto mt-4 max-w-xl overflow-x-auto rounded-2xl bg-black/[0.05] p-4 text-left text-[13px] leading-6 tabular-nums dark:bg-white/[0.07]">
{`cd envir
python -m uvicorn server:app --port 8000

# frontend/.env
VITE_API_URL=http://localhost:8000
VITE_USE_MOCK=false`}
        </pre>
        <p className="mt-3 text-xs text-zinc-500 dark:text-zinc-400">
          Terminal training keeps working as before:{" "}
          <code>python main.py train --size 9 …</code>
        </p>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      <NewJobCard
        backend={backend}
        models={models.models}
        busy={jobs.some(
          (j) => j.status === "running" || j.status === "queued",
        )}
        onStarted={(id) => {
          setSelectedId(id);
          reload();
        }}
      />

      <div className="grid gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <Card>
          <div className="flex items-center justify-between gap-2">
            <SectionTitle>Jobs</SectionTitle>
            <Button size="sm" variant="ghost" onClick={reload} aria-label="Refresh jobs">
              <RefreshCw className="size-4" aria-hidden />
            </Button>
          </div>
          {loading && jobs.length === 0 && (
            <p className="mt-2 text-sm text-zinc-500">Loading…</p>
          )}
          {error && (
            <p role="alert" className="mt-2 text-[13px] font-medium text-red-600 dark:text-red-400">
              {error}
            </p>
          )}
          {!loading && !error && jobs.length === 0 && (
            <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-300">
              No training jobs yet. Start one above — it trains in the
              background while you watch.
            </p>
          )}
          <ol className="mt-2 max-h-[420px] space-y-2 overflow-y-auto">
            {jobs.map((job) => (
              <JobRow
                key={job.job_id}
                job={job}
                selected={job.job_id === selectedId}
                onSelect={() => setSelectedId(job.job_id)}
              />
            ))}
          </ol>
        </Card>

        <JobDetailCard
          backend={backend}
          jobId={selectedId}
          onChanged={reload}
        />
      </div>

      <ModelsCard models={models} backendId={backend.id} />
    </div>
  );
}

// --- new job form -----------------------------------------------------------

function NewJobCard({
  backend,
  models,
  busy,
  onStarted,
}: {
  backend: SudokuBackend;
  models: ModelSummary[];
  busy: boolean;
  onStarted: (jobId: string) => void;
}) {
  const [algorithm, setAlgorithm] = useState<TrainAlgorithm>("all");
  const [size, setSize] = useState(9);
  const [steps, setSteps] = useState("102400");
  const [episodes, setEpisodes] = useState("1000");
  const [poolSize, setPoolSize] = useState("1024");
  const [numClues, setNumClues] = useState("");
  const [seed, setSeed] = useState("42");
  const [modelDir, setModelDir] = useState("");
  const [force, setForce] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const stepsNum = Number.parseInt(steps, 10);
  const stepsValid =
    Number.isInteger(stepsNum) && stepsNum > 0 && stepsNum % 512 === 0;

  const settings: TrainingSettings = {
    pool_size: Math.max(1, Number.parseInt(poolSize, 10) || 1),
    seed: Number.parseInt(seed, 10) || 0,
    num_clues:
      numClues.trim() === "" ? null : Number.parseInt(numClues, 10),
  };
  // The backend rejects a job whose settings differ from the target dir's
  // config.json — surface that here with a one-click fresh dir instead.
  const conflict = findDirConflict(
    models,
    size,
    settings,
    modelDir.trim() === "" ? null : modelDir.trim(),
  );
  const suggestion =
    conflict !== null ? suggestModelDir(models, size, settings) : null;

  const start = async () => {
    if (starting || !stepsValid) return;
    if (conflict !== null) {
      setError(
        `models/${conflict.model.id} was already trained with different settings (${conflict.mismatches.join("; ")}). Use the suggested fresh dir or match its settings.`,
      );
      return;
    }
    setStarting(true);
    setError(null);
    try {
      const res = await backend.startTrainingJob({
        algorithm,
        size,
        steps: stepsNum,
        episodes: Math.max(1, Number.parseInt(episodes, 10) || 1),
        pool_size: settings.pool_size,
        num_clues: settings.num_clues,
        seed: settings.seed,
        model_dir: modelDir.trim() === "" ? null : modelDir.trim(),
        force,
      });
      onStarted(res.job_id);
    } catch (err) {
      setError(messageOfGameError(err));
    } finally {
      setStarting(false);
    }
  };

  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FlaskConical
            className="size-4 text-blue-600 dark:text-blue-400"
            aria-hidden
          />
          <SectionTitle>New training run</SectionTitle>
          {busy && <Badge variant="info" dot>Job running</Badge>}
        </div>
        <Button
          size="sm"
          onClick={start}
          disabled={!stepsValid || starting}
          loading={starting}
          icon={<Play className="size-4" aria-hidden />}
        >
          Start training
        </Button>
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div>
          <p className="mb-1.5 text-[13px] font-semibold text-zinc-700 dark:text-zinc-200">
            Algorithm
          </p>
          <SegmentedControl<TrainAlgorithm>
            ariaLabel="Training algorithm"
            value={algorithm}
            onChange={setAlgorithm}
            size="sm"
            options={[
              { value: "all", label: "All three" },
              { value: "double_q", label: "Dbl-Q" },
              { value: "ddqn", label: "DDQN" },
              { value: "ppo", label: "PPO" },
            ]}
          />
        </div>
        <div>
          <p className="mb-1.5 text-[13px] font-semibold text-zinc-700 dark:text-zinc-200">
            Board size
          </p>
          <SegmentedControl<number>
            ariaLabel="Training board size"
            value={size}
            onChange={setSize}
            size="sm"
            options={[
              { value: 4, label: "4×4" },
              { value: 6, label: "6×6" },
              { value: 9, label: "9×9" },
            ]}
          />
        </div>
      </div>

      <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Field
          label="Steps"
          hint="Multiple of 512."
          error={!stepsValid ? "Must be a positive multiple of 512." : null}
        >
          <Input
            inputMode="numeric"
            value={steps}
            invalid={!stepsValid}
            onChange={(e) => setSteps(e.target.value.replace(/[^0-9]/g, ""))}
          />
        </Field>
        <Field label="Eval episodes" hint="Per algorithm per split.">
          <Input
            inputMode="numeric"
            value={episodes}
            onChange={(e) => setEpisodes(e.target.value.replace(/[^0-9]/g, ""))}
          />
        </Field>
        <Field label="Pool size" hint="Training puzzles.">
          <Input
            inputMode="numeric"
            value={poolSize}
            onChange={(e) => setPoolSize(e.target.value.replace(/[^0-9]/g, ""))}
          />
        </Field>
        <Field label="Seed">
          <Input
            inputMode="numeric"
            value={seed}
            onChange={(e) =>
              setSeed(e.target.value.replace(/[^0-9]/g, ""))
            }
          />
        </Field>
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <Field
          label="Clues (optional)"
          hint="Blank = half the cells, like the terminal default."
        >
          <Input
            inputMode="numeric"
            placeholder="auto"
            value={numClues}
            onChange={(e) => setNumClues(e.target.value.replace(/[^0-9]/g, ""))}
          />
        </Field>
        <Field
          label="Model dir (optional)"
          hint="Under models/, e.g. experiments/9x9_clues_65."
        >
          <Input
            placeholder={`${size}x${size} (default)`}
            value={modelDir}
            onChange={(e) => setModelDir(e.target.value)}
          />
        </Field>
      </div>

      {conflict !== null && suggestion !== null && (
        <div
          role="alert"
          className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-2xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-[13px] text-amber-800 dark:text-amber-200"
        >
          <span>
            <strong>models/{conflict.model.id}</strong> already trained with{" "}
            {conflict.mismatches.join("; ")} — the backend refuses to mix
            settings in one dir.
          </span>
          <Button
            size="sm"
            variant="tonal"
            onClick={() => {
              setModelDir(suggestion);
              setError(null);
            }}
          >
            Use {suggestion}
          </Button>
        </div>
      )}

      <div className="mt-4">
        <Switch
          label="Force retrain"
          description="Overwrite existing checkpoints instead of skipping them."
          checked={force}
          onChange={setForce}
        />
      </div>

      {busy && (
        <p className="mt-3 text-[13px] text-zinc-500 dark:text-zinc-400">
          One job trains at a time — this one will be refused until the
          running job finishes.
        </p>
      )}
      {error && (
        <p role="alert" className="mt-3 text-[13px] font-medium text-red-600 dark:text-red-400">
          {error}
        </p>
      )}
    </Card>
  );
}

// --- jobs list ------------------------------------------------------------------

function JobRow({
  job,
  selected,
  onSelect,
}: {
  job: TrainingJobSummary;
  selected: boolean;
  onSelect: () => void;
}) {
  const last = job.last_point;
  const frac =
    last && last.steps_total > 0 ? last.step / last.steps_total : 0;
  const algoLabel =
    job.config.algorithm === "all"
      ? "All three"
      : (AGENT_META[job.config.algorithm as keyof typeof AGENT_META]?.label ??
        job.config.algorithm);
  return (
    <li>
      <button
        type="button"
        onClick={onSelect}
        aria-current={selected}
        className={
          selected
            ? "w-full cursor-pointer rounded-2xl border border-blue-600/50 bg-blue-600/[0.06] p-3 text-left dark:bg-blue-500/10"
            : "w-full cursor-pointer rounded-2xl border border-black/[0.07] p-3 text-left hover:bg-black/[0.03] dark:border-white/10 dark:hover:bg-white/[0.05]"
        }
      >
        <span className="flex items-center justify-between gap-2">
          <span className="font-mono text-xs font-bold text-zinc-500 dark:text-zinc-400">
            {shortId(job.job_id)}
          </span>
          <Badge variant={STATUS_BADGE[job.status]} dot={job.status === "running"}>
            {job.status}
          </Badge>
        </span>
        <span className="mt-1 block text-[13px] font-semibold">
          {algoLabel} · {job.config.size}×{job.config.size}
        </span>
        <span className="mt-0.5 block truncate text-xs text-zinc-500 dark:text-zinc-400">
          {job.current_algorithm
            ? `training ${job.current_algorithm} · `
            : ""}
          {job.model_id ? `models/${job.model_id}` : "starting…"}
        </span>
        {(job.status === "running" || job.status === "queued") && (
          <span className="mt-2 block">
            <ProgressBar
              ariaLabel="Training progress"
              value={job.status === "queued" ? 0 : frac}
            />
            {last && (
              <span className="mt-1 block text-[11px] text-zinc-500 tabular-nums dark:text-zinc-400">
                step {last.step.toLocaleString()} /{" "}
                {last.steps_total.toLocaleString()}
              </span>
            )}
          </span>
        )}
      </button>
    </li>
  );
}

// --- job detail -----------------------------------------------------------------

export function JobDetailCard({
  backend,
  jobId,
  onChanged,
}: {
  backend: SudokuBackend;
  jobId: string | null;
  onChanged: () => void;
}) {
  const { job, loading, error } = useTrainingJob(backend, jobId);
  const [metric, setMetric] = useState<CurveMetric>("reward");
  const [cancelling, setCancelling] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const logRef = useRef<HTMLOListElement>(null);

  useEffect(() => {
    setConfirming(false);
  }, [jobId]);

  // Keep the live log pinned to the bottom.
  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [job?.logs.length]);

  const series = useMemo(() => {
    if (!job) return [];
    const byAlgo = new Map<string, { x: number; y: number }[]>();
    for (const p of job.points_series) {
      const y =
        metric === "reward"
          ? (p.mean_reward ?? null)
          : (p.epsilon ?? null);
      if (y === null || y === undefined || Number.isNaN(y)) continue;
      const list = byAlgo.get(p.algorithm) ?? [];
      list.push({ x: p.step, y });
      byAlgo.set(p.algorithm, list);
    }
    return [...byAlgo.entries()].map(([algo, points]) => ({
      id: algo,
      label:
        AGENT_META[algo as keyof typeof AGENT_META]?.label ?? algo,
      color:
        AGENT_META[algo as keyof typeof AGENT_META]?.color ?? "#71717a",
      points,
    }));
  }, [job, metric]);

  if (jobId === null) {
    return (
      <Card>
        <SectionTitle>Job detail</SectionTitle>
        <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-300">
          Select a job to watch its live curves and logs.
        </p>
      </Card>
    );
  }

  if (loading && !job) {
    return (
      <Card>
        <SectionTitle>Job {shortId(jobId)}</SectionTitle>
        <p className="mt-2 text-sm text-zinc-500">Loading…</p>
      </Card>
    );
  }

  if (error || !job) {
    return (
      <Card>
        <SectionTitle>Job {shortId(jobId)}</SectionTitle>
        <p role="alert" className="mt-2 text-sm text-red-600 dark:text-red-400">
          {error ?? "Job not found."}
        </p>
      </Card>
    );
  }

  const running = job.status === "running" || job.status === "queued";

  const cancel = async () => {
    if (!confirming) {
      setConfirming(true);
      window.setTimeout(() => setConfirming(false), 6000);
      return;
    }
    setCancelling(true);
    setActionError(null);
    try {
      await backend.cancelTrainingJob(job.job_id);
      onChanged();
    } catch (err) {
      setActionError(messageOfGameError(err));
    } finally {
      setCancelling(false);
      setConfirming(false);
    }
  };

  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <SectionTitle>Job {shortId(job.job_id)}</SectionTitle>
          <Badge variant={STATUS_BADGE[job.status]} dot={running}>
            {job.status}
          </Badge>
          {job.current_algorithm && (
            <Badge variant="neutral">
              {job.current_algorithm}
            </Badge>
          )}
        </div>
        {running && (
          <Button
            size="sm"
            variant={confirming ? "destructive" : "ghost"}
            onClick={cancel}
            disabled={cancelling}
            loading={cancelling}
            icon={<Square className="size-4" aria-hidden />}
          >
            {confirming ? "Confirm cancel" : "Cancel"}
          </Button>
        )}
      </div>

      <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
        {job.config.algorithm} · {job.config.size}×{job.config.size} ·{" "}
        {job.config.steps.toLocaleString()} steps · pool{" "}
        {job.config.pool_size} ·{" "}
        {job.model_id ? `models/${job.model_id}` : "starting…"} · started{" "}
        {stamp(job.started_at)}
        {job.finished_at ? ` · finished ${stamp(job.finished_at)}` : ""}
      </p>

      {job.error && (
        <p role="alert" className="mt-2 max-h-24 overflow-y-auto rounded-xl bg-red-500/10 p-2 font-mono text-xs text-red-700 dark:text-red-300">
          {job.error}
        </p>
      )}
      {actionError && (
        <p role="alert" className="mt-2 text-[13px] font-medium text-red-600 dark:text-red-400">
          {actionError}
        </p>
      )}

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
        <p className="text-[13px] font-semibold text-zinc-700 dark:text-zinc-200">
          Live curves
        </p>
        <SegmentedControl<CurveMetric>
          ariaLabel="Curve metric"
          value={metric}
          onChange={setMetric}
          size="sm"
          options={[
            { value: "reward", label: "Mean reward" },
            { value: "epsilon", label: "Epsilon" },
          ]}
        />
      </div>
      <div className="mt-2 text-zinc-900 dark:text-white">
        {series.length > 0 ? (
          <MultiLineChart
            ariaLabel={`Training ${metric} over steps`}
            series={series}
            formatX={(x) =>
              x >= 1000 ? `${(x / 1000).toFixed(0)}k` : `${Math.round(x)}`
            }
            formatY={(y) => (metric === "reward" ? y.toFixed(1) : y.toFixed(2))}
          />
        ) : (
          <p className="rounded-2xl bg-black/[0.03] p-4 text-center text-[13px] text-zinc-500 dark:bg-white/[0.05] dark:text-zinc-400">
            {running
              ? "Waiting for the first progress events…"
              : "This job reported no points for this metric."}
          </p>
        )}
      </div>

      <p className="mt-4 text-[13px] font-semibold text-zinc-700 dark:text-zinc-200">
        Log
      </p>
      <ol
        ref={logRef}
        aria-label="Training log"
        className="mt-1.5 max-h-44 space-y-1 overflow-y-auto rounded-2xl bg-black/[0.03] p-3 font-mono text-xs leading-5 dark:bg-white/[0.05]"
      >
        {job.logs.length === 0 && (
          <li className="text-zinc-500">No log lines yet.</li>
        )}
        {job.logs.map((line, i) => (
          <li key={i} className="text-zinc-700 dark:text-zinc-300">
            {line}
          </li>
        ))}
      </ol>

      {job.results && job.results.length > 0 && (
        <>
          <p className="mt-4 text-[13px] font-semibold text-zinc-700 dark:text-zinc-200">
            Evaluation
          </p>
          <div className="mt-1.5 overflow-x-auto rounded-2xl border border-black/[0.07] dark:border-white/10">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="text-zinc-500 uppercase dark:text-zinc-400">
                  <th className="px-3 py-2 font-bold">Agent</th>
                  <th className="px-3 py-2 font-bold">Split</th>
                  <th className="px-3 py-2 text-right font-bold">Solved</th>
                  <th className="px-3 py-2 text-right font-bold">Reward</th>
                </tr>
              </thead>
              <tbody>
                {job.results.map((r) => (
                  <tr
                    key={`${r.algorithm}-${r.split}`}
                    className="border-t border-black/[0.05] dark:border-white/[0.06]"
                  >
                    <td className="px-3 py-1.5 font-semibold">{r.algorithm}</td>
                    <td className="px-3 py-1.5 text-zinc-600 dark:text-zinc-300">
                      {r.split === "held_out" ? "Held-out" : "Training"}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums">
                      {r.solved}/{r.episodes} · {pct(r.success_rate)}
                    </td>
                    <td className="px-3 py-1.5 text-right tabular-nums">
                      {r.average_reward.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </Card>
  );
}

// --- models -----------------------------------------------------------------

function ModelsCard({
  models,
  backendId,
}: {
  models: ReturnType<typeof useModels>;
  backendId: "mock" | "http";
}) {
  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <HardDriveDownload
            className="size-4 text-blue-600 dark:text-blue-400"
            aria-hidden
          />
          <SectionTitle>Models</SectionTitle>
          <Badge variant="neutral">
            {models.models.length} {models.models.length === 1 ? "dir" : "dirs"}
          </Badge>
        </div>
        {backendId === "http" && (
          <Button
            size="sm"
            variant="tonal"
            onClick={() => void models.reloadCheckpoints()}
            disabled={models.acting}
            icon={<RefreshCw className="size-4" aria-hidden />}
          >
            Reload checkpoints
          </Button>
        )}
      </div>
      <p className="mt-2 text-[13px] leading-5 text-zinc-600 dark:text-zinc-300">
        Every trained model dir the server found. The active dir per size
        serves the Solve view and the Performance numbers — switch experiments
        here, including ones you trained in the terminal.
      </p>

      {models.loading && (
        <p className="mt-2 text-sm text-zinc-500">Loading…</p>
      )}
      {models.error && (
        <p role="alert" className="mt-2 text-[13px] font-medium text-red-600 dark:text-red-400">
          {models.error}
        </p>
      )}
      {models.actionError && (
        <p role="alert" className="mt-2 text-[13px] font-medium text-red-600 dark:text-red-400">
          {models.actionError}
        </p>
      )}

      {!models.loading && !models.error && (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-[13px]">
            <thead>
              <tr className="border-y border-black/[0.07] text-xs text-zinc-500 uppercase dark:border-white/10 dark:text-zinc-400">
                <th className="px-2 py-2 font-bold">Model dir</th>
                <th className="px-2 py-2 font-bold">Size</th>
                <th className="px-2 py-2 font-bold">Pool</th>
                <th className="px-2 py-2 font-bold">Clues</th>
                <th className="px-2 py-2 font-bold">Checkpoints</th>
                <th className="px-2 py-2 font-bold">Eval</th>
                <th className="px-2 py-2 text-right font-bold">Serving</th>
              </tr>
            </thead>
            <tbody>
              {models.models.map((m) => (
                <tr
                  key={m.id}
                  className="border-b border-black/[0.05] last:border-0 dark:border-white/[0.06]"
                >
                  <td className="px-2 py-2 font-mono text-xs font-semibold">
                    models/{m.id}
                  </td>
                  <td className="px-2 py-2 tabular-nums">
                    {m.size}×{m.size}
                  </td>
                  <td className="px-2 py-2 tabular-nums">{m.pool_size}</td>
                  <td className="px-2 py-2 tabular-nums">{m.num_clues}</td>
                  <td className="px-2 py-2">
                    <span className="flex gap-1.5">
                      {AGENT_IDS.map((id) => (
                        <span
                          key={id}
                          title={`${AGENT_META[id].label}: ${m.checkpoints[id] ? "present" : "missing"}`}
                          aria-label={`${AGENT_META[id].label} checkpoint ${m.checkpoints[id] ? "present" : "missing"}`}
                          className="grid size-6 place-items-center rounded-full text-[10px] font-bold text-white"
                          style={{
                            backgroundColor: m.checkpoints[id]
                              ? AGENT_META[id].color
                              : undefined,
                            opacity: m.checkpoints[id] ? 1 : 1,
                          }}
                        >
                          {m.checkpoints[id] ? (
                            AGENT_META[id].short.slice(0, 2)
                          ) : (
                            <span className="grid size-6 place-items-center rounded-full bg-black/[0.08] text-zinc-400 dark:bg-white/10">
                              ·
                            </span>
                          )}
                        </span>
                      ))}
                    </span>
                  </td>
                  <td className="px-2 py-2">
                    {m.has_evaluation ? (
                      <Badge variant="success">Yes</Badge>
                    ) : (
                      <Badge variant="neutral">No</Badge>
                    )}
                  </td>
                  <td className="px-2 py-2 text-right">
                    {m.active ? (
                      <Badge variant="info">Active</Badge>
                    ) : backendId === "http" ? (
                      <Button
                        size="sm"
                        variant="tonal"
                        disabled={models.acting}
                        onClick={() => void models.setActive(m.size, m.id)}
                      >
                        Use
                      </Button>
                    ) : (
                      <Badge variant="neutral">—</Badge>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
