import { useMemo, useRef, useState } from "react";
import { Download, RefreshCw, Trophy, Upload } from "lucide-react";
import type {
  AgentMetricsResponse,
  JobProgressPoint,
  MetricsSplit,
  SudokuBackend,
  TrainingJobDetail,
} from "../../api/backend";
import { AGENT_IDS, AGENT_META } from "../../types/agents";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card, SectionTitle } from "../ui/Card";
import { SegmentedControl } from "../ui/SegmentedControl";
import { Skeleton } from "../ui/Stat";
import { useAgentMetrics } from "../../hooks/useAgentMetrics";
import { useTrainingJob, useTrainingJobs } from "../../hooks/useTrainingJobs";
import { messageOfGameError } from "../../hooks/gameErrors";
import {
  parseTrainingExport,
  trainingFilename,
} from "../../lib/training";
import { downloadJson, readJsonFile } from "../../lib/files";
import {
  ComparisonBars,
  MultiLineChart,
  type LineSeries,
} from "../charts/SimpleCharts";
import { MissingModelPanel } from "./MissingModelPanel";

export interface PerformanceViewProps {
  backend: SudokuBackend;
}

type CurveMetric = "success_rate" | "average_reward";

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function compactSteps(v: number): string {
  return v >= 1000 ? `${(v / 1000).toFixed(0)}k` : `${Math.round(v)}`;
}

/**
 * RL performance dashboard: evaluation table + comparison bars + training
 * curves for double_q / ddqn / ppo. Reads everything through
 * `backend.fetchAgentMetrics()`, so pointing at FastAPI is a config change.
 */
export function PerformanceView({ backend }: PerformanceViewProps) {
  const [size, setSize] = useState(4);
  const { data, loading, error, reload } = useAgentMetrics(backend, size);
  const [split, setSplit] = useState<MetricsSplit>("held_out");
  const [curveMetric, setCurveMetric] =
    useState<CurveMetric>("success_rate");

  const rows = useMemo(
    () =>
      (data?.evaluations ?? []).filter(
        (r) => r.split === split && r.algorithm in AGENT_META,
      ),
    [data, split],
  );

  const best = useMemo(() => {
    if (rows.length === 0) return null;
    return rows.reduce((a, b) =>
      b.success_rate > a.success_rate ? b : a,
    );
  }, [rows]);

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-28 w-full !rounded-[20px]" />
        <div className="grid gap-4 md:grid-cols-3">
          <Skeleton className="h-44 w-full !rounded-[20px]" />
          <Skeleton className="h-44 w-full !rounded-[20px]" />
          <Skeleton className="h-44 w-full !rounded-[20px]" />
        </div>
        <p className="text-center text-sm font-medium text-zinc-500 dark:text-zinc-400">
          Loading agent metrics…
        </p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="space-y-4">
        <Card>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <SectionTitle>RL performance</SectionTitle>
            <SegmentedControl<number>
              ariaLabel="Metrics board size"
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
        </Card>
        {backend.id === "http" ? (
          <MissingModelPanel
            key={size}
            backend={backend}
            size={size}
            onReady={reload}
          />
        ) : (
          <Card className="text-center">
            <SectionTitle className="text-center">Metrics unavailable</SectionTitle>
            <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-300">
              {error ?? "No metrics returned."}
            </p>
            <Button
              size="sm"
              variant="tonal"
              className="mt-4"
              onClick={reload}
              icon={<RefreshCw className="size-4" aria-hidden />}
            >
              Retry
            </Button>
          </Card>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {data.simulated && (
        <div
          role="note"
          className="rounded-2xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-[13px] font-medium text-amber-800 dark:text-amber-200"
        >
          Preview with bundled sample numbers — connect the FastAPI backend
          to plot real training. Missing models train automatically.
        </div>
      )}
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <SectionTitle>RL performance</SectionTitle>
              <Badge variant="info">
                {data.size}×{data.size} · pool {data.pool_size}
              </Badge>
              {data.simulated && (
                <Badge variant="warning">Simulated preview</Badge>
              )}
              {backend.id === "http" && !data.simulated && (
                <Badge variant="success">Live backend</Badge>
              )}
            </div>
            <p className="mt-2 max-w-2xl text-[13px] leading-5 text-zinc-600 dark:text-zinc-300">
              How the three trained policies compare. Held-out boards were
              never seen in training; the training split shows memorized-pool
              performance.
              {data.simulated
                ? " Curves are a simulated preview ending at the measured training rates."
                : " Curves come from the latest training job for the active model."}
            </p>
          </div>
          <div className="flex flex-col gap-2">
            <SegmentedControl<number>
              ariaLabel="Metrics board size"
              value={size}
              onChange={setSize}
              size="sm"
              options={[
                { value: 4, label: "4×4" },
                { value: 6, label: "6×6" },
                { value: 9, label: "9×9" },
              ]}
            />
            <SegmentedControl<MetricsSplit>
              ariaLabel="Evaluation split"
              value={split}
              onChange={setSplit}
              size="sm"
              options={[
                { value: "held_out", label: "Held-out" },
                { value: "training", label: "Training" },
              ]}
            />
          </div>
        </div>
      </Card>

      <div className="grid gap-4 md:grid-cols-3">
        {AGENT_IDS.map((id) => {
          const row = rows.find((r) => r.algorithm === id);
          const meta = AGENT_META[id];
          const isBest = best?.algorithm === id;
          if (!row) return null;
          return (
            <Card key={id} className="relative">
              {isBest && (
                <span className="absolute top-4 right-4 text-amber-500">
                  <Trophy className="size-4" aria-hidden />
                </span>
              )}
              <div className="flex items-center gap-2">
                <span
                  aria-hidden
                  className="size-2.5 rounded-full"
                  style={{ backgroundColor: meta.color }}
                />
                <SectionTitle>{meta.label}</SectionTitle>
              </div>
              <p className="mt-2 text-3xl font-bold tabular-nums">
                {pct(row.success_rate)}
              </p>
              <p className="text-xs font-medium text-zinc-500 dark:text-zinc-400">
                solved {row.solved} / {row.episodes} puzzles
              </p>
              <dl className="mt-3 space-y-1.5 text-[13px]">
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500 dark:text-zinc-400">
                    Avg reward
                  </dt>
                  <dd className="font-bold tabular-nums">
                    {row.average_reward.toFixed(2)}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500 dark:text-zinc-400">
                    Avg steps
                  </dt>
                  <dd className="font-bold tabular-nums">
                    {row.average_steps.toFixed(1)}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500 dark:text-zinc-400">
                    Dead ends
                  </dt>
                  <dd className="font-bold tabular-nums">{row.dead_ends}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-zinc-500 dark:text-zinc-400">Eval time</dt>
                  <dd className="font-bold tabular-nums">
                    {row.evaluation_seconds.toFixed(2)}s
                  </dd>
                </div>
              </dl>
            </Card>
          );
        })}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <SectionTitle>Success rate by agent</SectionTitle>
          <div className="mt-3 text-zinc-900 dark:text-white">
            <ComparisonBars
              ariaLabel={`Success rate comparison, ${split} split`}
              data={rows.map((r) => ({
                id: r.algorithm,
                label: AGENT_META[r.algorithm as keyof typeof AGENT_META].label,
                value: r.success_rate,
                color:
                  AGENT_META[r.algorithm as keyof typeof AGENT_META].color,
              }))}
              formatValue={pct}
              max={1}
            />
          </div>
        </Card>
        <Card>
          <SectionTitle>Average reward by agent</SectionTitle>
          <div className="mt-3 text-zinc-900 dark:text-white">
            <ComparisonBars
              ariaLabel={`Average reward comparison, ${split} split`}
              data={rows.map((r) => ({
                id: r.algorithm,
                label: AGENT_META[r.algorithm as keyof typeof AGENT_META].label,
                value: r.average_reward,
                color:
                  AGENT_META[r.algorithm as keyof typeof AGENT_META].color,
              }))}
              formatValue={(v) => v.toFixed(1)}
            />
          </div>
        </Card>
      </div>

      <TrainingCurvesCard
        key={`${backend.id}-${data.model_id}`}
        backend={backend}
        data={data}
        curveMetric={curveMetric}
        onMetricChange={setCurveMetric}
      />

      <Card padding="none" className="overflow-hidden">
        <div className="p-4 pb-2 sm:px-5">
          <SectionTitle>Evaluation details</SectionTitle>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[13px]">
            <thead>
              <tr className="border-y border-black/[0.07] text-xs text-zinc-500 uppercase dark:border-white/10 dark:text-zinc-400">
                <th className="px-4 py-2 font-bold sm:px-5">Agent</th>
                <th className="px-3 py-2 font-bold">Split</th>
                <th className="px-3 py-2 text-right font-bold">Solved</th>
                <th className="px-3 py-2 text-right font-bold">Success</th>
                <th className="px-3 py-2 text-right font-bold">Reward</th>
                <th className="px-3 py-2 text-right font-bold">Steps</th>
                <th className="px-3 py-2 text-right font-bold">Time</th>
              </tr>
            </thead>
            <tbody>
              {(data.evaluations ?? [])
                .filter((r) => r.algorithm in AGENT_META)
                .map((r) => (
                  <tr
                    key={`${r.algorithm}-${r.split}`}
                    className="border-b border-black/[0.05] last:border-0 dark:border-white/[0.06]"
                  >
                    <td className="px-4 py-2 font-semibold sm:px-5">
                      <span className="inline-flex items-center gap-2">
                        <span
                          aria-hidden
                          className="size-2 rounded-full"
                          style={{
                            backgroundColor:
                              AGENT_META[
                                r.algorithm as keyof typeof AGENT_META
                              ].color,
                          }}
                        />
                        {
                          AGENT_META[r.algorithm as keyof typeof AGENT_META]
                            .label
                        }
                      </span>
                    </td>
                    <td className="px-3 py-2 text-zinc-600 dark:text-zinc-300">
                      {r.split === "held_out" ? "Held-out" : "Training"}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {r.solved}/{r.episodes}
                    </td>
                    <td className="px-3 py-2 text-right font-bold tabular-nums">
                      {pct(r.success_rate)}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {r.average_reward.toFixed(2)}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {r.average_steps.toFixed(1)}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {r.evaluation_seconds.toFixed(2)}s
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

function seriesFromJobPoints(
  points: JobProgressPoint[],
  metric: CurveMetric,
): LineSeries[] {
  const byAlgo = new Map<string, { x: number; y: number }[]>();
  for (const p of points) {
    // Live jobs track reward (success rate only exists in the mock preview).
    const y = metric === "average_reward" ? p.mean_reward : null;
    if (y === null || y === undefined || Number.isNaN(y)) continue;
    const list = byAlgo.get(p.algorithm) ?? [];
    list.push({ x: p.step, y });
    byAlgo.set(p.algorithm, list);
  }
  return [...byAlgo.entries()].map(([algo, pts]) => ({
    id: algo,
    label: AGENT_META[algo as keyof typeof AGENT_META]?.label ?? algo,
    color: AGENT_META[algo as keyof typeof AGENT_META]?.color ?? "#71717a",
    points: pts,
  }));
}

function seriesFromMetrics(
  data: AgentMetricsResponse,
  metric: CurveMetric,
): LineSeries[] {
  return data.training_curves.map((c) => ({
    id: c.agentId,
    label: AGENT_META[c.agentId].label,
    color: AGENT_META[c.agentId].color,
    points: c.points.flatMap((p) => {
      const y =
        metric === "success_rate" ? p.success_rate : p.average_reward;
      return y === null || y === undefined ? [] : [{ x: p.timesteps, y }];
    }),
  }));
}

/**
 * Training curves with history: every job auto-saves on the server, so this
 * card lets you pick which previous run to plot, export a run as JSON, or
 * load an exported JSON file back in.
 */
function TrainingCurvesCard({
  backend,
  data,
  curveMetric,
  onMetricChange,
}: {
  backend: SudokuBackend;
  data: AgentMetricsResponse;
  curveMetric: CurveMetric;
  onMetricChange: (m: CurveMetric) => void;
}) {
  const isLive = backend.id === "http";
  const { jobs } = useTrainingJobs(backend, 5000);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [file, setFile] = useState<{
    name: string;
    detail: TrainingJobDetail;
  } | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  // Jobs are newest-first; keep the runs that reported for this model.
  const matching = useMemo(
    () =>
      jobs.filter((j) => j.model_id === data.model_id && j.points > 0),
    [jobs, data.model_id],
  );
  const effectiveId =
    selectedId !== null && matching.some((j) => j.job_id === selectedId)
      ? selectedId
      : (matching[0]?.job_id ?? null);
  const { job: detail } = useTrainingJob(
    backend,
    isLive && file === null ? effectiveId : null,
  );

  const activeDetail = file?.detail ?? (isLive ? detail : null);
  const series = useMemo(() => {
    if (activeDetail) {
      return seriesFromJobPoints(activeDetail.points_series, curveMetric);
    }
    if (!isLive) return seriesFromMetrics(data, curveMetric);
    return [];
  }, [activeDetail, data, curveMetric, isLive]);

  const sourceLabel = file
    ? `File: ${file.name}`
    : activeDetail
      ? `Run ${activeDetail.job_id.slice(0, 8)} · ${activeDetail.config.algorithm} · ${new Date(activeDetail.created_at * 1000).toLocaleString()}`
      : null;

  const onPickFile = async (picked: File | undefined) => {
    if (!picked) return;
    setFileError(null);
    try {
      const parsed = await readJsonFile(picked);
      setFile({ name: picked.name, detail: parseTrainingExport(parsed) });
    } catch (err) {
      setFileError(messageOfGameError(err));
    } finally {
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <SectionTitle>Training curves</SectionTitle>
          {file && <Badge variant="info">Loaded file</Badge>}
        </div>
        <SegmentedControl<CurveMetric>
          ariaLabel="Training curve metric"
          value={curveMetric}
          onChange={onMetricChange}
          size="sm"
          options={[
            { value: "success_rate", label: "Success rate" },
            { value: "average_reward", label: "Avg reward" },
          ]}
        />
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        {isLive && (
          <select
            aria-label="Training run"
            value={file ? "__file__" : (effectiveId ?? "")}
            disabled={matching.length === 0 && file === null}
            onChange={(e) => {
              const v = e.target.value;
              if (v === "__file__") return;
              setFile(null);
              setSelectedId(v || null);
            }}
            className="h-9 max-w-full cursor-pointer rounded-xl border border-black/10 bg-white px-3 text-[13px] font-semibold text-zinc-900 outline-none focus:border-blue-500 disabled:cursor-not-allowed disabled:opacity-50 dark:border-white/15 dark:bg-zinc-800 dark:text-white"
          >
            {matching.length === 0 && file === null && (
              <option value="">No saved runs</option>
            )}
            {file && (
              <option value="__file__">Loaded: {file.name}</option>
            )}
            {matching.map((j) => (
              <option key={j.job_id} value={j.job_id}>
                {j.job_id.slice(0, 8)} · {j.config.algorithm} ·{" "}
                {j.status}
                {j.created_at
                  ? ` · ${new Date(j.created_at * 1000).toLocaleString()}`
                  : ""}
              </option>
            ))}
          </select>
        )}
        <input
          ref={fileRef}
          type="file"
          accept="application/json,.json"
          className="hidden"
          aria-label="Load training run JSON"
          onChange={(e) => void onPickFile(e.target.files?.[0])}
        />
        <Button
          size="sm"
          variant="tonal"
          onClick={() => fileRef.current?.click()}
          icon={<Upload className="size-4" aria-hidden />}
        >
          Load JSON
        </Button>
        {activeDetail && (
          <>
            <Button
              size="sm"
              variant="ghost"
              onClick={() =>
                downloadJson(trainingFilename(activeDetail), activeDetail)
              }
              icon={<Download className="size-4" aria-hidden />}
            >
              Export JSON
            </Button>
            {file && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  setFile(null);
                  setFileError(null);
                }}
              >
                Clear file
              </Button>
            )}
          </>
        )}
      </div>
      {sourceLabel && (
        <p className="mt-2 text-xs font-medium text-zinc-500 dark:text-zinc-400">
          Plotting {sourceLabel}
          {activeDetail?.status === "running" ? " (updating live)" : ""}
        </p>
      )}
      {fileError && (
        <p role="alert" className="mt-2 text-[13px] font-medium text-red-600 dark:text-red-400">
          {fileError}
        </p>
      )}

      <div className="mt-3 text-zinc-900 dark:text-white">
        {series.some((s) => s.points.length > 0) ? (
          <MultiLineChart
            ariaLabel={`Training ${curveMetric === "success_rate" ? "success rate" : "average reward"} over timesteps`}
            series={series}
            formatX={compactSteps}
            formatY={
              curveMetric === "success_rate"
                ? (v) => `${Math.round(v * 100)}%`
                : (v) => v.toFixed(0)
            }
            yDomain={curveMetric === "success_rate" ? [0, 1] : undefined}
          />
        ) : (
          <p className="rounded-2xl bg-black/[0.03] p-4 text-center text-[13px] text-zinc-500 dark:bg-white/[0.05] dark:text-zinc-400">
            {data.simulated
              ? "No curve data."
              : curveMetric === "success_rate"
                ? "Success rate is not tracked mid-training — switch to Avg reward, or run a job from the Train view."
                : "No training job has reported for this model yet — run one from the Train view."}
          </p>
        )}
      </div>
      <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
        X axis: environment timesteps. Runs auto-save on the server under
        models/…/jobs/ — pick any previous run above, or export JSON to
        archive it.
      </p>
    </Card>
  );
}
