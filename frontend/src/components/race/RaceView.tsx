import { useEffect, useRef, useState } from "react";
import {
  Download,
  Flag,
  History,
  Pause,
  Play,
  RotateCcw,
  Swords,
  Trash2,
  Trophy,
  Upload,
} from "lucide-react";
import type { SudokuBackend } from "../../api/backend";
import { AGENT_META, type AgentId } from "../../types/agents";
import type {
  BoardSpec,
  Difficulty,
  Grid,
  NotesGrid,
} from "../../types/sudoku";
import { formatTime } from "../../lib/format";
import { downloadJson, readJsonFile } from "../../lib/files";
import {
  deleteRaceFromHistory,
  loadRaceHistory,
  parseSavedRace,
  raceFilename,
  saveRaceToHistory,
  type SavedRace,
  type SavedRacer,
} from "../../lib/raceHistory";
import { messageOfGameError } from "../../hooks/gameErrors";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card, SectionTitle } from "../ui/Card";
import { Slider } from "../ui/Slider";
import { ProgressBar } from "../ui/Stat";
import { MultiLineChart } from "../charts/SimpleCharts";
import { BoardSizeSelector } from "../sudoku/BoardSizeSelector";
import { DifficultySelector } from "../sudoku/DifficultySelector";
import { SudokuBoard } from "../sudoku/SudokuBoard";
import {
  MAX_RACE_SPEED,
  MIN_RACE_SPEED,
  useAgentRace,
} from "../../hooks/useAgentRace";

export interface RaceViewProps {
  backend: SudokuBackend;
}

function emptyNotes(size: number): NotesGrid {
  return Array.from({ length: size }, () =>
    Array.from({ length: size }, () => [] as number[]),
  );
}

function accuracy(moves: number, correct: number): string {
  if (moves === 0) return "—";
  return `${Math.round((correct / moves) * 100)}%`;
}

/** Live and loaded races render through the same snapshot shape. */
interface RaceSnapshot {
  spec: BoardSpec;
  puzzle: Grid;
  racers: SavedRacer[];
  winner: AgentId | null;
  /** Live snapshots show phase badges; loaded ones show final badges. */
  live: boolean;
  running: boolean;
  paused: boolean;
}

/**
 * Three-agent race: the same puzzle is dealt to double_q, ddqn, and ppo,
 * they solve it in lockstep, and a chart tracks % of cells correct.
 * Finished races auto-save locally; any previous race reloads from history
 * or from an exported JSON file.
 */
export function RaceView({ backend }: RaceViewProps) {
  const race = useAgentRace(backend);
  const [validSpec, setValidSpec] = useState<BoardSpec | null>(null);
  const [difficulty, setDifficulty] = useState<Difficulty>("easy");
  const [setupOpen, setSetupOpen] = useState(true);
  const [history, setHistory] = useState<SavedRace[]>(() => loadRaceHistory());
  const [loaded, setLoaded] = useState<SavedRace | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const savedRef = useRef<string | null>(null);

  const loading = race.phase === "loading";
  const hasRace = race.spec !== null && race.puzzle !== null;
  const running = race.phase === "running";
  const finished = race.phase === "finished";

  const startRace = async () => {
    if (!validSpec || loading) return;
    setLoaded(null);
    await race.newRace(validSpec.size, difficulty);
    setSetupOpen(false);
  };

  // Auto-save every finished race so it can be reloaded later.
  useEffect(() => {
    if (!finished || !race.spec || !race.puzzle) return;
    const key = JSON.stringify([
      race.tick,
      race.elapsed,
      race.winner,
      race.racers.map((r) => r.moves),
    ]);
    if (savedRef.current === key) return;
    savedRef.current = key;
    const record: SavedRace = {
      version: 1,
      kind: "sudoku-race",
      id: `race-${Date.now()}`,
      savedAt: Date.now(),
      size: race.spec.size,
      boxRows: race.spec.boxRows,
      boxCols: race.spec.boxCols,
      difficulty: race.difficulty,
      puzzle: race.puzzle.map((row) => [...row]),
      tick: race.tick,
      elapsed: race.elapsed,
      racers: race.racers.map((r) => ({
        agentId: r.agentId,
        grid: r.grid.map((row) => [...row]),
        moves: r.moves,
        correctMoves: r.correctMoves,
        mistakes: r.mistakes,
        solved: r.solved,
        solvedAtTick: r.solvedAtTick,
        progress: [...r.progress],
      })),
      winner: race.winner,
    };
    setHistory(saveRaceToHistory(record));
  }, [finished, race]);

  const snapshot: RaceSnapshot | null = loaded
    ? {
        spec: {
          size: loaded.size,
          boxRows: loaded.boxRows,
          boxCols: loaded.boxCols,
        },
        puzzle: loaded.puzzle,
        racers: loaded.racers,
        winner: loaded.winner,
        live: false,
        running: false,
        paused: false,
      }
    : hasRace && race.spec && race.puzzle
      ? {
          spec: race.spec,
          puzzle: race.puzzle,
          racers: race.racers,
          winner: race.winner,
          live: true,
          running,
          paused: race.phase === "paused",
        }
      : null;

  const onPickFile = async (picked: File | undefined) => {
    if (!picked) return;
    setFileError(null);
    try {
      const parsed = await readJsonFile(picked);
      const record = parseSavedRace(parsed);
      setHistory(saveRaceToHistory(record));
      setLoaded(record);
    } catch (err) {
      setFileError(messageOfGameError(err));
    } finally {
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  const exportLiveRace = () => {
    if (!finished || !race.spec || !race.puzzle) return;
    const latest = loadRaceHistory()[0];
    if (latest) downloadJson(raceFilename(latest), latest);
  };

  return (
    <div className="space-y-4">
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Swords
                className="size-4 text-blue-600 dark:text-blue-400"
                aria-hidden
              />
              <SectionTitle>Agent race</SectionTitle>
              <Badge variant="info">Same puzzle × 3</Badge>
              {backend.id === "mock" && (
                <Badge variant="warning">Simulated preview</Badge>
              )}
              {loaded && <Badge variant="info">Loaded race</Badge>}
              {!loaded && finished && race.winner && (
                <Badge variant="success">
                  Winner: {AGENT_META[race.winner].label}
                </Badge>
              )}
              {loaded && loaded.winner && (
                <Badge variant="success">
                  Winner: {AGENT_META[loaded.winner].label}
                </Badge>
              )}
            </div>
            <p className="mt-2 max-w-2xl text-[13px] leading-5 text-zinc-600 dark:text-zinc-300">
              All three policies solve one shared puzzle move by move. Watch
              the boards fill, then compare time, moves, and accuracy below.
              Finished races auto-save — reload any of them from history.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {loaded ? (
              <Button size="sm" variant="tonal" onClick={() => setLoaded(null)}>
                Back to live
              </Button>
            ) : (
              <>
                <Button
                  size="sm"
                  variant="tonal"
                  onClick={() => setSetupOpen((o) => !o)}
                >
                  {setupOpen ? "Hide setup" : "New race"}
                </Button>
                {hasRace && (
                  <>
                    {running ? (
                      <Button
                        size="sm"
                        onClick={race.pause}
                        icon={<Pause className="size-4" aria-hidden />}
                      >
                        Pause
                      </Button>
                    ) : (
                      <Button
                        size="sm"
                        onClick={race.start}
                        disabled={finished}
                        icon={<Play className="size-4" aria-hidden />}
                      >
                        {race.phase === "paused"
                          ? "Resume"
                          : race.tick > 0
                            ? "Resume"
                            : "Start"}
                      </Button>
                    )}
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={race.reset}
                      icon={<RotateCcw className="size-4" aria-hidden />}
                    >
                      Reset
                    </Button>
                    {finished && (
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={exportLiveRace}
                        icon={<Download className="size-4" aria-hidden />}
                      >
                        Export
                      </Button>
                    )}
                  </>
                )}
              </>
            )}
          </div>
        </div>

        {setupOpen && !loaded && (
          <div className="mt-4 grid gap-4 border-t border-black/[0.07] pt-4 lg:grid-cols-[minmax(0,1fr)_240px_auto] lg:items-end dark:border-white/10">
            <BoardSizeSelector
              backend={backend}
              initialSize={4}
              onValidation={setValidSpec}
            />
            <DifficultySelector value={difficulty} onChange={setDifficulty} />
            <Button
              onClick={startRace}
              disabled={!validSpec || loading}
              loading={loading}
              icon={<Flag className="size-4" aria-hidden />}
            >
              {validSpec
                ? `Race ${validSpec.size}×${validSpec.size}`
                : "Race"}
            </Button>
          </div>
        )}

        {race.error && !loaded && (
          <p
            role="alert"
            className="mt-3 text-[13px] font-medium text-red-600 dark:text-red-400"
          >
            {race.error}
          </p>
        )}

        {hasRace && !loaded && (
          <div className="mt-4 grid gap-3 border-t border-black/[0.07] pt-4 sm:grid-cols-3 dark:border-white/10">
            <Slider
              label="Race speed"
              value={race.speed}
              min={MIN_RACE_SPEED}
              max={MAX_RACE_SPEED}
              step={1}
              onChange={race.setSpeed}
              format={(v) => `${v} moves/s`}
            />
            <div className="flex items-end gap-6 pb-1 text-sm">
              <span>
                <span className="block text-lg font-bold tabular-nums">
                  {formatTime(race.elapsed)}
                </span>
                <span className="text-xs font-medium text-zinc-500 dark:text-zinc-400">
                  Elapsed
                </span>
              </span>
              <span>
                <span className="block text-lg font-bold tabular-nums">
                  {race.tick}
                </span>
                <span className="text-xs font-medium text-zinc-500 dark:text-zinc-400">
                  Ticks
                </span>
              </span>
            </div>
          </div>
        )}

        {loaded && (
          <p className="mt-3 border-t border-black/[0.07] pt-3 text-[13px] text-zinc-600 dark:border-white/10 dark:text-zinc-300">
            {loaded.size}×{loaded.size} · {loaded.difficulty} · raced{" "}
            {new Date(loaded.savedAt).toLocaleString()} ·{" "}
            {formatTime(loaded.elapsed)} · {loaded.tick} ticks.
          </p>
        )}
      </Card>

      {!snapshot && !loading && (
        <Card className="text-center">
          <SectionTitle className="text-center">No race yet</SectionTitle>
          <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-300">
            Pick a board size above and start the race — a 4×4 board finishes
            in seconds and shows the format best.
          </p>
        </Card>
      )}

      {snapshot && <RaceResultCards snapshot={snapshot} />}

      <Card>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <History
              className="size-4 text-blue-600 dark:text-blue-400"
              aria-hidden
            />
            <SectionTitle>Saved races</SectionTitle>
            <Badge variant="neutral">{history.length} saved</Badge>
          </div>
          <div className="flex gap-2">
            <input
              ref={fileRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              aria-label="Load race JSON"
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
          </div>
        </div>
        <p className="mt-2 text-[13px] leading-5 text-zinc-600 dark:text-zinc-300">
          Every finished race auto-saves here (last {10}). Load one to replay
          its boards and chart, or export JSON to archive it.
        </p>
        {fileError && (
          <p role="alert" className="mt-2 text-[13px] font-medium text-red-600 dark:text-red-400">
            {fileError}
          </p>
        )}
        {history.length === 0 ? (
          <p className="mt-3 rounded-2xl bg-black/[0.03] p-4 text-center text-[13px] text-zinc-500 dark:bg-white/[0.05] dark:text-zinc-400">
            Nothing saved yet — finish a race or load a JSON file.
          </p>
        ) : (
          <ol className="mt-3 max-h-64 space-y-2 overflow-y-auto">
            {history.map((h) => (
              <li
                key={h.id}
                className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-2xl border border-black/[0.07] px-3 py-2.5 dark:border-white/10"
              >
                <button
                  type="button"
                  onClick={() => setLoaded(h)}
                  className="min-w-0 flex-1 cursor-pointer text-left"
                >
                  <span className="block truncate text-[13px] font-bold">
                    {h.size}×{h.size} · {h.difficulty}
                    {h.winner ? ` · ${AGENT_META[h.winner].label} won` : ""}
                  </span>
                  <span className="block text-xs text-zinc-500 tabular-nums dark:text-zinc-400">
                    {new Date(h.savedAt).toLocaleString()} ·{" "}
                    {formatTime(h.elapsed)} · {h.tick} ticks
                  </span>
                </button>
                <span className="flex gap-1.5">
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => downloadJson(raceFilename(h), h)}
                    icon={<Download className="size-4" aria-hidden />}
                    aria-label="Export race JSON"
                  >
                    Export
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => {
                      setHistory(deleteRaceFromHistory(h.id));
                      if (loaded?.id === h.id) setLoaded(null);
                    }}
                    icon={<Trash2 className="size-4" aria-hidden />}
                    aria-label="Delete saved race"
                  >
                    Delete
                  </Button>
                </span>
              </li>
            ))}
          </ol>
        )}
      </Card>
    </div>
  );
}

/** Progress chart + three boards, shared by live and loaded races. */
function RaceResultCards({ snapshot }: { snapshot: RaceSnapshot }) {
  const { spec, puzzle, racers, winner, live, running, paused } = snapshot;
  return (
    <>
      <Card>
        <SectionTitle>
          {live ? "Live progress — cells correct" : "Progress — cells correct"}
        </SectionTitle>
        <div className="mt-3 text-zinc-900 dark:text-white">
          <MultiLineChart
            ariaLabel="Share of correct cells per agent"
            series={racers.map((r) => ({
              id: r.agentId,
              label: AGENT_META[r.agentId].label,
              color: AGENT_META[r.agentId].color,
              points: r.progress.map((y, x) => ({ x, y })),
            }))}
            formatX={(x) => `${Math.round(x)}`}
            formatY={(y) => `${Math.round(y * 100)}%`}
            yDomain={[0, 1]}
          />
        </div>
        <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
          X axis: race ticks (one move per agent per tick). Dips are
          mistakes being placed; recoveries are fixes.
        </p>
      </Card>

      <div className="grid gap-4 xl:grid-cols-3">
        {racers.map((r) => {
          const meta = AGENT_META[r.agentId];
          const isWinner = winner === r.agentId;
          const notes = emptyNotes(spec.size);
          return (
            <Card key={r.agentId} padding="sm" className="sm:p-4">
              <div className="mb-3 flex items-center justify-between gap-2">
                <span className="flex items-center gap-2">
                  <span
                    aria-hidden
                    className="size-2.5 rounded-full"
                    style={{ backgroundColor: meta.color }}
                  />
                  <SectionTitle>{meta.label}</SectionTitle>
                </span>
                <span className="flex items-center gap-1.5">
                  {isWinner && (
                    <Trophy
                      className="size-4 text-amber-500"
                      aria-hidden
                    />
                  )}
                  <Badge
                    variant={
                      r.solved ? "success" : running ? "info" : "neutral"
                    }
                    dot={running && !r.solved}
                  >
                    {r.solved
                      ? `Solved · tick ${r.solvedAtTick}`
                      : live
                        ? running
                          ? "Racing"
                          : paused
                            ? "Paused"
                            : "Ready"
                        : "Unfinished"}
                  </Badge>
                </span>
              </div>

              <SudokuBoard
                spec={spec}
                puzzle={puzzle}
                grid={r.grid}
                notes={notes}
                selected={null}
                conflicts={new Set()}
                hintCell={null}
                agentLastMove={null}
                highlightRelated={false}
                highlightSame={false}
                interactive={false}
                onSelect={() => {}}
              />

              <div className="mt-3">
                <ProgressBar
                  ariaLabel={`${meta.label} completion`}
                  value={
                    r.progress.length > 0
                      ? r.progress[r.progress.length - 1]
                      : 0
                  }
                />
              </div>
              <dl className="mt-2 grid grid-cols-3 gap-2 text-center">
                <div className="rounded-xl bg-black/[0.03] px-2 py-1.5 dark:bg-white/[0.05]">
                  <dt className="text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
                    Moves
                  </dt>
                  <dd className="text-sm font-bold tabular-nums">
                    {r.moves}
                  </dd>
                </div>
                <div className="rounded-xl bg-black/[0.03] px-2 py-1.5 dark:bg-white/[0.05]">
                  <dt className="text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
                    Accuracy
                  </dt>
                  <dd className="text-sm font-bold tabular-nums">
                    {accuracy(r.moves, r.correctMoves)}
                  </dd>
                </div>
                <div className="rounded-xl bg-black/[0.03] px-2 py-1.5 dark:bg-white/[0.05]">
                  <dt className="text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
                    Mistakes
                  </dt>
                  <dd className="text-sm font-bold tabular-nums">
                    {r.mistakes}
                  </dd>
                </div>
              </dl>
            </Card>
          );
        })}
      </div>
    </>
  );
}
