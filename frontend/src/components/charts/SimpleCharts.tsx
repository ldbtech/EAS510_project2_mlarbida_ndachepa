/**
 * Dependency-free SVG charts for the RL dashboard. Kept small on purpose:
 * a grouped bar chart and a multi-series line chart with legends.
 */

export interface BarDatum {
  id: string;
  label: string;
  value: number;
  color: string;
}

export interface ComparisonBarsProps {
  data: BarDatum[];
  /** Format a bar value, e.g. (v) => `${Math.round(v * 100)}%`. */
  formatValue: (value: number) => string;
  /** Shared scale max; defaults to the data max with 10% headroom. */
  max?: number;
  ariaLabel: string;
}

/** Horizontal bars with value labels — one row per agent. */
export function ComparisonBars({
  data,
  formatValue,
  max,
  ariaLabel,
}: ComparisonBarsProps) {
  const dataMax = Math.max(0.0001, ...data.map((d) => d.value));
  const scale = max ?? dataMax * 1.1;
  return (
    <div role="img" aria-label={ariaLabel} className="space-y-2.5">
      {data.map((d) => {
        const pct = Math.min(100, Math.max(0, (d.value / scale) * 100));
        return (
          <div key={d.id}>
            <div className="mb-1 flex items-baseline justify-between gap-2 text-[13px]">
              <span className="font-semibold text-zinc-700 dark:text-zinc-200">
                {d.label}
              </span>
              <span className="font-bold text-zinc-900 tabular-nums dark:text-white">
                {formatValue(d.value)}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-black/[0.07] dark:bg-white/10">
              <div
                className="h-full rounded-full transition-[width] duration-500"
                style={{ width: `${pct}%`, backgroundColor: d.color }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export interface LinePoint {
  x: number;
  y: number;
}

export interface LineSeries {
  id: string;
  label: string;
  color: string;
  points: LinePoint[];
  /** Hide from the chart but keep in the legend (dimmed). */
  hidden?: boolean;
}

export interface MultiLineChartProps {
  series: LineSeries[];
  width?: number;
  height?: number;
  formatX: (x: number) => string;
  formatY: (y: number) => string;
  ariaLabel: string;
  /** Optional y-domain override, e.g. [0, 1] for rates. */
  yDomain?: [number, number];
}

const PAD = { top: 12, right: 12, bottom: 28, left: 44 };

/** Multi-series SVG line chart with gridlines and end-point dots. */
export function MultiLineChart({
  series,
  width = 560,
  height = 260,
  formatX,
  formatY,
  ariaLabel,
  yDomain,
}: MultiLineChartProps) {
  const visible = series.filter((s) => !s.hidden && s.points.length > 0);
  const allX = visible.flatMap((s) => s.points.map((p) => p.x));
  const allY = visible.flatMap((s) => s.points.map((p) => p.y));
  const xMin = allX.length > 0 ? Math.min(...allX) : 0;
  const xMax = allX.length > 0 ? Math.max(...allX) : 1;
  const autoMin = allY.length > 0 ? Math.min(...allY) : 0;
  const autoMax = allY.length > 0 ? Math.max(...allY) : 1;
  const [yMin, yMax] = yDomain ?? [
    Math.min(0, autoMin),
    autoMax === autoMin ? autoMin + 1 : autoMax * 1.05,
  ];
  const spanX = xMax - xMin || 1;
  const spanY = yMax - yMin || 1;

  const innerW = width - PAD.left - PAD.right;
  const innerH = height - PAD.top - PAD.bottom;
  const px = (x: number) => PAD.left + ((x - xMin) / spanX) * innerW;
  const py = (y: number) =>
    PAD.top + (1 - (y - yMin) / spanY) * innerH;

  const ticks = 4;
  const gridYs = Array.from(
    { length: ticks + 1 },
    (_, i) => yMin + (spanY * i) / ticks,
  );

  return (
    <div>
      <svg
        role="img"
        aria-label={ariaLabel}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
      >
        {gridYs.map((v, i) => (
          <g key={i}>
            <line
              x1={PAD.left}
              x2={width - PAD.right}
              y1={py(v)}
              y2={py(v)}
              stroke="currentColor"
              strokeOpacity={0.12}
              strokeWidth={1}
            />
            <text
              x={PAD.left - 8}
              y={py(v) + 4}
              textAnchor="end"
              fontSize={11}
              fill="currentColor"
              opacity={0.6}
            >
              {formatY(v)}
            </text>
          </g>
        ))}
        {[xMin, xMin + spanX / 2, xMax].map((v, i) => (
          <text
            key={i}
            x={px(v)}
            y={height - 8}
            textAnchor={i === 0 ? "start" : i === 2 ? "end" : "middle"}
            fontSize={11}
            fill="currentColor"
            opacity={0.6}
          >
            {formatX(v)}
          </text>
        ))}
        {visible.map((s) => {
          const d = s.points
            .map((p, i) => `${i === 0 ? "M" : "L"}${px(p.x)},${py(p.y)}`)
            .join(" ");
          const last = s.points[s.points.length - 1];
          return (
            <g key={s.id}>
              <path
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={2.5}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle
                cx={px(last.x)}
                cy={py(last.y)}
                r={4}
                fill={s.color}
                strokeWidth={2}
                className="stroke-white dark:stroke-zinc-900"
              />
            </g>
          );
        })}
      </svg>
      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
        {series.map((s) => (
          <span
            key={s.id}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-600 dark:text-zinc-300"
            style={s.hidden ? { opacity: 0.4 } : undefined}
          >
            <span
              aria-hidden
              className="size-2.5 rounded-full"
              style={{ backgroundColor: s.color }}
            />
            {s.label}
          </span>
        ))}
      </div>
    </div>
  );
}
