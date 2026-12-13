/**
 * SVG chart renderer for the Data Science Studio.
 *
 * The backend computes every number; this component only draws. It renders a
 * fixed viewBox so charts stay readable on small screens, includes a legend for
 * multi-series charts, gives every mark a hover title, and offers a table view
 * so identity is never carried by colour alone.
 */
import React, { useRef } from "react";

import type {
  DsChartData,
  DsChartOutput,
  DsChartSeries,
} from "../../interface/DataScienceTypes";

/** Validated categorical order (OKLab CVD checks against the paper surface). */
const SERIES = ["#5B63E0", "#38A9C8", "#F2A600", "#008A17", "#EE7FAC", "#6A4CE2"];
const SEQUENTIAL = ["#EAF6FA", "#C5E6F0", "#93CFE3", "#5FB4D0", "#348FB0", "#1F6C8B", "#134F68"];
const DIVERGING = ["#257DE0", "#6AABF1", "#C5DAF5", "#EFEFEF", "#F4C7C7", "#E77C7D", "#C93033"];
const INK = "#1A1815";
const MUTED = "#5A544B";
const RULE = "#D8D3C7";
const SURFACE = "#FFFFFF";
const GRID = "#E7E2D8";

const WIDTH = 820;
const HEIGHT = 420;
const MARGIN = { top: 24, right: 28, bottom: 56, left: 68 };
const PLOT_W = WIDTH - MARGIN.left - MARGIN.right;
const PLOT_H = HEIGHT - MARGIN.top - MARGIN.bottom;

function fmt(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const magnitude = Math.abs(value);
  if (magnitude >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (magnitude >= 10_000) return `${(value / 1_000).toFixed(0)}K`;
  if (magnitude >= 100) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (magnitude >= 1) return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
  if (magnitude === 0) return "0";
  return value.toPrecision(3);
}

function ticks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0];
  if (min === max) return [min];
  const span = max - min;
  const rough = span / count;
  const power = Math.pow(10, Math.floor(Math.log10(rough)));
  const step = [1, 2, 2.5, 5, 10].map((factor) => factor * power).find((value) => value >= rough) ?? rough;
  const start = Math.ceil(min / step) * step;
  const result: number[] = [];
  for (let value = start; value <= max + step * 0.001; value += step) result.push(value);
  return result.length ? result : [min, max];
}

function linePath(points: { x: number; y: number }[]): string {
  return points
    .map((point, index) => `${index === 0 ? "M" : "L"}${point.x.toFixed(2)} ${point.y.toFixed(2)}`)
    .join(" ");
}

function arc(cx: number, cy: number, radius: number, start: number, end: number): string {
  const large = end - start > Math.PI ? 1 : 0;
  const x1 = cx + radius * Math.cos(start);
  const y1 = cy + radius * Math.sin(start);
  const x2 = cx + radius * Math.cos(end);
  const y2 = cy + radius * Math.sin(end);
  return `M${cx} ${cy} L${x1} ${y1} A${radius} ${radius} 0 ${large} 1 ${x2} ${y2} Z`;
}

function colorFor(index: number): string {
  // Never cycle a categorical hue: past the validated slots, a neutral marks
  // "additional series" while the legend still names them.
  return index < SERIES.length ? SERIES[index] : "#8C857A";
}

function groupColor(name: string | null, groups: string[]): string {
  if (!name) return SERIES[0];
  const index = groups.indexOf(name);
  // Scatter uses all-pairs colour comparison, where only three hues validate.
  if (index < 0 || index >= 3) return "#8C857A";
  return SERIES[index];
}

function AxisLabel({ x, y, children, anchor = "middle" }: { x: number; y: number; children: string; anchor?: "start" | "middle" | "end" }) {
  return (
    <text x={x} y={y} fontSize={11} fill={MUTED} textAnchor={anchor} fontFamily="system-ui, sans-serif">
      {children}
    </text>
  );
}

function Legend({ items }: { items: { name: string; color: string }[] }) {
  if (items.length < 2) return null;
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-small" aria-label="Chart legend">
      {items.map((item) => (
        <span key={item.name} className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="inline-block h-2.5 w-2.5" style={{ backgroundColor: item.color }} />
          {item.name}
        </span>
      ))}
    </div>
  );
}

function ChartDataTable({ chart }: { chart: DsChartOutput }) {
  const data = chart.data;
  const rows: { label: string; values: (string | number | null)[] }[] = [];
  let headers: string[] = [];
  const series = data.series ?? [];
  if (series.length && series[0].points) {
    headers = ["Category", ...series.map((entry) => entry.name ?? "value")];
    (data.categories ?? []).forEach((category) => {
      rows.push({
        label: category,
        values: series.map((entry) => entry.points?.find((point) => point.x === category)?.y ?? null),
      });
    });
  } else if (series.length && series[0].edges) {
    headers = ["Bin start", "Bin end", ...series.map((entry) => entry.name ?? "count")];
    const base = series[0];
    base.counts?.forEach((_count, index) => {
      rows.push({
        label: fmt(base.edges?.[index]),
        values: [base.edges?.[index] ?? null, base.edges?.[index + 1] ?? null, ...series.map((entry) => entry.counts?.[index] ?? null)],
      });
    });
  } else if (data.points?.length) {
    headers = ["x", "y", "group"];
    data.points.slice(0, 200).forEach((point) => {
      rows.push({
        label: String(point.x ?? ""),
        values: [point.x as number, point.y as number, (point.group as string) ?? ""],
      });
    });
  } else if (data.slices?.length) {
    headers = ["Category", "Value", "Share"];
    data.slices.forEach((slice) => rows.push({ label: slice.label, values: [slice.value, slice.share] }));
  } else if (data.x_labels && data.values) {
    headers = ["Row", ...data.x_labels];
    data.y_labels?.forEach((label, rowIndex) => {
      rows.push({ label, values: (data.values?.[rowIndex] ?? []).map((value) => value ?? null) });
    });
  }
  if (!headers.length) {
    return (
      <details className="mt-3">
        <summary className="cursor-pointer text-small text-ink-muted">View chart data</summary>
        <pre className="mt-2 max-h-64 overflow-auto border border-rule bg-paper-raised p-3 text-caption">{JSON.stringify(data, null, 2)}</pre>
      </details>
    );
  }
  return (
    <details className="mt-3">
      <summary className="cursor-pointer text-small text-ink-muted">View data table ({rows.length} rows)</summary>
      <div className="mt-2 max-h-64 overflow-auto border border-rule">
        <table className="w-full text-caption">
          <thead className="sticky top-0 bg-paper-sunken">
            <tr>
              <th className="px-2 py-1 text-left">{headers[0]}</th>
              {headers.slice(1).map((header) => <th key={header} className="px-2 py-1 text-right font-normal">{header}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, 200).map((row, index) => (
              <tr key={`${row.label}-${index}`} className="border-t border-rule">
                <td className="px-2 py-1">{row.label}</td>
                {row.values.map((value, valueIndex) => (
                  <td key={valueIndex} className="px-2 py-1 text-right font-mono">{typeof value === "number" ? fmt(value) : value ?? "—"}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function Empty({ message }: { message: string }) {
  return <p className="py-8 text-center text-small text-ink-muted">{message}</p>;
}

function Cartesians({ data, type }: { data: DsChartData; type: "bar" | "line" | "area" }) {
  const series = data.series ?? [];
  const categories = data.categories ?? [];
  if (!series.length || !categories.length) return <Empty message="No values to draw." />;
  const values = series.flatMap((entry) => entry.points?.map((point) => point.y ?? 0) ?? []);
  const max = Math.max(0, ...values);
  const min = Math.min(0, ...values);
  const yTicks = ticks(min, max, 5);
  const low = Math.min(min, ...yTicks);
  const high = Math.max(max, ...yTicks);
  const y = (value: number) => MARGIN.top + PLOT_H - ((value - low) / (high - low || 1)) * PLOT_H;
  const band = PLOT_W / categories.length;
  const x = (index: number) => MARGIN.left + band * index + band / 2;
  const baseline = y(0);
  return (
    <>
      {yTicks.map((tick) => (
        <g key={tick}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} strokeWidth={1} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end" fontFamily="system-ui, sans-serif">{fmt(tick)}</text>
        </g>
      ))}
      {categories.map((category, index) => {
        const show = categories.length <= 12 || index % Math.ceil(categories.length / 10) === 0;
        return show ? (
          <text key={category} x={x(index)} y={HEIGHT - MARGIN.bottom + 18} fontSize={10} fill={MUTED} textAnchor="middle" fontFamily="system-ui, sans-serif">
            {category.length > 14 ? `${category.slice(0, 13)}…` : category}
          </text>
        ) : null;
      })}
      {type === "bar" &&
        series.map((entry, seriesIndex) => {
          const groupWidth = band * 0.72;
          const barWidth = Math.max(1, Math.min(24, groupWidth / series.length - 2));
          return entry.points?.map((point, index) => {
            if (point.y === null) return null;
            const top = y(point.y);
            const height = Math.abs(baseline - top);
            const left = x(index) - (series.length * (barWidth + 2)) / 2 + seriesIndex * (barWidth + 2);
            const radius = Math.min(4, height);
            const bar = point.y >= 0
              ? `M${left} ${baseline} L${left} ${top + radius} Q${left} ${top} ${left + radius} ${top} L${left + barWidth - radius} ${top} Q${left + barWidth} ${top} ${left + barWidth} ${top + radius} L${left + barWidth} ${baseline} Z`
              : `M${left} ${baseline} L${left} ${top - radius} Q${left} ${top} ${left + radius} ${top} L${left + barWidth - radius} ${top} Q${left + barWidth} ${top} ${left + barWidth} ${top - radius} L${left + barWidth} ${baseline} Z`;
            return (
              <g key={`${seriesIndex}-${index}`}>
                <path d={bar} fill={colorFor(seriesIndex)}>
                  <title>{`${categories[index]} · ${entry.name ?? data.y_label ?? "value"}: ${fmt(point.y)}`}</title>
                </path>
                {series.length === 1 && categories.length <= 10 && (
                  <text x={left + barWidth / 2} y={top - 4} fontSize={10} fill={MUTED} textAnchor="middle">{fmt(point.y)}</text>
                )}
              </g>
            );
          });
        })}
      {type !== "bar" &&
        series.map((entry, seriesIndex) => {
          const points = (entry.points ?? [])
            .map((point, index) => ({ x: x(index), y: y(point.y ?? 0) }))
            .filter((_point, index) => entry.points?.[index]?.y !== null);
          if (!points.length) return null;
          if (type === "area") {
            const area = `${linePath(points)} L${points[points.length - 1].x} ${baseline} L${points[0].x} ${baseline} Z`;
            return (
              <g key={seriesIndex}>
                <path d={area} fill={colorFor(seriesIndex)} opacity={0.1} />
                <path d={linePath(points)} fill="none" stroke={colorFor(seriesIndex)} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                {points.map((point, index) => (
                  <circle key={index} cx={point.x} cy={point.y} r={2.6} fill={colorFor(seriesIndex)}>
                    <title>{`${entry.points?.[index]?.x} · ${entry.name ?? "value"}: ${fmt(entry.points?.[index]?.y)}`}</title>
                  </circle>
                ))}
              </g>
            );
          }
          return (
            <g key={seriesIndex}>
              <path d={linePath(points)} fill="none" stroke={colorFor(seriesIndex)} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
              {points.map((point, index) => (
                <circle key={index} cx={point.x} cy={point.y} r={3.5} fill={colorFor(seriesIndex)} stroke={SURFACE} strokeWidth={1.5}>
                  <title>{`${entry.points?.[index]?.x} · ${entry.name ?? "value"}: ${fmt(entry.points?.[index]?.y)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={baseline} y2={baseline} stroke={RULE} strokeWidth={1} />
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>{String(data.x_label ?? "")}</AxisLabel>
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">{String(data.y_label ?? "")}</AxisLabel>
      {series.length > 1 && (
        <g transform={`translate(${MARGIN.left + 8}, ${MARGIN.top + 8})`}>
          {series.map((entry, index) => (
            <g key={index} transform={`translate(0, ${index * 16})`}>
              <rect width={9} height={9} fill={colorFor(index)} />
              <text x={14} y={8} fontSize={10} fill={MUTED}>{entry.name ?? `series ${index + 1}`}</text>
            </g>
          ))}
        </g>
      )}
    </>
  );
}

function Pie({ data, donut }: { data: DsChartData; donut: boolean }) {
  const slices = data.slices ?? [];
  if (!slices.length) return <Empty message="No slices to draw." />;
  const total = slices.reduce((sum, slice) => sum + Math.abs(slice.value), 0) || 1;
  let angle = -Math.PI / 2;
  const cx = 260;
  const cy = HEIGHT / 2 - 10;
  const radius = 145;
  return (
    <>
      {slices.map((slice, index) => {
        const span = (Math.abs(slice.value) / total) * Math.PI * 2;
        const start = angle;
        angle += span;
        const mid = start + span / 2;
        const labelX = cx + Math.cos(mid) * (radius + 12);
        const labelY = cy + Math.sin(mid) * (radius + 12);
        return (
          <g key={slice.label}>
            <path d={arc(cx, cy, radius, start, angle)} fill={colorFor(index)} stroke={SURFACE} strokeWidth={2}>
              <title>{`${slice.label}: ${fmt(slice.value)} (${(slice.share * 100).toFixed(1)}%)`}</title>
            </path>
            {slice.share >= 0.06 && (
              <text x={labelX} y={labelY} fontSize={11} fill={MUTED} textAnchor={Math.cos(mid) < 0 ? "end" : "start"}>
                {slice.label.length > 16 ? `${slice.label.slice(0, 15)}…` : slice.label} · {(slice.share * 100).toFixed(1)}%
              </text>
            )}
          </g>
        );
      })}
      {donut && <circle cx={cx} cy={cy} r={78} fill={SURFACE} />}
      <g transform={`translate(560, 60)`}>
        {slices.map((slice, index) => (
          <g key={slice.label} transform={`translate(0, ${index * 20})`}>
            <rect width={10} height={10} fill={colorFor(index)} />
            <text x={16} y={9} fontSize={11} fill={INK}>{slice.label.length > 22 ? `${slice.label.slice(0, 21)}…` : slice.label}</text>
            <text x={210} y={9} fontSize={11} fill={MUTED} textAnchor="end">{fmt(slice.value)}</text>
          </g>
        ))}
      </g>
    </>
  );
}

function Histogram({ data }: { data: DsChartData }) {
  const series = data.series ?? [];
  if (!series.length || !series[0].edges) return <Empty message="No histogram bins." />;
  const edges = series[0].edges ?? [];
  const counts = series.flatMap((entry) => entry.counts ?? []);
  const max = Math.max(1, ...counts);
  const bins = edges.length - 1;
  const band = PLOT_W / Math.max(1, bins);
  const y = (value: number) => MARGIN.top + PLOT_H - (value / max) * PLOT_H;
  const seriesCount = series.length;
  return (
    <>
      {ticks(0, max, 4).map((tick) => (
        <g key={tick}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end">{fmt(tick)}</text>
        </g>
      ))}
      {series.map((entry, seriesIndex) =>
        (entry.counts ?? []).map((count, index) => {
          const width = Math.max(0.5, (band - 2) / seriesCount);
          const left = MARGIN.left + band * index + seriesIndex * width;
          const top = y(count);
          const height = MARGIN.top + PLOT_H - top;
          return (
            <rect key={`${seriesIndex}-${index}`} x={left} y={top} width={width - (seriesCount > 1 ? 1 : 1.5)} height={height} fill={colorFor(seriesIndex)} opacity={seriesCount > 1 ? 0.78 : 1}>
              <title>{`${fmt(edges[index])}–${fmt(edges[index + 1])}: ${count}`}</title>
            </rect>
          );
        })
      )}
      <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={MARGIN.top + PLOT_H} y2={MARGIN.top + PLOT_H} stroke={RULE} />
      {[0, Math.floor(bins / 2), bins].map((index) => (
        <text key={index} x={MARGIN.left + band * index + (index === bins ? 0 : band / 2)} y={MARGIN.top + PLOT_H + 18} fontSize={10} fill={MUTED} textAnchor="middle">{fmt(edges[index])}</text>
      ))}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>{String(data.x_label ?? "")}</AxisLabel>
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">{String(data.y_label ?? "count")}</AxisLabel>
    </>
  );
}

function BoxPlot({ data }: { data: DsChartData }) {
  const groups = (data.groups ?? []) as { group: string; whisker_low: number; q1: number; median: number; q3: number; whisker_high: number; outliers?: number[] }[];
  if (!groups.length) return <Empty message="No box statistics." />;
  const all = groups.flatMap((group) => [group.whisker_low, group.whisker_high]);
  const min = Math.min(...all);
  const max = Math.max(...all);
  const low = min - (max - min) * 0.05;
  const high = max + (max - min) * 0.05;
  const y = (value: number) => MARGIN.top + PLOT_H - ((value - low) / (high - low || 1)) * PLOT_H;
  const band = PLOT_W / groups.length;
  return (
    <>
      {ticks(low, high, 5).map((tick) => (
        <g key={tick}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end">{fmt(tick)}</text>
        </g>
      ))}
      {groups.map((group, index) => {
        const cx = MARGIN.left + band * index + band / 2;
        const width = Math.min(36, band * 0.36);
        return (
          <g key={group.group}>
            <line x1={cx} x2={cx} y1={y(group.whisker_low)} y2={y(group.whisker_high)} stroke={colorFor(index)} strokeWidth={1.5} />
            <line x1={cx - width / 3} x2={cx + width / 3} y1={y(group.whisker_low)} y2={y(group.whisker_low)} stroke={colorFor(index)} strokeWidth={1.5} />
            <line x1={cx - width / 3} x2={cx + width / 3} y1={y(group.whisker_high)} y2={y(group.whisker_high)} stroke={colorFor(index)} strokeWidth={1.5} />
            <rect x={cx - width / 2} y={y(group.q3)} width={width} height={Math.max(1, y(group.q1) - y(group.q3))} fill={colorFor(index)} opacity={0.18} stroke={colorFor(index)} strokeWidth={1.5} />
            <line x1={cx - width / 2} x2={cx + width / 2} y1={y(group.median)} y2={y(group.median)} stroke={colorFor(index)} strokeWidth={2.5} />
            {group.outliers?.slice(0, 40).map((value, outlierIndex) => (
              <circle key={outlierIndex} cx={cx} cy={y(value)} r={2} fill={colorFor(index)} opacity={0.6}>
                <title>{`${group.group}: outlier ${fmt(value)}`}</title>
              </circle>
            ))}
            <text x={cx} y={MARGIN.top + PLOT_H + 18} fontSize={10} fill={MUTED} textAnchor="middle">{group.group.length > 14 ? `${group.group.slice(0, 13)}…` : group.group}</text>
          </g>
        );
      })}
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">{String(data.y_label ?? "")}</AxisLabel>
    </>
  );
}

function Scatter({ data, bubble }: { data: DsChartData; bubble: boolean }) {
  const points = (data.points ?? []) as { x: number; y: number; group?: string | null; size?: number | null }[];
  if (!points.length) return <Empty message="No points to draw." />;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMin = Math.min(...ys);
  const yMax = Math.max(...ys);
  const x = (value: number) => MARGIN.left + ((value - xMin) / (xMax - xMin || 1)) * PLOT_W;
  const y = (value: number) => MARGIN.top + PLOT_H - ((value - yMin) / (yMax - yMin || 1)) * PLOT_H;
  const groups = Array.from(new Set(points.map((point) => point.group).filter((value): value is string => Boolean(value))));
  const maxSize = (data.size_max as number | null) ?? null;
  const trend = data.trend as { slope: number; intercept: number } | null;
  return (
    <>
      {ticks(yMin, yMax, 5).map((tick) => (
        <g key={`y-${tick}`}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end">{fmt(tick)}</text>
        </g>
      ))}
      {ticks(xMin, xMax, 5).map((tick) => (
        <text key={`x-${tick}`} x={x(tick)} y={MARGIN.top + PLOT_H + 18} fontSize={10} fill={MUTED} textAnchor="middle">{fmt(tick)}</text>
      ))}
      {trend && (
        <line x1={x(xMin)} y1={y(trend.intercept + trend.slope * xMin)} x2={x(xMax)} y2={y(trend.intercept + trend.slope * xMax)} stroke={MUTED} strokeWidth={1.5} strokeDasharray="6 4" />
      )}
      {points.map((point, index) => {
        const radius = bubble
          ? 4 + (maxSize && point.size ? Math.sqrt(Math.abs(point.size) / maxSize) * 16 : 0)
          : 3.5;
        return (
          <circle key={index} cx={x(point.x)} cy={y(point.y)} r={radius} fill={groupColor(point.group ?? null, groups)} opacity={0.68} stroke={SURFACE} strokeWidth={1}>
            <title>{`x ${fmt(point.x)} · y ${fmt(point.y)}${point.group ? ` · ${point.group}` : ""}`}</title>
          </circle>
        );
      })}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>{String(data.x_label ?? "x")}</AxisLabel>
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">{String(data.y_label ?? "y")}</AxisLabel>
      {groups.length > 1 && (
        <g transform={`translate(${MARGIN.left + 8}, ${MARGIN.top + 8})`}>
          {groups.slice(0, 6).map((group, index) => (
            <g key={group} transform={`translate(0, ${index * 16})`}>
              <circle cx={4} cy={4} r={4} fill={groupColor(group, groups)} />
              <text x={14} y={8} fontSize={10} fill={MUTED}>{group}</text>
            </g>
          ))}
        </g>
      )}
    </>
  );
}

function Density({ data }: { data: DsChartData }) {
  const series = (data.series ?? []) as DsChartSeries[];
  const xs = series.flatMap((entry) => entry.x ?? []);
  const ys = series.flatMap((entry) => entry.y ?? []);
  if (!xs.length) return <Empty message="No density estimate." />;
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMax = Math.max(...ys);
  const x = (value: number) => MARGIN.left + ((value - xMin) / (xMax - xMin || 1)) * PLOT_W;
  const y = (value: number) => MARGIN.top + PLOT_H - (value / (yMax || 1)) * PLOT_H;
  return (
    <>
      {ticks(0, yMax, 4).map((tick) => (
        <g key={tick}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end">{fmt(tick)}</text>
        </g>
      ))}
      {series.map((entry, index) => {
        const points = (entry.x ?? []).map((value, pointIndex) => ({ x: x(value), y: y(entry.y?.[pointIndex] ?? 0) }));
        return (
          <g key={index}>
            <path d={`${linePath(points)} L${points[points.length - 1]?.x ?? 0} ${MARGIN.top + PLOT_H} L${points[0]?.x ?? 0} ${MARGIN.top + PLOT_H} Z`} fill={colorFor(index)} opacity={0.08} />
            <path d={linePath(points)} fill="none" stroke={colorFor(index)} strokeWidth={2} />
            {(entry.name ?? "").length > 0 && <text x={points[points.length - 1].x - 4} y={points[points.length - 1].y - 6} fontSize={10} fill={MUTED} textAnchor="end">{entry.name}</text>}
          </g>
        );
      })}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>{String(data.x_label ?? "x")}</AxisLabel>
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">{String(data.y_label ?? "density")}</AxisLabel>
    </>
  );
}

function Heatmap({ data }: { data: DsChartData }) {
  const values = data.values ?? [];
  const xLabels = data.x_labels ?? [];
  const yLabels = data.y_labels ?? [];
  if (!values.length) return <Empty message="No matrix to draw." />;
  const min = Number(data.min ?? 0);
  const max = Number(data.max ?? 1);
  const diverging = min < 0 && max > 0;
  const ramp = diverging ? DIVERGING : SEQUENTIAL;
  const cellW = PLOT_W / Math.max(1, xLabels.length);
  const cellH = PLOT_H / Math.max(1, yLabels.length);
  const color = (value: number | null) => {
    if (value === null || !Number.isFinite(value)) return "#F2F0EA";
    const normalized = diverging ? (value - min) / (max - min || 1) : (value - min) / (max - min || 1);
    const index = Math.max(0, Math.min(ramp.length - 1, Math.round(normalized * (ramp.length - 1))));
    return ramp[index];
  };
  return (
    <>
      {yLabels.map((_label, row) =>
        xLabels.map((xLabel, column) => {
          const value = values[row]?.[column] ?? null;
          const dark = value !== null && (diverging ? Math.abs(value) > (max - min) * 0.42 : value > min + (max - min) * 0.65);
          return (
            <g key={`${row}-${column}`}>
              <rect x={MARGIN.left + column * cellW} y={MARGIN.top + row * cellH} width={cellW - 1} height={cellH - 1} fill={color(value)}>
                <title>{`${yLabels[row]} × ${xLabel}: ${fmt(value)}`}</title>
              </rect>
              {xLabels.length <= 12 && yLabels.length <= 14 && value !== null && (
                <text x={MARGIN.left + column * cellW + cellW / 2} y={MARGIN.top + row * cellH + cellH / 2 + 3} fontSize={9} fill={dark ? "#FFFFFF" : INK} textAnchor="middle">{fmt(value)}</text>
              )}
            </g>
          );
        })
      )}
      {xLabels.map((label, index) => (
        <text key={label} x={MARGIN.left + index * cellW + cellW / 2} y={MARGIN.top + PLOT_H + 16} fontSize={9} fill={MUTED} textAnchor="middle" transform={xLabels.length > 8 ? `rotate(-35 ${MARGIN.left + index * cellW + cellW / 2} ${MARGIN.top + PLOT_H + 16})` : undefined}>
          {label.length > 12 ? `${label.slice(0, 11)}…` : label}
        </text>
      ))}
      {yLabels.map((label, index) => (
        <text key={label} x={MARGIN.left - 8} y={MARGIN.top + index * cellH + cellH / 2 + 3} fontSize={9} fill={MUTED} textAnchor="end">{label.length > 16 ? `${label.slice(0, 15)}…` : label}</text>
      ))}
    </>
  );
}

function ECDF({ data }: { data: DsChartData }) {
  const series = (data.series ?? []) as DsChartSeries[];
  const xs = series.flatMap((entry) => entry.x ?? []);
  if (!xs.length) return <Empty message="No ECDF values." />;
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const x = (value: number) => MARGIN.left + ((value - xMin) / (xMax - xMin || 1)) * PLOT_W;
  const y = (value: number) => MARGIN.top + PLOT_H - value * PLOT_H;
  return (
    <>
      {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
        <g key={tick}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end">{tick.toFixed(2)}</text>
        </g>
      ))}
      {series.map((entry, index) => {
        const points = (entry.x ?? []).map((value, pointIndex) => ({ x: x(value), y: y(entry.y?.[pointIndex] ?? 0) }));
        return <path key={index} d={linePath(points)} fill="none" stroke={colorFor(index)} strokeWidth={2} />;
      })}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>{String(data.x_label ?? "x")}</AxisLabel>
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">cumulative proportion</AxisLabel>
    </>
  );
}

function QQ({ data }: { data: DsChartData }) {
  const points = (data.points ?? []) as { x: number; y: number }[];
  if (!points.length) return <Empty message="No Q-Q values." />;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMin = Math.min(...ys);
  const yMax = Math.max(...ys);
  const x = (value: number) => MARGIN.left + ((value - xMin) / (xMax - xMin || 1)) * PLOT_W;
  const y = (value: number) => MARGIN.top + PLOT_H - ((value - yMin) / (yMax - yMin || 1)) * PLOT_H;
  const ref = data.reference as { slope: number; intercept: number } | undefined;
  return (
    <>
      {ticks(yMin, yMax, 5).map((tick) => (
        <g key={`y-${tick}`}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end">{fmt(tick)}</text>
        </g>
      ))}
      {ref && <line x1={x(xMin)} y1={y(ref.intercept + ref.slope * xMin)} x2={x(xMax)} y2={y(ref.intercept + ref.slope * xMax)} stroke={MUTED} strokeWidth={1.5} strokeDasharray="6 4" />}
      {points.map((point, index) => (
        <circle key={index} cx={x(point.x)} cy={y(point.y)} r={3} fill={SERIES[0]} opacity={0.7}>
          <title>{`theoretical ${fmt(point.x)} · observed ${fmt(point.y)}`}</title>
        </circle>
      ))}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>Theoretical normal quantile</AxisLabel>
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">{String(data.y_label ?? "observed")}</AxisLabel>
    </>
  );
}

function PairPlot({ data }: { data: DsChartData }) {
  const variables = data.variables ?? [];
  const cells = data.cells ?? [];
  if (!variables.length) return <Empty message="No variables for a pair plot." />;
  const size = Math.min(190, PLOT_W / variables.length);
  return (
    <>
      {cells.map((cell, index) => {
        const row = variables.findIndex((variable) => variable.name === cell.row);
        const column = variables.findIndex((variable) => variable.name === cell.column);
        if (row < 0 || column < 0) return null;
        const left = MARGIN.left + column * size;
        const top = MARGIN.top + row * size;
        if (cell.diagonal) {
          const histogram = variables[column].histogram;
          const max = Math.max(1, ...histogram.counts);
          const band = size / Math.max(1, histogram.counts.length);
          return (
            <g key={index}>
              {histogram.counts.map((count, bin) => (
                <rect key={bin} x={left + bin * band} y={top + size - (count / max) * (size - 10)} width={Math.max(1, band - 1)} height={(count / max) * (size - 10)} fill={SERIES[0]} opacity={0.5} />
              ))}
            </g>
          );
        }
        const points = (cell.points ?? []) as { x: number; y: number }[];
        if (!points.length) return null;
        const xs = points.map((point) => point.x);
        const ys = points.map((point) => point.y);
        const xMin = Math.min(...xs);
        const xMax = Math.max(...xs);
        const yMin = Math.min(...ys);
        const yMax = Math.max(...ys);
        return (
          <g key={index}>
            <rect x={left} y={top} width={size - 2} height={size - 2} fill={SURFACE} stroke={RULE} />
            {points.slice(0, 220).map((point, pointIndex) => (
              <circle key={pointIndex} cx={left + ((point.x - xMin) / (xMax - xMin || 1)) * (size - 6) + 3} cy={top + size - 3 - ((point.y - yMin) / (yMax - yMin || 1)) * (size - 6)} r={1.3} fill={SERIES[0]} opacity={0.55} />
            ))}
          </g>
        );
      })}
      {variables.map((variable, index) => (
        <text key={variable.name} x={MARGIN.left + index * size + size / 2} y={MARGIN.top + variables.length * size + 16} fontSize={9} fill={MUTED} textAnchor="middle">{variable.name.length > 12 ? `${variable.name.slice(0, 11)}…` : variable.name}</text>
      ))}
      {variables.map((variable, index) => (
        <text key={`y-${variable.name}`} x={MARGIN.left - 8} y={MARGIN.top + index * size + size / 2} fontSize={9} fill={MUTED} textAnchor="end">{variable.name.length > 14 ? `${variable.name.slice(0, 13)}…` : variable.name}</text>
      ))}
    </>
  );
}

function Parallel({ data }: { data: DsChartData }) {
  const dimensions = data.dimensions ?? [];
  const rows = data.rows ?? [];
  if (!dimensions.length || !rows.length) return <Empty message="No parallel-coordinates rows." />;
  const groups = Array.from(new Set(rows.map((row) => row.group).filter((value): value is string => Boolean(value))));
  const x = (index: number) => MARGIN.left + (index / Math.max(1, dimensions.length - 1)) * PLOT_W;
  const y = (value: number) => MARGIN.top + PLOT_H - value * PLOT_H;
  return (
    <>
      {dimensions.map((dimension, index) => (
        <g key={dimension}>
          <line x1={x(index)} x2={x(index)} y1={MARGIN.top} y2={MARGIN.top + PLOT_H} stroke={GRID} />
          <text x={x(index)} y={MARGIN.top + PLOT_H + 18} fontSize={9} fill={MUTED} textAnchor="middle">{dimension.length > 14 ? `${dimension.slice(0, 13)}…` : dimension}</text>
        </g>
      ))}
      {rows.slice(0, 200).map((row, index) => (
        <path key={index} d={linePath(row.values.map((value, dimension) => ({ x: x(dimension), y: y(value) })))} fill="none" stroke={groupColor(row.group, groups)} strokeWidth={1.2} opacity={0.4} />
      ))}
      {groups.length > 1 && (
        <g transform={`translate(${MARGIN.left + 8}, ${MARGIN.top + 8})`}>
          {groups.slice(0, 6).map((group, index) => (
            <g key={group} transform={`translate(0, ${index * 16})`}>
              <rect width={9} height={9} fill={groupColor(group, groups)} />
              <text x={14} y={8} fontSize={10} fill={MUTED}>{group}</text>
            </g>
          ))}
        </g>
      )}
    </>
  );
}

function Radar({ data }: { data: DsChartData }) {
  const indicators = data.indicators ?? [];
  const series = data.series ?? [];
  if (!indicators.length || !series.length) return <Empty message="No radar indicators." />;
  const cx = WIDTH / 2;
  const cy = HEIGHT / 2;
  const radius = Math.min(PLOT_W, PLOT_H) / 2 - 30;
  const point = (index: number, value: number, maximum: number) => {
    const angle = (Math.PI * 2 * index) / indicators.length - Math.PI / 2;
    const scaled = (value / (maximum || 1)) * radius;
    return { x: cx + Math.cos(angle) * scaled, y: cy + Math.sin(angle) * scaled };
  };
  return (
    <>
      {[0.25, 0.5, 0.75, 1].map((level) => (
        <polygon key={level} points={indicators.map((indicator, index) => { const p = point(index, indicator.max * level, indicator.max); return `${p.x},${p.y}`; }).join(" ")} fill="none" stroke={GRID} />
      ))}
      {indicators.map((indicator, index) => {
        const p = point(index, indicator.max, indicator.max);
        return (
          <g key={indicator.name}>
            <line x1={cx} y1={cy} x2={p.x} y2={p.y} stroke={GRID} />
            <text x={p.x + (p.x - cx) * 0.08} y={p.y + (p.y - cy) * 0.08} fontSize={9} fill={MUTED} textAnchor={p.x < cx - 5 ? "end" : "start"}>{indicator.name.length > 14 ? `${indicator.name.slice(0, 13)}…` : indicator.name}</text>
          </g>
        );
      })}
      {series.map((entry, seriesIndex) => {
        const points = entry.values?.map((value, index) => point(index, value, indicators[index]?.max ?? 1)) ?? [];
        return (
          <g key={seriesIndex}>
            <polygon points={points.map((p) => `${p.x},${p.y}`).join(" ")} fill={colorFor(seriesIndex)} fillOpacity={0.12} stroke={colorFor(seriesIndex)} strokeWidth={2} />
            {points.map((p, index) => <circle key={index} cx={p.x} cy={p.y} r={3} fill={colorFor(seriesIndex)} />)}
          </g>
        );
      })}
    </>
  );
}

function Sankey({ data }: { data: DsChartData }) {
  const nodes = (data.nodes ?? []) as { name: string }[];
  const links = (data.links ?? []) as { source: string; target: string; value: number }[];
  if (!nodes.length || !links.length) return <Empty message="No network to draw." />;
  const sources = Array.from(new Set(links.map((link) => link.source)));
  const targets = Array.from(new Set(links.map((link) => link.target).filter((target) => !sources.includes(target))));
  const left = MARGIN.left + 30;
  const right = WIDTH - MARGIN.right - 100;
  const position = (_name: string, index: number, list: string[]) => MARGIN.top + ((index + 0.5) / Math.max(1, list.length)) * PLOT_H;
  const nodeY = (name: string) => {
    const sourceIndex = sources.indexOf(name);
    if (sourceIndex >= 0) return position(name, sourceIndex, sources);
    const targetIndex = targets.indexOf(name);
    return position(name, Math.max(0, targetIndex), targets);
  };
  const maxValue = Math.max(...links.map((link) => link.value), 1);
  return (
    <>
      {links.map((link, index) => {
        const y1 = nodeY(link.source);
        const y2 = nodeY(link.target);
        const width = Math.max(1, (link.value / maxValue) * 18);
        return (
          <path key={index} d={`M${left + 90} ${y1} C${(left + right) / 2} ${y1}, ${(left + right) / 2} ${y2}, ${right - 10} ${y2}`} fill="none" stroke={colorFor(sources.indexOf(link.source))} strokeWidth={width} opacity={0.35}>
            <title>{`${link.source} → ${link.target}: ${fmt(link.value)}`}</title>
          </path>
        );
      })}
      {sources.map((name, index) => (
        <g key={`s-${name}`}>
          <rect x={left} y={nodeY(name) - 9} width={90} height={18} fill={colorFor(index)} />
          <text x={left + 88} y={nodeY(name) + 4} fontSize={10} fill={SURFACE} textAnchor="end">{name.length > 16 ? `${name.slice(0, 15)}…` : name}</text>
        </g>
      ))}
      {targets.map((name, index) => (
        <g key={`t-${name}`}>
          <rect x={right} y={nodeY(name) - 9} width={90} height={18} fill={colorFor(index + 1)} />
          <text x={right + 6} y={nodeY(name) + 4} fontSize={10} fill={SURFACE}>{name.length > 16 ? `${name.slice(0, 15)}…` : name}</text>
        </g>
      ))}
    </>
  );
}

function Treemap({ data }: { data: DsChartData }) {
  const nodes = (data.nodes ?? []) as { path: string[]; name: string; value: number }[];
  if (!nodes.length) return <Empty message="No hierarchy to draw." />;
  const leaves = nodes.filter((node) => !nodes.some((other) => other.path.length > node.path.length && other.path.slice(0, node.path.length).join("/") === node.path.join("/")));
  const total = leaves.reduce((sum, node) => sum + Math.max(0, node.value), 0) || 1;
  const sorted = [...leaves].sort((a, b) => b.value - a.value);
  let cursor = MARGIN.left;
  return (
    <>
      {sorted.map((node, index) => {
        const width = Math.max(2, (Math.max(0, node.value) / total) * PLOT_W);
        const left = cursor;
        cursor += width;
        return (
          <g key={node.path.join("/")}>
            <rect x={left} y={MARGIN.top} width={Math.max(1, width - 2)} height={PLOT_H} fill={colorFor(index)} opacity={0.82}>
              <title>{`${node.path.join(" › ")}: ${fmt(node.value)}`}</title>
            </rect>
            {width > 46 && (
              <text x={left + width / 2} y={MARGIN.top + PLOT_H / 2} fontSize={9} fill={SURFACE} textAnchor="middle">{node.name.length > 9 ? `${node.name.slice(0, 8)}…` : node.name}</text>
            )}
          </g>
        );
      })}
    </>
  );
}

function Candlestick({ data }: { data: DsChartData }) {
  const candles = data.candles ?? [];
  if (!candles.length) return <Empty message="No OHLC rows." />;
  const low = Math.min(...candles.map((candle) => candle.low));
  const high = Math.max(...candles.map((candle) => candle.high));
  const band = PLOT_W / candles.length;
  const y = (value: number) => MARGIN.top + PLOT_H - ((value - low) / (high - low || 1)) * PLOT_H;
  return (
    <>
      {ticks(low, high, 5).map((tick) => (
        <g key={tick}>
          <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} />
          <text x={MARGIN.left - 8} y={y(tick) + 4} fontSize={11} fill={MUTED} textAnchor="end">{fmt(tick)}</text>
        </g>
      ))}
      {candles.map((candle, index) => {
        const cx = MARGIN.left + band * index + band / 2;
        const up = candle.close >= candle.open;
        const color = up ? "#1F7A5A" : "#B3261E";
        return (
          <g key={candle.date}>
            <line x1={cx} x2={cx} y1={y(candle.high)} y2={y(candle.low)} stroke={color} strokeWidth={1} />
            <rect x={cx - Math.max(1, band * 0.3)} y={y(Math.max(candle.open, candle.close))} width={Math.max(2, band * 0.6)} height={Math.max(1, Math.abs(y(candle.open) - y(candle.close)))} fill={color}>
              <title>{`${candle.date}: O ${fmt(candle.open)} H ${fmt(candle.high)} L ${fmt(candle.low)} C ${fmt(candle.close)}`}</title>
            </rect>
          </g>
        );
      })}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>{String(data.x_label ?? "date")}</AxisLabel>
    </>
  );
}

function Seasonal({ data }: { data: DsChartData }) {
  const trendSeries = (data.trend_series as { date: string; value: number }[] | undefined) ?? [];
  const panels = [
    { name: "Observed", series: data.observed ?? [] },
    { name: "Trend", series: trendSeries },
    { name: "Seasonal", series: data.seasonal ?? [] },
    { name: "Residual", series: data.residual ?? [] },
  ];
  if (!panels[0].series.length) return <Empty message="No decomposition values." />;
  const all = panels.flatMap((panel) => panel.series.map((point) => point.value));
  const min = Math.min(...all);
  const max = Math.max(...all);
  const panelHeight = PLOT_H / panels.length;
  return (
    <>
      {panels.map((panel, panelIndex) => {
        const y = (value: number) => MARGIN.top + panelHeight * panelIndex + panelHeight - ((value - min) / (max - min || 1)) * (panelHeight - 12) - 6;
        const x = (index: number) => MARGIN.left + (index / Math.max(1, panel.series.length - 1)) * PLOT_W;
        const points = panel.series.map((point, index) => ({ x: x(index), y: y(point.value) }));
        return (
          <g key={panel.name}>
            <text x={MARGIN.left - 8} y={MARGIN.top + panelHeight * panelIndex + 12} fontSize={10} fill={MUTED} textAnchor="end">{panel.name}</text>
            <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={MARGIN.top + panelHeight * (panelIndex + 1)} y2={MARGIN.top + panelHeight * (panelIndex + 1)} stroke={GRID} />
            {points.length > 1 && <path d={linePath(points)} fill="none" stroke={colorFor(panelIndex)} strokeWidth={1.6} />}
          </g>
        );
      })}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 8}>{String(data.x_label ?? "date")}</AxisLabel>
    </>
  );
}

function GeoMap({ data, density }: { data: DsChartData; density: boolean }) {
  const bounds = data.bounds;
  if (!bounds) return <Empty message="No geographic bounds." />;
  const project = (lat: number, lon: number) => ({
    x: MARGIN.left + ((lon - bounds.min_lon) / (bounds.max_lon - bounds.min_lon || 1)) * PLOT_W,
    y: MARGIN.top + PLOT_H - ((lat - bounds.min_lat) / (bounds.max_lat - bounds.min_lat || 1)) * PLOT_H,
  });
  const points = (data.points ?? []) as { lat: number; lon: number; value?: number | null }[];
  const cells = (data.cells ?? []) as { lat: number; lon: number; count: number }[];
  const maxCount = Math.max(1, ...cells.map((cell) => cell.count));
  return (
    <>
      <rect x={MARGIN.left} y={MARGIN.top} width={PLOT_W} height={PLOT_H} fill="#F2F0EA" stroke={RULE} />
      {density
        ? cells.map((cell, index) => {
            const { x, y } = project(cell.lat, cell.lon);
            const size = 14 + (cell.count / maxCount) * 22;
            return <circle key={index} cx={x} cy={y} r={size / 2} fill={SERIES[0]} opacity={0.12 + (cell.count / maxCount) * 0.55}><title>{`${cell.count} observations near ${fmt(cell.lat)}, ${fmt(cell.lon)}`}</title></circle>;
          })
        : points.map((point, index) => {
            const { x, y } = project(point.lat, point.lon);
            return <circle key={index} cx={x} cy={y} r={3.2} fill={SERIES[0]} opacity={0.62}><title>{`${fmt(point.lat)}, ${fmt(point.lon)}${point.value !== null && point.value !== undefined ? `: ${fmt(point.value)}` : ""}`}</title></circle>;
          })}
      <AxisLabel x={MARGIN.left + PLOT_W / 2} y={HEIGHT - 20}>Longitude</AxisLabel>
      <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">Latitude</AxisLabel>
    </>
  );
}

function Network({ data }: { data: DsChartData }) {
  const nodes = (data.nodes ?? []) as { name: string; degree: number }[];
  const links = (data.links ?? []) as { source: string; target: string; weight: number }[];
  if (!nodes.length) return <Empty message="No network nodes." />;
  const cx = WIDTH / 2;
  const cy = HEIGHT / 2;
  const radius = Math.min(PLOT_W, PLOT_H) / 2 - 30;
  const maxDegree = Math.max(...nodes.map((node) => node.degree), 1);
  const positions = new Map<string, { x: number; y: number }>();
  nodes.forEach((node, index) => {
    const angle = (index / nodes.length) * Math.PI * 2 - Math.PI / 2;
    positions.set(node.name, { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius });
  });
  return (
    <>
      {links.map((link, index) => {
        const source = positions.get(link.source);
        const target = positions.get(link.target);
        if (!source || !target) return null;
        return <line key={index} x1={source.x} y1={source.y} x2={target.x} y2={target.y} stroke={RULE} strokeWidth={Math.min(4, 0.6 + link.weight * 0.5)} />;
      })}
      {nodes.map((node) => {
        const position = positions.get(node.name);
        if (!position) return null;
        const size = 4 + (node.degree / maxDegree) * 10;
        return (
          <g key={node.name}>
            <circle cx={position.x} cy={position.y} r={size} fill={SERIES[0]} opacity={0.85}>
              <title>{`${node.name}: degree ${fmt(node.degree)}`}</title>
            </circle>
            <text x={position.x + size + 3} y={position.y + 3} fontSize={9} fill={MUTED}>{node.name.length > 12 ? `${node.name.slice(0, 11)}…` : node.name}</text>
          </g>
        );
      })}
    </>
  );
}

function plotFor(chart: DsChartOutput): React.ReactNode {
  const data = chart.data;
  switch (chart.chart_type) {
    case "bar":
      return <Cartesians data={data} type="bar" />;
    case "line":
      return <Cartesians data={data} type="line" />;
    case "area":
      return <Cartesians data={data} type="area" />;
    case "pie":
      return <Pie data={data} donut={false} />;
    case "donut":
      return <Pie data={data} donut />;
    case "histogram":
      return <Histogram data={data} />;
    case "box":
      return <BoxPlot data={data} />;
    case "violin": {
      const groups = (data.groups ?? []) as { group: string; x: number[]; density: number[] }[];
      if (!groups.length) return <Empty message="No violin densities." />;
      const all = groups.flatMap((group) => group.x);
      const min = Math.min(...all);
      const max = Math.max(...all);
      const band = PLOT_W / groups.length;
      return (
        <>
          {groups.map((group, index) => {
            const cx = MARGIN.left + band * index + band / 2;
            const y = (value: number) => MARGIN.top + PLOT_H - ((value - min) / (max - min || 1)) * PLOT_H;
            const left = group.density.map((density) => cx - density * Math.min(42, band * 0.42));
            const right = group.density.map((density) => cx + density * Math.min(42, band * 0.42));
            const points = group.x.map((value, pointIndex) => ({ x: left[pointIndex], y: y(value) }));
            const rightPoints = group.x.map((value, pointIndex) => ({ x: right[pointIndex], y: y(value) })).reverse();
            return (
              <g key={group.group}>
                <path d={`${linePath(points)} L${rightPoints.map((point) => `${point.x} ${point.y}`).join(" L")} Z`} fill={colorFor(index)} opacity={0.25} stroke={colorFor(index)} strokeWidth={1.4} />
                <text x={cx} y={MARGIN.top + PLOT_H + 18} fontSize={10} fill={MUTED} textAnchor="middle">{group.group}</text>
              </g>
            );
          })}
          <AxisLabel x={16} y={MARGIN.top + PLOT_H / 2} anchor="start">{String(data.y_label ?? "")}</AxisLabel>
        </>
      );
    }
    case "density":
    case "kde":
      return <Density data={data} />;
    case "scatter":
      return <Scatter data={data} bubble={false} />;
    case "bubble":
      return <Scatter data={data} bubble />;
    case "heatmap":
      return <Heatmap data={data} />;
    case "ecdf":
      return <ECDF data={data} />;
    case "qq":
      return <QQ data={data} />;
    case "pairplot":
      return <PairPlot data={data} />;
    case "parallel":
      return <Parallel data={data} />;
    case "radar":
      return <Radar data={data} />;
    case "sankey":
      return <Sankey data={data} />;
    case "treemap":
    case "sunburst":
      return <Treemap data={data} />;
    case "candlestick":
      return <Candlestick data={data} />;
    case "seasonal":
      return <Seasonal data={data} />;
    case "geo_point":
      return <GeoMap data={data} density={false} />;
    case "geo_density":
      return <GeoMap data={data} density />;
    case "network":
      return <Network data={data} />;
    default:
      return <Empty message={`No renderer for "${chart.chart_type}". Open the data table for the computed values.`} />;
  }
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function safeFilename(title: string, extension: string): string {
  const base = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60);
  return `${base || "chart"}.${extension}`;
}

export default function ChartCanvas({ chart, height = 420 }: { chart: DsChartOutput; height?: number }) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const series = chart.data.series ?? [];
  const legendItems = chart.chart_type === "scatter" || chart.chart_type === "bubble"
    ? Array.from(new Set((chart.data.points ?? []).map((point) => point.group).filter((name): name is string => Boolean(name)))).slice(0, 6).map((name, index) => ({ name, color: SERIES[index] ?? "#8C857A" }))
    : series.length > 1
      ? series.map((entry, index) => ({ name: entry.name ?? `Series ${index + 1}`, color: colorFor(index) }))
      : [];
  const exportSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const source = new XMLSerializer().serializeToString(node);
    downloadBlob(new Blob([source], { type: "image/svg+xml;charset=utf-8" }), safeFilename(chart.title, "svg"));
  };

  const exportPng = () => {
    const node = svgRef.current;
    if (!node) return;
    const source = new XMLSerializer().serializeToString(node);
    const image = new Image();
    image.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = WIDTH;
      canvas.height = HEIGHT;
      const context = canvas.getContext("2d");
      if (!context) return;
      context.fillStyle = SURFACE;
      context.fillRect(0, 0, WIDTH, HEIGHT);
      context.drawImage(image, 0, 0, WIDTH, HEIGHT);
      canvas.toBlob((blob) => {
        if (blob) downloadBlob(blob, safeFilename(chart.title, "png"));
      }, "image/png");
    };
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(source)}`;
  };

  return (
    <figure className="min-w-0">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        style={{ height, width: "100%" }}
        role="img"
        aria-label={chart.title}
        className="overflow-visible"
      >
        <rect width={WIDTH} height={HEIGHT} fill={SURFACE} />
        {plotFor(chart)}
      </svg>
      <Legend items={legendItems} />
      <div className="mt-2 flex flex-wrap gap-3 text-caption">
        <button type="button" onClick={exportSvg} className="underline">Download SVG</button>
        <button type="button" onClick={exportPng} className="underline">Download PNG</button>
      </div>
      <ChartDataTable chart={chart} />
      {chart.notes.length > 0 && (
        <figcaption className="mt-2 text-caption text-ink-muted">{chart.notes.join(" ")}</figcaption>
      )}
    </figure>
  );
}