"use client";

import { useEffect, useState } from "react";
import {
  Database,
  FileImage,
  Gauge,
  Layers,
  Sparkles,
  Target,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AUGMENTATION_SETTINGS,
  DATASET_INFO,
  PREPROCESSING_STEPS,
  formatCount,
  type DatasetInfo,
} from "@/data/evaluation";
import { API_BASE_URL } from "@/lib/api";

const TOOLTIP_STYLE = {
  borderRadius: 10,
  border: "1px solid #E5E7EB",
  boxShadow: "0 8px 24px rgba(23, 25, 29, 0.08)",
  fontSize: 12,
} as const;

const SPLIT_SERIES = [
  { key: "training" as const, label: "Training", color: "#17191D", dot: "bg-ink" },
  { key: "validation" as const, label: "Validation", color: "#C62828", dot: "bg-accent" },
  { key: "testing" as const, label: "Testing", color: "#D99A28", dot: "bg-warning" },
];

function shortClassName(name: string): string {
  return name.replace(" km/h", "");
}

export function DatasetExplorer() {
  const [dataset, setDataset] = useState<DatasetInfo>(DATASET_INFO);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    fetch(`${API_BASE_URL}/api/dataset`, {
      cache: "no-store",
      signal: controller.signal,
    })
      .then((response) => (response.ok ? response.json() : null))
      .then((data: DatasetInfo | null) => {
        if (
          active &&
          data &&
          typeof data.images === "number" &&
          data.splits &&
          Array.isArray(data.class_distribution)
        ) {
          setDataset(data);
        }
      })
      .catch(() => undefined);

    return () => {
      active = false;
      controller.abort();
    };
  }, []);

  const maxClassTotal = Math.max(
    ...dataset.class_distribution.map(
      (item) => item.training + item.validation + item.testing,
    ),
  );
  const yStep = Math.max(100, Math.ceil(maxClassTotal / 4 / 100) * 100);
  const yMax = yStep * 4;
  const yTicks = Array.from({ length: 5 }, (_, index) => index * yStep);

  const pieData = SPLIT_SERIES.map((series) => ({
    name: series.label,
    value: dataset.splits[series.key],
    color: series.color,
    dot: series.dot,
  }));

  const kpiCards = [
    {
      label: "Total images",
      value: formatCount(dataset.images),
      helper: "Selected GTSRB images · RGB",
      icon: FileImage,
      dark: true,
      wide: true,
    },
    {
      label: "Classes",
      value: String(dataset.classes),
      helper: "Speed Limit 30, 50 & Yield",
      icon: Layers,
      dark: false,
      wide: false,
    },
    {
      label: "Training split",
      value: formatCount(dataset.splits.training),
      helper: `${((dataset.splits.training / dataset.images) * 100).toFixed(1)}% of images`,
      icon: Database,
      dark: false,
      wide: false,
    },
    {
      label: "Validation split",
      value: formatCount(dataset.splits.validation),
      helper: `${((dataset.splits.validation / dataset.images) * 100).toFixed(1)}% of images`,
      icon: Gauge,
      dark: false,
      wide: false,
    },
    {
      label: "Testing split",
      value: formatCount(dataset.splits.testing),
      helper: `${((dataset.splits.testing / dataset.images) * 100).toFixed(1)}% of images`,
      icon: Target,
      dark: false,
      wide: false,
    },
  ];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <span className="rounded-full border border-line bg-white px-3 py-1.5 text-[11px] font-medium text-muted shadow-sm">
          Source · GTSRB
        </span>
        <span className="rounded-full border border-line bg-white px-3 py-1.5 text-[11px] font-medium text-muted shadow-sm">
          Class IDs · 1, 2, 13
        </span>
        <span className="rounded-full border border-line bg-white px-3 py-1.5 text-[11px] font-medium text-muted shadow-sm">
          Processed splits · train / validation / test
        </span>
      </div>

      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-5">
        {kpiCards.map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.label}
              className={`rounded-xl border p-5 shadow-card ${
                card.dark
                  ? "border-ink bg-ink text-white"
                  : "border-line bg-white"
              } ${card.wide ? "col-span-2 sm:col-span-1" : ""}`}
            >
              <div className="flex items-center justify-between gap-2">
                <p
                  className={`text-[10px] font-semibold uppercase tracking-[0.14em] ${
                    card.dark ? "text-white/45" : "text-muted"
                  }`}
                >
                  {card.label}
                </p>
                <Icon
                  size={15}
                  className={card.dark ? "text-white/40" : "text-muted/70"}
                />
              </div>
              <p
                className={`mt-3 text-[26px] font-semibold leading-none tracking-tight tabular-nums ${
                  card.dark ? "text-white" : "text-ink"
                }`}
              >
                {card.value}
              </p>
              <p
                className={`mt-2 text-[11px] ${
                  card.dark ? "text-white/50" : "text-muted"
                }`}
              >
                {card.helper}
              </p>
            </div>
          );
        })}
      </section>

      <section className="grid gap-5 xl:grid-cols-[1.15fr_0.85fr]">
        <article className="min-w-0 rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
                Class distribution
              </p>
              <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
                Three classes, consistent across splits
              </h2>
              <p className="mt-1 text-sm text-muted">
                Image count per class, stacked by dataset split.
              </p>
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-[11px] text-muted">
              {SPLIT_SERIES.map((series) => (
                <span key={series.label} className="inline-flex items-center gap-1.5">
                  <span className={`h-1.5 w-1.5 rounded-full ${series.dot}`} />
                  {series.label}
                </span>
              ))}
            </div>
          </div>

          <div className="mt-5 h-[300px] w-full min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={dataset.class_distribution}
                margin={{ top: 6, right: 4, bottom: 4, left: -14 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  vertical={false}
                  stroke="#EEF0F2"
                />
                <XAxis
                  dataKey="name"
                  tickFormatter={(value) => shortClassName(String(value))}
                  tick={{ fill: "#4B5159", fontSize: 10.5 }}
                  axisLine={false}
                  tickLine={false}
                  interval={0}
                  height={38}
                />
                <YAxis
                  domain={[0, yMax]}
                  ticks={yTicks}
                  width={44}
                  tickFormatter={(value) =>
                    value >= 1000 ? `${value / 1000}k` : String(value)
                  }
                  tick={{ fill: "#777E87", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: "rgba(23, 25, 29, 0.03)" }}
                  contentStyle={TOOLTIP_STYLE}
                  labelStyle={{ color: "#17191D", fontWeight: 600 }}
                  formatter={(value, name) => [
                    formatCount(Number(value)),
                    String(name),
                  ]}
                />
                <Bar
                  dataKey="training"
                  name="Training"
                  stackId="split"
                  fill="#17191D"
                  barSize={52}
                />
                <Bar
                  dataKey="validation"
                  name="Validation"
                  stackId="split"
                  fill="#C62828"
                  barSize={52}
                />
                <Bar
                  dataKey="testing"
                  name="Testing"
                  stackId="split"
                  fill="#D99A28"
                  radius={[4, 4, 0, 0]}
                  barSize={52}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 border-t border-line pt-4">
            <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
              Class totals
            </p>
            <ul className="mt-2.5 space-y-2">
              {dataset.class_distribution.map((item) => {
                const total =
                  item.training + item.validation + item.testing;
                return (
                  <li
                    key={item.name}
                    className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs"
                  >
                    <span className="font-medium text-ink">{item.name}</span>
                    <span className="text-[11px] tabular-nums text-muted">
                      Training {formatCount(item.training)} · Validation{" "}
                      {formatCount(item.validation)} · Testing{" "}
                      {formatCount(item.testing)} ·{" "}
                      <span className="font-semibold text-ink">
                        {formatCount(total)} total
                      </span>
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        </article>

        <article className="flex min-w-0 flex-col rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
              Split composition
            </p>
            <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
              Train-heavy, balanced evaluation
            </h2>
            <p className="mt-1 text-sm text-muted">
              Every class appears in each split with similar proportions.
            </p>
          </div>

          <div className="relative mx-auto mt-4 h-[230px] w-full max-w-[280px] min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={72}
                  outerRadius={100}
                  paddingAngle={2}
                  stroke="none"
                >
                  {pieData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  formatter={(value, name) => [
                    `${formatCount(Number(value))} images (${(
                      (Number(value) / dataset.images) *
                      100
                    ).toFixed(1)}%)`,
                    String(name),
                  ]}
                />
              </PieChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
              <p className="text-2xl font-semibold tracking-tight tabular-nums">
                {formatCount(dataset.images)}
              </p>
              <p className="mt-0.5 text-[10px] font-medium uppercase tracking-[0.14em] text-muted">
                Total images
              </p>
            </div>
          </div>

          <ul className="mt-4 space-y-2.5 border-t border-line pt-4">
            {pieData.map((entry) => (
              <li
                key={entry.name}
                className="flex items-center justify-between gap-3 text-xs"
              >
                <span className="flex items-center gap-2 text-muted">
                  <span className={`h-2 w-2 rounded-full ${entry.dot}`} />
                  {entry.name}
                </span>
                <span className="flex items-center gap-3 tabular-nums">
                  <span className="font-medium text-ink">
                    {formatCount(entry.value)}
                  </span>
                  <span className="w-11 text-right text-muted">
                    {((entry.value / dataset.images) * 100).toFixed(1)}%
                  </span>
                </span>
              </li>
            ))}
          </ul>
        </article>
      </section>

      <section className="grid gap-5 lg:grid-cols-2">
        <article className="rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
              Preprocessing
            </p>
            <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
              A fixed input contract
            </h2>
            <p className="mt-1 text-sm text-muted">
              Every split follows the same transformation before entering a
              model.
            </p>
          </div>

          <ol className="mt-5 space-y-3">
            {PREPROCESSING_STEPS.map((step, index) => (
              <li
                key={step.title}
                className="flex gap-3.5 rounded-xl border border-line bg-canvas/60 p-3.5"
              >
                <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-ink text-[11px] font-bold text-white">
                  {String(index + 1).padStart(2, "0")}
                </span>
                <div>
                  <p className="text-sm font-medium text-ink">{step.title}</p>
                  <p className="mt-0.5 text-xs leading-relaxed text-muted">
                    {step.detail}
                  </p>
                </div>
              </li>
            ))}
          </ol>

          <div className="mt-4 flex flex-wrap gap-1.5">
            {["3-channel RGB", "96 × 96 px", "LANCZOS", "Pixel range 0–1"].map(
              (item) => (
                <span
                  key={item}
                  className="rounded-md border border-line bg-white px-2.5 py-1 text-[10px] font-medium text-muted"
                >
                  {item}
                </span>
              ),
            )}
          </div>
        </article>

        <article className="flex flex-col rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
              Augmentation
            </p>
            <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
              The augmented scenario recipe
            </h2>
            <p className="mt-1 text-sm text-muted">
              Training-time variations applied on top of the preprocessed
              images.
            </p>
          </div>

          <div className="mt-5 grid grid-cols-2 gap-2 sm:grid-cols-3">
            {AUGMENTATION_SETTINGS.map((setting) => (
              <div
                key={setting.label}
                className="rounded-xl border border-line bg-canvas/60 p-3.5"
              >
                <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-muted">
                  {setting.label}
                </p>
                <p className="mt-1.5 text-lg font-semibold leading-none tracking-tight">
                  {setting.value}
                </p>
              </div>
            ))}
          </div>

          <div className="mt-4 flex items-start gap-2.5 rounded-xl bg-accent-soft px-4 py-3 text-[11px] leading-relaxed text-ink/75">
            <Sparkles size={14} className="mt-0.5 shrink-0 text-accent" />
            <span>
              Applied to the training generator only. Validation and test
              images always stay unaugmented; Original experiments skip
              augmentation entirely.
            </span>
          </div>

          <p className="mt-4 border-t border-line pt-4 text-[11px] leading-relaxed text-muted">
            Augmented experiments: Custom CNN Augmented and MobileNetV2
            Augmented. Both use the same augmentation settings as the training
            generator.
          </p>
        </article>
      </section>
    </div>
  );
}
