"use client";

import { useState } from "react";
import {
  Award,
  Check,
  ChevronDown,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  CLASSES,
  EXPERIMENTS,
  RANKED_EXPERIMENTS,
  SHORT_CLASSES,
  formatCount,
  formatPercent,
  type ExperimentKey,
} from "@/data/evaluation";

const SERIES_COLORS = {
  accuracy: "#17191D",
  precision: "#C62828",
  recall: "#777E87",
  f1: "#D99A28",
};

const TOOLTIP_STYLE = {
  borderRadius: 10,
  border: "1px solid #E5E7EB",
  boxShadow: "0 8px 24px rgba(23, 25, 29, 0.08)",
  fontSize: 12,
} as const;

const comparisonData = RANKED_EXPERIMENTS.map((experiment) => ({
  name: experiment.name,
  label:
    experiment.architecture === "Custom CNN"
      ? `Custom CNN\n${experiment.scenario}`
      : `MobileNetV2\n${experiment.scenario}`,
  accuracy: Number(experiment.accuracy.toFixed(2)),
  precision: Number(experiment.precision.toFixed(2)),
  recall: Number(experiment.recall.toFixed(2)),
  f1: Number(experiment.f1.toFixed(2)),
}));

function ComparisonTick({
  x,
  y,
  payload,
}: {
  x?: number;
  y?: number;
  payload?: { value?: string };
}) {
  const [first, second] = String(payload?.value ?? "").split("\n");
  return (
    <g transform={`translate(${x ?? 0},${y ?? 0})`}>
      <text x={0} y={0} textAnchor="middle" fill="#4B5159" fontSize={10.5}>
        <tspan x={0} dy={13}>
          {first}
        </tspan>
        <tspan x={0} dy={13}>
          {second}
        </tspan>
      </text>
    </g>
  );
}

function LineChartCard({
  title,
  subtitle,
  eyebrow,
  kind,
  experimentName,
  data,
  yDomain,
  yTicks,
  footer,
}: {
  title: string;
  subtitle: string;
  eyebrow: string;
  kind: "accuracy" | "loss";
  experimentName: string;
  data: Array<{
    epoch: number;
    training: number;
    validation: number;
  }>;
  yDomain: [number, number];
  yTicks: number[];
  footer: string;
}) {
  return (
    <article className="min-w-0 rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
            {eyebrow}
          </p>
          <h3 className="mt-1.5 text-base font-semibold tracking-tight">
            {title}
          </h3>
          <p className="mt-1 text-xs text-muted">{subtitle}</p>
        </div>
        <span className="rounded-full border border-line bg-canvas px-2.5 py-1 text-[10px] font-medium text-muted">
          {experimentName}
        </span>
      </div>

      <div className="mt-5 h-[280px] w-full min-w-0">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={data}
            margin={{ top: 6, right: 12, bottom: 4, left: -8 }}
          >
            <CartesianGrid
              strokeDasharray="3 3"
              vertical={false}
              stroke="#EEF0F2"
            />
            <XAxis
              dataKey="epoch"
              tick={{ fill: "#777E87", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              minTickGap={16}
            />
            <YAxis
              domain={yDomain}
              ticks={yTicks}
              width={46}
              tick={{ fill: "#777E87", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              tickFormatter={(value) =>
                kind === "accuracy"
                  ? `${value}%`
                  : Number(value).toFixed(yDomain[1] <= 1 ? 2 : 1)
              }
            />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelStyle={{ color: "#17191D", fontWeight: 600 }}
              labelFormatter={(label) => `Epoch ${label}`}
              formatter={(value, name) => [
                kind === "accuracy"
                  ? `${Number(value).toFixed(2)}%`
                  : Number(value).toFixed(4),
                String(name),
              ]}
            />
            <Legend
              verticalAlign="top"
              align="right"
              height={28}
              iconType="circle"
              iconSize={8}
              wrapperStyle={{ fontSize: 12 }}
            />
            <Line
              type="monotone"
              dataKey="training"
              name="Training"
              stroke="#17191D"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 0 }}
            />
            <Line
              type="monotone"
              dataKey="validation"
              name="Validation"
              stroke="#C62828"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 0 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <p className="mt-3 border-t border-line pt-3 text-[11px] text-muted">
        {footer}
      </p>
    </article>
  );
}

function matrixCellStyle(
  value: number,
  rowTotal: number,
  diagonal: boolean,
): React.CSSProperties {
  const intensity = rowTotal ? value / rowTotal : 0;

  if (diagonal) {
    return {
      backgroundColor: `rgba(22, 132, 91, ${0.08 + intensity * 0.18})`,
      color: "#0F5A3D",
    };
  }
  if (value > 0) {
    return {
      backgroundColor: `rgba(198, 40, 40, ${0.07 + intensity * 0.25})`,
      color: "#9F1F1F",
    };
  }
  return {
    backgroundColor: "#F7F8F9",
    color: "#9AA1AA",
  };
}

export function ModelAnalytics() {
  const [selectedKey, setSelectedKey] =
    useState<ExperimentKey>("custom-cnn-augmented");

  const selected =
    EXPERIMENTS.find((experiment) => experiment.key === selectedKey) ??
    RANKED_EXPERIMENTS[0];

  const accuracyData = selected.history.map((point) => ({
    epoch: point.epoch,
    training: Number((point.trainAccuracy * 100).toFixed(2)),
    validation: Number((point.valAccuracy * 100).toFixed(2)),
  }));
  const lossData = selected.history.map((point) => ({
    epoch: point.epoch,
    training: Number(point.trainLoss.toFixed(4)),
    validation: Number(point.valLoss.toFixed(4)),
  }));

  const bestValPoint = selected.history.reduce((best, point) =>
    point.valAccuracy > best.valAccuracy ? point : best,
  );
  const lowestValPoint = selected.history.reduce((best, point) =>
    point.valLoss < best.valLoss ? point : best,
  );

  const minAccuracy = Math.min(
    ...accuracyData.flatMap((point) => [point.training, point.validation]),
  );
  const accuracyDomainFloor = Math.max(
    0,
    Math.floor((minAccuracy - 2) / 5) * 5,
  );
  const accuracyStep = accuracyDomainFloor >= 75 ? 5 : 10;
  const accuracyTicks: number[] = [];
  for (
    let tick = accuracyDomainFloor;
    tick <= 100;
    tick += accuracyStep
  ) {
    accuracyTicks.push(tick);
  }

  const maxLoss = Math.max(
    ...lossData.flatMap((point) => [point.training, point.validation]),
  );
  const lossDomainMax = Math.max(1, Math.ceil(maxLoss));
  const lossStep = lossDomainMax <= 1 ? 0.25 : lossDomainMax <= 2 ? 0.5 : 1;
  const lossTicks: number[] = [];
  for (let tick = 0; tick <= lossDomainMax + 1e-9; tick += lossStep) {
    lossTicks.push(Number(tick.toFixed(2)));
  }

  const matrix = selected.confusionMatrix;
  const matrixTotal = matrix.reduce(
    (sum, row) => sum + row.reduce((rowSum, value) => rowSum + value, 0),
    0,
  );
  const correctPredictions = matrix.reduce(
    (sum, row, index) => sum + row[index],
    0,
  );
  const misclassifications = matrixTotal - correctPredictions;

  return (
    <div className="space-y-6">
      <section>
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-accent">
              Performance ranking
            </p>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight sm:text-2xl">
              Model leaderboard
            </h2>
            <p className="mt-1 text-sm text-muted">
              Final test-set accuracy for each architecture and data scenario.
            </p>
          </div>
          <span className="rounded-full border border-line bg-white px-3 py-1.5 text-[11px] text-muted shadow-sm">
            {formatCount(matrixTotal)} test images · macro-averaged metrics
          </span>
        </div>

        <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {RANKED_EXPERIMENTS.map((experiment, index) => (
            <article
              key={experiment.key}
              className={`relative overflow-hidden rounded-xl border bg-white p-5 shadow-card ${
                index === 0 ? "border-ink/20" : "border-line"
              }`}
            >
              {index === 0 && (
                <span className="absolute inset-x-0 top-0 h-0.5 bg-accent" />
              )}
              <div className="flex items-start justify-between gap-3">
                <span
                  className={`inline-flex h-7 min-w-7 items-center justify-center rounded-lg px-2 text-[11px] font-bold ${
                    index === 0
                      ? "bg-ink text-white"
                      : "bg-canvas text-muted"
                  }`}
                >
                  #{index + 1}
                </span>
                <span
                  className={`inline-flex items-center rounded-full px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.1em] ${
                    experiment.scenario === "Augmented"
                      ? "bg-accent-soft text-accent"
                      : "bg-canvas text-muted"
                  }`}
                >
                  {experiment.scenario}
                </span>
              </div>
              <p className="mt-5 text-[11px] font-medium text-muted">
                {experiment.architecture}
              </p>
              <h3 className="mt-0.5 text-[15px] font-semibold tracking-tight">
                {experiment.name}
              </h3>
              <div className="mt-5 flex items-end justify-between gap-2 border-t border-line pt-4">
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-muted">
                    Test accuracy
                  </p>
                  <p className="mt-1 text-[26px] font-semibold leading-none tracking-tight tabular-nums">
                    {formatPercent(experiment.accuracy)}
                  </p>
                </div>
                {index === 0 ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-success-soft px-2 py-1 text-[10px] font-semibold text-success">
                    <Award size={12} />
                    Leader
                  </span>
                ) : (
                  <span className="text-[11px] tabular-nums text-muted">
                    F1 {formatPercent(experiment.f1)}
                  </span>
                )}
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="min-w-0 rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
              Evaluation metrics
            </p>
            <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
              Accuracy, precision, recall & F1
            </h2>
            <p className="mt-1 text-sm text-muted">
              Macro-averaged test-set metrics across all four experiments.
            </p>
          </div>
          <span className="rounded-full border border-line bg-canvas px-2.5 py-1 text-[10px] font-medium text-muted">
            Values in %
          </span>
        </div>

        <div className="mt-6 h-[340px] w-full min-w-0">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={comparisonData}
              margin={{ top: 4, right: 4, bottom: 8, left: -16 }}
              barCategoryGap="22%"
              barGap={3}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
                stroke="#EEF0F2"
              />
              <XAxis
                dataKey="label"
                tick={<ComparisonTick />}
                axisLine={false}
                tickLine={false}
                interval={0}
                height={46}
              />
              <YAxis
                domain={[90, 100]}
                ticks={[90, 92, 94, 96, 98, 100]}
                width={48}
                tickFormatter={(value) => `${value}%`}
                tick={{ fill: "#777E87", fontSize: 11 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                cursor={{ fill: "rgba(23, 25, 29, 0.03)" }}
                contentStyle={TOOLTIP_STYLE}
                labelStyle={{ color: "#17191D", fontWeight: 600 }}
                formatter={(value, name) => [
                  `${Number(value).toFixed(2)}%`,
                  String(name),
                ]}
              />
              <Legend
                verticalAlign="top"
                align="right"
                height={30}
                iconType="circle"
                iconSize={8}
                wrapperStyle={{ fontSize: 12 }}
              />
              <Bar
                dataKey="accuracy"
                name="Accuracy"
                fill={SERIES_COLORS.accuracy}
                radius={[4, 4, 0, 0]}
                barSize={11}
              />
              <Bar
                dataKey="precision"
                name="Precision"
                fill={SERIES_COLORS.precision}
                radius={[4, 4, 0, 0]}
                barSize={11}
              />
              <Bar
                dataKey="recall"
                name="Recall"
                fill={SERIES_COLORS.recall}
                radius={[4, 4, 0, 0]}
                barSize={11}
              />
              <Bar
                dataKey="f1"
                name="F1-score"
                fill={SERIES_COLORS.f1}
                radius={[4, 4, 0, 0]}
                barSize={11}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section>
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
            Experiment explorer
          </p>
          <h2 className="mt-1.5 text-xl font-semibold tracking-tight sm:text-2xl">
            Training dynamics & confusion matrix
          </h2>
          <p className="mt-1 text-sm text-muted">
            Select an experiment to inspect its learning curves and test-set
            confusion matrix.
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Select experiment"
          className="mt-4 grid grid-cols-2 gap-2 lg:grid-cols-4"
        >
          {RANKED_EXPERIMENTS.map((experiment) => {
            const active = experiment.key === selected.key;
            return (
              <button
                key={experiment.key}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setSelectedKey(experiment.key)}
                className={`rounded-xl border px-4 py-3 text-left transition ${
                  active
                    ? "border-ink bg-ink text-white shadow-sm"
                    : "border-line bg-white text-ink hover:border-ink/25"
                }`}
              >
                <span
                  className={`block text-[10px] font-semibold uppercase tracking-[0.14em] ${
                    active ? "text-white/50" : "text-muted"
                  }`}
                >
                  {experiment.architecture}
                </span>
                <span className="mt-1 flex items-center justify-between gap-2 text-sm font-semibold">
                  <span>{experiment.scenario}</span>
                  {active && <Check size={14} />}
                </span>
                <span
                  className={`mt-1 block text-[11px] tabular-nums ${
                    active ? "text-white/60" : "text-muted"
                  }`}
                >
                  {formatPercent(experiment.accuracy)} test accuracy
                </span>
              </button>
            );
          })}
        </div>

        <div className="mt-4 grid gap-5 xl:grid-cols-2">
          <LineChartCard
            eyebrow="Accuracy curve"
            title="Training vs validation accuracy"
            subtitle="Model accuracy across training epochs."
            kind="accuracy"
            experimentName={selected.name}
            data={accuracyData}
            yDomain={[accuracyDomainFloor, 100]}
            yTicks={accuracyTicks}
            footer={`Best validation accuracy ${formatPercent(
              bestValPoint.valAccuracy * 100,
            )} · epoch ${bestValPoint.epoch} · ${selected.history.length} epochs`}
          />
          <LineChartCard
            eyebrow="Loss curve"
            title="Training vs validation loss"
            subtitle="Sparse categorical cross-entropy across epochs."
            kind="loss"
            experimentName={selected.name}
            data={lossData}
            yDomain={[0, lossDomainMax]}
            yTicks={lossTicks}
            footer={`Lowest validation loss ${lowestValPoint.valLoss.toFixed(
              4,
            )} · epoch ${lowestValPoint.epoch} · ${
              selected.history.length
            } epochs`}
          />
        </div>
      </section>

      <section className="min-w-0 rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
              Confusion matrix
            </p>
            <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
              Where predictions land
            </h2>
            <p className="mt-1 max-w-xl text-sm text-muted">
              Test-set predictions for {selected.name}. Rows are actual classes;
              columns are predicted classes.
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <label
              htmlFor="confusion-model"
              className="text-[11px] font-medium text-muted"
            >
              Model
            </label>
            <div className="relative">
              <select
                id="confusion-model"
                value={selected.key}
                onChange={(event) =>
                  setSelectedKey(event.target.value as ExperimentKey)
                }
                className="appearance-none rounded-lg border border-line bg-white py-2 pl-3 pr-8 text-xs font-medium text-ink shadow-sm transition hover:border-ink/25"
              >
                {RANKED_EXPERIMENTS.map((experiment) => (
                  <option key={experiment.key} value={experiment.key}>
                    {experiment.name}
                  </option>
                ))}
              </select>
              <ChevronDown
                size={14}
                className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-muted"
              />
            </div>
          </div>
        </div>

        <div className="mt-6 grid gap-5 lg:grid-cols-[minmax(0,1fr)_290px]">
          <div className="min-w-0">
            <table className="w-full max-w-[620px] table-fixed border-separate border-spacing-1 text-center sm:border-spacing-1.5">
              <caption className="sr-only">
                Confusion matrix for {selected.name}
              </caption>
              <thead>
                <tr>
                  <th
                    scope="col"
                    className="w-[68px] rounded-lg bg-canvas px-1.5 py-2 text-left text-[9px] font-semibold uppercase leading-tight tracking-wider text-muted sm:w-[92px] sm:px-2"
                  >
                    Actual ↓
                    <br />
                    Predicted →
                  </th>
                  {SHORT_CLASSES.map((label, index) => (
                    <th
                      key={label}
                      scope="col"
                      title={CLASSES[index]}
                      className="rounded-lg bg-canvas px-1.5 py-2 text-[10px] font-semibold text-ink sm:px-2"
                    >
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.map((row, rowIndex) => {
                  const rowTotal = row.reduce(
                    (rowSum, value) => rowSum + value,
                    0,
                  );
                  return (
                    <tr key={SHORT_CLASSES[rowIndex]}>
                      <th
                        scope="row"
                        title={CLASSES[rowIndex]}
                        className="rounded-lg bg-canvas px-1.5 py-3 text-left text-[10px] font-semibold text-ink sm:px-2"
                      >
                        {SHORT_CLASSES[rowIndex]}
                      </th>
                      {row.map((value, columnIndex) => (
                        <td
                          key={`${rowIndex}-${columnIndex}`}
                          style={matrixCellStyle(
                            value,
                            rowTotal,
                            rowIndex === columnIndex,
                          )}
                          className="rounded-lg px-1.5 py-3.5 text-[13px] font-semibold tabular-nums sm:px-2 sm:py-4 sm:text-base"
                        >
                          {value}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-[10px] text-muted">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-sm bg-success/25 ring-1 ring-inset ring-success/30" />
                Correct prediction
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-sm bg-danger/25 ring-1 ring-inset ring-danger/30" />
                Misclassification
              </span>
              <span>SL = Speed Limit</span>
            </div>
          </div>

          <aside className="rounded-xl border border-line bg-canvas/60 p-4">
            <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
              Experiment summary
            </p>
            <p className="mt-2 text-sm font-semibold text-ink">
              {selected.name}
            </p>
            <dl className="mt-4 space-y-2.5 text-xs">
              <div className="flex items-center justify-between gap-2">
                <dt className="text-muted">Test images</dt>
                <dd className="font-medium tabular-nums">
                  {formatCount(matrixTotal)}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="text-muted">Correct predictions</dt>
                <dd className="font-medium tabular-nums">
                  {formatCount(correctPredictions)}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="text-muted">Misclassifications</dt>
                <dd
                  className={`font-medium tabular-nums ${
                    misclassifications > 0 ? "text-danger" : "text-success"
                  }`}
                >
                  {formatCount(misclassifications)}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2 border-t border-line pt-2.5">
                <dt className="font-medium text-ink">Test accuracy</dt>
                <dd className="font-semibold tabular-nums text-ink">
                  {formatPercent(selected.accuracy)}
                </dd>
              </div>
            </dl>

            <div className="mt-4 border-t border-line pt-4">
              <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
                Per-class recall
              </p>
              <ul className="mt-2.5 space-y-2 text-xs">
                {CLASSES.map((name, index) => {
                  const support = matrix[index].reduce(
                    (sum, value) => sum + value,
                    0,
                  );
                  return (
                    <li
                      key={name}
                      className="flex items-center justify-between gap-2"
                    >
                      <span className="min-w-0 truncate text-muted">
                        {name}
                      </span>
                      <span className="shrink-0 font-medium tabular-nums text-ink">
                        {matrix[index][index]}/{support}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </div>
          </aside>
        </div>

        <p className="mt-5 border-t border-line pt-4 text-[11px] text-muted">
          Test split · n = {formatCount(matrixTotal)} images · metrics and
          confusion matrices sourced from the project evaluation notebooks.
        </p>
      </section>
    </div>
  );
}
