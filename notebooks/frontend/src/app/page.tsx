import Link from "next/link";
import {
  ArrowRight,
  ArrowUpRight,
  Award,
  BadgeCheck,
  BrainCircuit,
  Database,
  FileImage,
  Layers,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  AUGMENTATION_SETTINGS,
  DATASET_INFO,
  PREPROCESSING_STEPS,
  RANKED_EXPERIMENTS,
  formatCount,
  formatPercent,
} from "@/data/evaluation";

const splitLegend = [
  { label: "Training", value: DATASET_INFO.splits.training, color: "bg-ink" },
  {
    label: "Validation",
    value: DATASET_INFO.splits.validation,
    color: "bg-accent",
  },
  { label: "Testing", value: DATASET_INFO.splits.testing, color: "bg-warning" },
];

const inferenceSteps = [
  {
    title: "Upload & validate",
    description:
      "A PNG, JPG, JPEG, or WEBP file up to 10 MB enters the pipeline.",
    icon: UploadCloud,
  },
  {
    title: "Preprocess image",
    description:
      "Converted to RGB, resized to 96 × 96 with LANCZOS, then scaled ÷ 255.0.",
    icon: SlidersHorizontal,
  },
  {
    title: "Model inference",
    description:
      "Custom CNN Original produces a softmax distribution over three classes.",
    icon: BrainCircuit,
  },
  {
    title: "Hybrid OOD check",
    description:
      "Confidence, probability margin, and feature distance decide RECOGNIZED or UNKNOWN.",
    icon: ShieldCheck,
  },
];

export default function OverviewPage() {
  const maxClassTotal = Math.max(
    ...DATASET_INFO.class_distribution.map(
      (item) => item.training + item.validation + item.testing,
    ),
  );

  return (
    <div className="space-y-8">
      <section className="relative overflow-hidden rounded-2xl bg-ink text-white">
        <div className="pointer-events-none absolute -right-24 top-1/2 hidden h-80 w-80 -translate-y-1/2 rounded-full border-[30px] border-accent/75 xl:block" />
        <div className="pointer-events-none absolute -right-8 top-1/2 hidden h-96 w-96 -translate-y-1/2 rounded-full border border-white/10 xl:block" />

        <div className="relative z-10 grid gap-8 p-7 sm:p-9 xl:grid-cols-[1.2fr_0.8fr] xl:items-center xl:p-10">
          <div>
            <span className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-[10px] font-semibold uppercase tracking-[0.18em] text-white/70">
              <Sparkles size={12} className="text-red-400" />
              Computer Vision Workspace
            </span>
            <h2 className="mt-5 max-w-2xl text-3xl font-semibold leading-[1.08] tracking-tight sm:text-4xl xl:text-[44px]">
              Clear signals.
              <br />
              <span className="text-white/50">Confident decisions.</span>
            </h2>
            <p className="mt-4 max-w-xl text-sm leading-relaxed text-white/60 sm:text-[15px]">
              SIGNIFY classifies three traffic sign classes from 6,630 images,
              screens unfamiliar inputs with hybrid out-of-distribution
              detection, and keeps every experiment transparent.
            </p>
            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Link
                href="/recognition-studio"
                className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2.5 text-sm font-semibold text-ink transition hover:bg-white/90"
              >
                Open Recognition Studio
                <ArrowRight size={16} />
              </Link>
              <Link
                href="/model-analytics"
                className="inline-flex items-center gap-2 rounded-lg border border-white/15 px-4 py-2.5 text-sm font-semibold text-white/80 transition hover:bg-white/[0.06] hover:text-white"
              >
                View model analytics
              </Link>
            </div>
          </div>

          <div className="relative hidden justify-end xl:flex">
            <div className="relative z-10 w-full max-w-[300px] rounded-2xl border border-white/10 bg-[#1D2026] p-5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-white/40">
                Best test accuracy
              </p>
              <p className="mt-2.5 text-5xl font-semibold leading-none tracking-tight">
                100
                <span className="text-2xl text-white/45">%</span>
              </p>
              <p className="mt-2 text-sm text-white/60">
                Custom CNN · Augmented
              </p>
              <div className="mt-4 flex items-center gap-2 border-t border-white/10 pt-4 text-xs text-white/50">
                <BadgeCheck size={15} className="text-emerald-400" />
                995 test images evaluated
              </div>
            </div>
          </div>
        </div>
      </section>

      <section>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-accent">
              Model benchmark
            </p>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight sm:text-2xl">
              Four experiments, one clear leader
            </h2>
            <p className="mt-1 text-sm text-muted">
              Test-set accuracy across two architectures and two data scenarios.
            </p>
          </div>
          <Link
            href="/model-analytics"
            className="group inline-flex items-center gap-1.5 text-xs font-semibold text-ink transition hover:text-accent"
          >
            Full analytics
            <ArrowUpRight
              size={14}
              className="transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
            />
          </Link>
        </div>

        <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {RANKED_EXPERIMENTS.map((experiment, index) => (
            <article
              key={experiment.key}
              className={`relative overflow-hidden rounded-xl border bg-white p-5 shadow-card transition-colors ${
                index === 0
                  ? "border-ink/20"
                  : "border-line hover:border-ink/15"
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

      <section className="grid gap-5 lg:grid-cols-[1.08fr_0.92fr]">
        <article className="rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
                Dataset overview
              </p>
              <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
                Three classes, evenly represented
              </h2>
              <p className="mt-1 text-sm text-muted">
                A focused GTSRB subset prepared in three fixed splits.
              </p>
            </div>
            <Link
              href="/dataset-explorer"
              className="group inline-flex items-center gap-1.5 text-xs font-semibold text-ink transition hover:text-accent"
            >
              Explore dataset
              <ArrowUpRight
                size={14}
                className="transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
              />
            </Link>
          </div>

          <div className="mt-5 grid grid-cols-3 gap-3">
            {[
              {
                label: "Total images",
                value: formatCount(DATASET_INFO.images),
                icon: FileImage,
              },
              {
                label: "Classes",
                value: String(DATASET_INFO.classes),
                icon: Layers,
              },
              {
                label: "Input shape",
                value: "96 × 96",
                icon: Database,
              },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <div
                  key={item.label}
                  className="rounded-xl border border-line bg-canvas/60 p-3.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-[10px] font-medium uppercase tracking-[0.12em] text-muted">
                      {item.label}
                    </p>
                    <Icon size={14} className="shrink-0 text-muted/70" />
                  </div>
                  <p className="mt-2 text-xl font-semibold tracking-tight tabular-nums">
                    {item.value}
                  </p>
                </div>
              );
            })}
          </div>

          <div className="mt-6">
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-medium text-ink">
                Train / validation / test split
              </span>
              <span className="tabular-nums text-muted">70% · 15% · 15%</span>
            </div>
            <div className="mt-2.5 flex h-2.5 w-full overflow-hidden rounded-full bg-line">
              <span className="w-[70%] bg-ink" />
              <span className="w-[15%] bg-accent" />
              <span className="w-[15%] bg-warning" />
            </div>
            <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1.5 text-[11px] text-muted">
              {splitLegend.map((item) => (
                <span key={item.label} className="inline-flex items-center gap-1.5">
                  <span className={`h-1.5 w-1.5 rounded-full ${item.color}`} />
                  {item.label}
                  <span className="font-medium tabular-nums text-ink">
                    {formatCount(item.value)}
                  </span>
                </span>
              ))}
            </div>
          </div>

          <div className="mt-6 border-t border-line pt-4">
            <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
              Class distribution
            </p>
            <ul className="mt-3.5 space-y-3.5">
              {DATASET_INFO.class_distribution.map((item) => {
                const total = item.training + item.validation + item.testing;
                return (
                  <li key={item.name}>
                    <div className="flex items-baseline justify-between gap-3 text-xs">
                      <span className="font-medium text-ink">{item.name}</span>
                      <span className="shrink-0 tabular-nums text-muted">
                        {formatCount(total)} images
                      </span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-canvas">
                      <div
                        className="h-full rounded-full bg-ink"
                        style={{
                          width: `${(total / maxClassTotal) * 100}%`,
                        }}
                      />
                    </div>
                    <p className="mt-1 text-[10px] text-muted">
                      Training {formatCount(item.training)} · Validation{" "}
                      {formatCount(item.validation)} · Testing{" "}
                      {formatCount(item.testing)}
                    </p>
                  </li>
                );
              })}
            </ul>
          </div>
        </article>

        <article className="flex flex-col rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
                Input pipeline
              </p>
              <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
                Preprocessing, codified
              </h2>
              <p className="mt-1 text-sm text-muted">
                Every image follows the same deterministic path before
                inference.
              </p>
            </div>
            <span className="hidden shrink-0 rounded-lg border border-line bg-canvas px-2.5 py-1 text-[10px] font-semibold text-muted sm:inline-block">
              96 × 96 × 3
            </span>
          </div>

          <ol className="mt-5 space-y-4">
            {PREPROCESSING_STEPS.map((step, index) => (
              <li key={step.title} className="flex gap-3.5">
                <span className="mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-lg bg-canvas text-[11px] font-bold text-ink">
                  {index + 1}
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

          <div className="mt-6 rounded-xl border border-line bg-canvas/60 p-4">
            <div className="flex items-center gap-2 text-[11px] font-semibold text-ink">
              <Sparkles size={14} className="text-accent" />
              Augmentation · augmented scenario
            </div>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {AUGMENTATION_SETTINGS.map((setting) => (
                <span
                  key={setting.label}
                  className="inline-flex items-center gap-1 rounded-md border border-line bg-white px-2 py-1 text-[10px] text-muted"
                >
                  <span className="font-medium text-ink">
                    {setting.label}
                  </span>
                  {setting.value}
                </span>
              ))}
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-muted">
              Applied to the training split only. Original experiments train on
              clean, unaugmented images.
            </p>
          </div>

          <p className="mt-auto border-t border-line pt-4 text-[11px] text-muted">
            Selected GTSRB classes: IDs 1, 2, and 13.
          </p>
        </article>
      </section>

      <section className="rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
              Inference flow
            </p>
            <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
              From upload to accepted label
            </h2>
            <p className="mt-1 text-sm text-muted">
              Four deterministic stages, with an explicit OOD checkpoint before
              a sign is accepted.
            </p>
          </div>
          <span className="rounded-full border border-line bg-canvas px-3 py-1 text-[10px] font-semibold text-muted">
            Active model · Custom CNN Original
          </span>
        </div>

        <div className="mt-6 grid gap-5 sm:grid-cols-2 xl:grid-cols-4">
          {inferenceSteps.map((step, index) => {
            const Icon = step.icon;
            return (
              <div key={step.title}>
                <div className="flex items-center gap-3">
                  <span className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-ink text-white">
                    <Icon size={16} />
                  </span>
                  <span className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
                    Step {String(index + 1).padStart(2, "0")}
                  </span>
                </div>
                <h3 className="mt-3.5 text-sm font-semibold text-ink">
                  {step.title}
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-muted">
                  {step.description}
                </p>
              </div>
            );
          })}
        </div>
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        <Link
          href="/model-analytics"
          className="group rounded-2xl border border-line bg-white p-5 shadow-card transition-colors hover:border-ink/20 sm:p-6"
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
                Model analytics
              </p>
              <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
                Compare performance beyond accuracy
              </h2>
              <p className="mt-1.5 max-w-md text-sm leading-relaxed text-muted">
                Precision, recall, F1, training curves, and confusion matrices
                for every experiment.
              </p>
            </div>
            <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-line text-muted transition group-hover:border-accent group-hover:bg-accent group-hover:text-white">
              <ArrowUpRight size={16} />
            </span>
          </div>
          <div className="mt-5 grid grid-cols-2 gap-2">
            {RANKED_EXPERIMENTS.map((experiment) => (
              <div
                key={experiment.key}
                className="flex items-center justify-between gap-2 rounded-lg border border-line bg-canvas/60 px-3 py-2"
              >
                <span className="min-w-0 truncate text-[11px] text-muted">
                  {experiment.architecture === "Custom CNN"
                    ? "CNN"
                    : "MobileNet"}{" "}
                  · {experiment.scenario}
                </span>
                <span className="shrink-0 text-[11px] font-semibold tabular-nums">
                  {formatPercent(experiment.accuracy)}
                </span>
              </div>
            ))}
          </div>
        </Link>

        <Link
          href="/dataset-explorer"
          className="group rounded-2xl border border-line bg-white p-5 shadow-card transition-colors hover:border-ink/20 sm:p-6"
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
                Dataset explorer
              </p>
              <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
                See the data behind the decisions
              </h2>
              <p className="mt-1.5 max-w-md text-sm leading-relaxed text-muted">
                Explore class balance, split composition, preprocessing, and the
                augmentation recipe.
              </p>
            </div>
            <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-line text-muted transition group-hover:border-accent group-hover:bg-accent group-hover:text-white">
              <ArrowUpRight size={16} />
            </span>
          </div>
          <div className="mt-5 grid grid-cols-3 gap-2">
            {DATASET_INFO.class_distribution.map((item) => {
              const total = item.training + item.validation + item.testing;
              return (
                <div
                  key={item.name}
                  className="rounded-lg border border-line bg-canvas/60 p-3"
                >
                  <p className="truncate text-[10px] text-muted">
                    {item.name.replace(" km/h", "")}
                  </p>
                  <p className="mt-1 text-lg font-semibold leading-none tracking-tight tabular-nums">
                    {formatCount(total)}
                  </p>
                </div>
              );
            })}
          </div>
        </Link>
      </section>
    </div>
  );
}
