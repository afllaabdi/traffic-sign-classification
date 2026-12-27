"use client";

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  CircleAlert,
  FileImage,
  Info,
  Loader2,
  ScanLine,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UploadCloud,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  API_BASE_URL,
  fetchModels,
  type ImageFilterStatus,
  type ModelId,
  type ModelInfo,
  type OODAnalysis,
  type OODStatus,
  type PredictionResponse,
} from "@/lib/api";
import { EXPERIMENTS, formatPercent } from "@/data/evaluation";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/webp"];
const ALLOWED_EXTENSIONS = /\.(png|jpe?g|webp)$/i;

const rejectionCopy: Record<string, string> = {
  "Confidence below threshold":
    "Model confidence is below the acceptance threshold.",
  "Probability margin below threshold":
    "The gap between the top two class probabilities is too narrow to make a reliable call.",
  "Feature distance exceeds threshold":
    "The image pattern sits outside the traffic-sign distribution learned by the model.",
};

function friendlyRejections(result: PredictionResponse): string[] {
  const reasons = result.ood_analysis?.rejection_reasons ?? [];
  const mapped = reasons.map(
    (reason) =>
      rejectionCopy[reason] ?? "The input does not meet the recognition criteria.",
  );
  return mapped.length
    ? Array.from(new Set(mapped))
    : ["The input could not be identified as one of the three supported traffic sign classes."];
}

function filterStatusLabel(status: ImageFilterStatus): string {
  if (status === "PASSED") return "Filter Passed";
  if (status === "REJECTED") return "Filter Rejected";
  return "Filter Unavailable";
}

function oodStatusLabel(status: OODStatus): string {
  if (status === "PASSED") return "OOD Passed";
  if (status === "REJECTED") return "OOD Rejected";
  if (status === "SKIPPED") return "OOD Skipped";
  return "OOD Unavailable";
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function shortClassName(name: string): string {
  return name.replace(" km/h", "");
}

function DiagnosticCard({
  label,
  value,
  helper,
  passed,
}: {
  label: string;
  value: string;
  helper: string;
  passed: boolean;
}) {
  return (
    <div className="rounded-xl border border-line bg-canvas/60 p-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-muted">
          {label}
        </span>
        {passed ? (
          <CheckCircle2 size={14} className="shrink-0 text-success" />
        ) : (
          <CircleAlert size={14} className="shrink-0 text-danger" />
        )}
      </div>
      <p className="mt-2 text-lg font-semibold leading-none tracking-tight tabular-nums">
        {value}
      </p>
      <p className="mt-1.5 text-[11px] text-muted">{helper}</p>
    </div>
  );
}

export function RecognitionStudio() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [selectedModelId, setSelectedModelId] =
    useState<ModelId>("custom_cnn_original");
  const [modelInfo, setModelInfo] = useState<
    Partial<Record<ModelId, ModelInfo>>
  >({});

  useEffect(() => {
    const controller = new AbortController();

    fetchModels(controller.signal)
      .then((response) => {
        const next: Partial<Record<ModelId, ModelInfo>> = {};
        for (const model of response.models) {
          next[model.model_id] = model;
        }
        setModelInfo(next);
      })
      .catch(() => {});

    return () => controller.abort();
  }, []);

  function choose(candidate?: File | null) {
    if (!candidate || busy) return;

    const validType =
      ALLOWED_TYPES.includes(candidate.type) ||
      ALLOWED_EXTENSIONS.test(candidate.name);

    if (!validType) {
      setError("Only PNG, JPG, JPEG, and WEBP images are supported.");
      return;
    }
    if (candidate.size > MAX_FILE_BYTES) {
      setError("The image must be 10 MB or smaller.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);
    setFile(candidate);
    setPreview(URL.createObjectURL(candidate));
    setResult(null);
    setError("");
  }

  function clearSelection() {
    if (busy) return;
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
  }

  function selectModel(modelId: ModelId) {
    if (busy || modelId === selectedModelId) return;
    setSelectedModelId(modelId);
    setResult(null);
    setError("");
  }

  async function analyze() {
    if (!file || busy) return;
    setBusy(true);
    setError("");

    try {
      const form = new FormData();
      form.append("file", file);
      form.append("model_id", selectedModelId);
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        body: form,
      });
      const data = (await response.json().catch(() => null)) as
        | (PredictionResponse & { detail?: string })
        | null;

      if (!response.ok) {
        throw new Error(
          typeof data?.detail === "string" && data.detail
            ? data.detail
            : "Prediction failed. Please try again.",
        );
      }
      if (!data) {
        throw new Error("The API returned an unexpected response.");
      }
      setResult(data);
    } catch (caught) {
      const message =
        caught instanceof Error && caught.message !== "Failed to fetch"
          ? caught.message
          : "Cannot reach the prediction API. Make sure the backend is running on port 8000.";
      setError(message);
    } finally {
      setBusy(false);
    }
  }

  const probabilities = result
    ? Object.entries(result.probabilities).map(([name, value]) => ({
        name,
        value: Number(value),
      }))
    : [];
  const ood: OODAnalysis | undefined = result?.ood_analysis ?? undefined;
  const recognized = result?.status === "RECOGNIZED";
  const predictedClass = result?.predicted_class ?? result?.prediction ?? "";
  const filterStatus = result?.image_filter_status;
  const filterLabel = result?.image_filter_label ?? null;
  const filterConfidence = result?.image_filter_confidence ?? null;
  const filterReason = result?.image_filter_reason ?? "";
  const filterRejected = filterStatus === "REJECTED";
  const selectedModelOption =
    EXPERIMENTS.find(
      (experiment) => experiment.modelId === selectedModelId,
    ) ?? EXPERIMENTS[0];
  const selectedModelInfo = modelInfo[selectedModelId];
  const selectedModelReady =
    !selectedModelInfo ||
    (selectedModelInfo.available &&
      selectedModelInfo.ood_calibration_available);
  const resultModelName = result?.model_name ?? selectedModelOption.name;
  const confidenceValue = filterRejected ? filterConfidence : result?.confidence;
  const confidenceLabel = filterRejected
    ? "ImageNet confidence"
    : "Prediction confidence";
  const resultTitle = recognized
    ? result?.prediction ?? ""
    : filterRejected
      ? "Foreign object detected"
      : "Out-of-distribution input";
  const statusDetail = recognized
    ? "Accepted as a known sign"
    : filterRejected
      ? "Rejected by ImageNet pre-filter · OOD skipped"
      : "Rejected by OOD screening";
  const oodStatus: OODStatus | undefined =
    result?.ood_status ??
    (filterRejected
      ? "SKIPPED"
      : ood
        ? recognized
          ? "PASSED"
          : "REJECTED"
        : undefined);
  const reasons = result
    ? filterRejected
      ? [filterReason || "The image was rejected by the ImageNet pre-filter."]
      : friendlyRejections(result)
    : [];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-white px-3 py-1.5 text-[11px] font-medium text-muted shadow-sm">
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              selectedModelReady ? "bg-success" : "bg-danger"
            }`}
          />
          Active model · {selectedModelOption.name}
        </span>
        <span className="rounded-full border border-line bg-white px-3 py-1.5 text-[11px] font-medium text-muted shadow-sm">
          Input · 96 × 96 RGB
        </span>
        <span className="rounded-full border border-line bg-white px-3 py-1.5 text-[11px] font-medium text-muted shadow-sm">
          ImageNet + Hybrid OOD
        </span>
      </div>

      <section className="rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
              Classifier
            </p>
            <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
              Choose a model
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              The selected model runs after the ImageNet pre-filter and uses its
              own Hybrid OOD calibration.
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-canvas px-2.5 py-1 text-[10px] font-semibold text-muted">
            <ShieldCheck size={12} />
            {selectedModelOption.name}
          </span>
        </div>

        <div
          role="radiogroup"
          aria-label="Select classification model"
          className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-4"
        >
          {EXPERIMENTS.map((experiment) => {
            const active = experiment.modelId === selectedModelId;
            const info = modelInfo[experiment.modelId];
            const available = info?.available ?? true;
            const calibrationAvailable =
              info?.ood_calibration_available ?? true;
            const selectable = available && calibrationAvailable;
            const disabled = busy || !selectable;

            return (
              <button
                key={experiment.modelId}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={disabled}
                onClick={() => selectModel(experiment.modelId)}
                className={`group relative overflow-hidden rounded-xl border p-4 text-left transition ${
                  active
                    ? "border-ink bg-ink text-white shadow-sm"
                    : "border-line bg-white text-ink hover:border-ink/25"
                } ${disabled ? "cursor-not-allowed opacity-60" : ""}`}
              >
                {active && (
                  <span className="absolute inset-x-0 top-0 h-0.5 bg-accent" />
                )}
                <div className="flex items-start justify-between gap-2">
                  <span
                    className={`text-[10px] font-semibold uppercase tracking-[0.14em] ${
                      active ? "text-white/55" : "text-muted"
                    }`}
                  >
                    {experiment.architecture}
                  </span>
                  <span
                    className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      active
                        ? "bg-white/10 text-white"
                        : experiment.scenario === "Augmented"
                          ? "bg-accent-soft text-accent"
                          : "bg-canvas text-muted"
                    }`}
                  >
                    {experiment.scenario}
                  </span>
                </div>
                <p className="mt-3 text-sm font-semibold tracking-tight">
                  {experiment.name}
                </p>
                <div
                  className={`mt-3 flex items-end justify-between gap-2 border-t pt-3 ${
                    active ? "border-white/10" : "border-line"
                  }`}
                >
                  <div>
                    <p
                      className={`text-[10px] font-semibold uppercase tracking-[0.12em] ${
                        active ? "text-white/45" : "text-muted"
                      }`}
                    >
                      Test accuracy
                    </p>
                    <p className="mt-0.5 text-lg font-semibold leading-none tracking-tight tabular-nums">
                      {formatPercent(experiment.accuracy)}
                    </p>
                  </div>
                  {active ? (
                    <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-white">
                      <CheckCircle2 size={12} />
                      Active
                    </span>
                  ) : (
                    <span className="text-[10px] text-muted">Select</span>
                  )}
                </div>
                {!calibrationAvailable && (
                  <p className="mt-2 text-[10px] font-medium text-danger">
                    OOD calibration unavailable
                  </p>
                )}
                {!available && (
                  <p className="mt-2 text-[10px] font-medium text-danger">
                    Model file unavailable
                  </p>
                )}
              </button>
            );
          })}
        </div>

        {!selectedModelReady && (
          <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-danger/15 bg-danger-soft px-3.5 py-3 text-xs leading-relaxed text-ink/80">
            <AlertTriangle size={15} className="mt-0.5 shrink-0 text-danger" />
            <span>
              {selectedModelOption.name} is not ready: its model file or OOD
              calibration is unavailable. Hybrid OOD is not active for this
              model.
            </span>
          </div>
        )}
      </section>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,0.95fr)_minmax(0,1.05fr)]">
        <section className="flex min-w-0 flex-col rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
                Input
              </p>
              <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
                Choose an image
              </h2>
            </div>
            <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-line bg-canvas px-2.5 py-1 text-[10px] font-semibold text-muted">
              <ScanLine size={12} />
              10 MB max
            </span>
          </div>

          <label
            onDragEnter={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={(event) => {
              if (
                !event.currentTarget.contains(event.relatedTarget as Node | null)
              ) {
                setDragging(false);
              }
            }}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              choose(event.dataTransfer.files?.[0]);
            }}
            className={`mt-5 flex min-h-[300px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
              dragging
                ? "border-accent bg-accent-soft/60"
                : preview
                  ? "border-line bg-canvas/60"
                  : "border-line bg-canvas hover:border-ink/25 hover:bg-[#F8F9FA]"
            }`}
          >
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
              className="sr-only"
              aria-label="Upload a traffic sign image"
              onChange={(event) => {
                choose(event.target.files?.[0]);
                event.currentTarget.value = "";
              }}
            />
            {preview ? (
              <div className="flex w-full flex-col items-center gap-3.5">
                <div className="flex max-h-[262px] w-full items-center justify-center overflow-hidden rounded-lg border border-line bg-white p-2">
                  <img
                    src={preview}
                    alt="Selected traffic sign preview"
                    className="max-h-[244px] max-w-full object-contain"
                  />
                </div>
                <p className="text-[11px] text-muted">
                  Click to replace · full-resolution file is sent to the API
                </p>
              </div>
            ) : (
              <>
                <span className="grid h-14 w-14 place-items-center rounded-2xl bg-accent-soft text-accent">
                  <UploadCloud size={25} />
                </span>
                <p className="mt-4 text-sm font-semibold text-ink">
                  Drop a traffic sign here
                </p>
                <p className="mt-1 text-xs text-muted">
                  or click to browse from your device
                </p>
                <div className="mt-4 flex flex-wrap justify-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-muted">
                  {["PNG", "JPG", "JPEG", "WEBP"].map((format) => (
                    <span
                      key={format}
                      className="rounded-md border border-line bg-white px-2 py-1"
                    >
                      {format}
                    </span>
                  ))}
                </div>
              </>
            )}
          </label>

          <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex min-w-0 items-center gap-2.5">
              <span className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-canvas text-muted">
                <FileImage size={16} />
              </span>
              <div className="min-w-0">
                <p
                  className="truncate text-xs font-medium text-ink"
                  title={file?.name}
                >
                  {file ? file.name : "No file selected"}
                </p>
                <p className="text-[11px] text-muted">
                  {file
                    ? formatBytes(file.size)
                    : "PNG, JPG, JPEG or WEBP"}
                </p>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {file && (
                <button
                  type="button"
                  onClick={clearSelection}
                  disabled={busy}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-white px-3 py-2 text-xs font-medium text-muted transition hover:border-ink/20 hover:text-ink disabled:cursor-not-allowed disabled:opacity-45"
                >
                  <Trash2 size={14} />
                  Remove
                </button>
              )}
              <button
                type="button"
                onClick={analyze}
                disabled={!file || busy || !selectedModelReady}
                className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-xs font-semibold text-white transition hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-45"
              >
                {busy ? (
                  <Loader2 size={14} className="animate-spin" />
                ) : (
                  <ScanLine size={14} />
                )}
                {busy ? "Analyzing..." : "Analyze image"}
              </button>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="mt-4 flex items-start gap-2.5 rounded-xl border border-danger/15 bg-danger-soft px-3.5 py-3 text-xs leading-relaxed text-ink/80"
            >
              <AlertTriangle size={15} className="mt-0.5 shrink-0 text-danger" />
              <span>{error}</span>
            </div>
          )}

          <div className="mt-5 flex items-start gap-2.5 rounded-xl bg-canvas px-4 py-3 text-[11px] leading-relaxed text-muted">
            <ShieldCheck size={15} className="mt-0.5 shrink-0 text-success" />
            <span>
              Every upload is screened by the ImageNet pre-filter, then the
              selected classifier and its Hybrid OOD calibration before a label
              is accepted.
            </span>
          </div>

          <div className="mt-5 border-t border-line pt-4">
            <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
              Supported classes
            </p>
            <div className="mt-2.5 flex flex-wrap gap-2">
              {[
                { label: "Speed Limit 30 km/h", dot: "bg-accent" },
                { label: "Speed Limit 50 km/h", dot: "bg-warning" },
                { label: "Yield", dot: "bg-success" },
              ].map((item) => (
                <span
                  key={item.label}
                  className="inline-flex items-center gap-1.5 rounded-md border border-line bg-canvas/60 px-2.5 py-1.5 text-[11px] text-muted"
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${item.dot}`} />
                  {item.label}
                </span>
              ))}
            </div>
          </div>
        </section>

        <section
          aria-live="polite"
          aria-busy={busy}
          className="flex min-w-0 flex-col rounded-2xl border border-line bg-white p-5 shadow-card sm:p-6"
        >
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted">
                Output
              </p>
              <h2 className="mt-1.5 text-lg font-semibold tracking-tight">
                Analysis result
              </h2>
            </div>
            <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-line bg-canvas px-2.5 py-1 text-[10px] font-semibold text-muted">
              <ShieldCheck size={12} />
              ImageNet + OOD
            </span>
          </div>

          {busy ? (
            <div className="mt-5 flex min-h-[430px] flex-col items-center justify-center rounded-xl border border-dashed border-line bg-canvas/50 px-6 text-center">
              <span className="grid h-14 w-14 place-items-center rounded-2xl border border-line bg-white text-accent shadow-sm">
                <Loader2 size={24} className="animate-spin" />
              </span>
              <p className="mt-4 text-sm font-semibold">Running inference</p>
              <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-muted">
                Scoring {selectedModelOption.name} probabilities and Hybrid OOD
                diagnostics for your image.
              </p>
              <div className="mt-5 w-full max-w-xs space-y-2">
                {[100, 78, 56].map((width) => (
                  <div
                    key={width}
                    className="h-2 animate-pulse rounded-full bg-line"
                    style={{ width: `${width}%` }}
                  />
                ))}
              </div>
            </div>
          ) : !result ? (
            <div className="mt-5 flex min-h-[430px] flex-col items-center justify-center rounded-xl border border-dashed border-line bg-canvas/50 px-6 text-center">
              <span className="grid h-16 w-16 place-items-center rounded-2xl border border-line bg-white text-accent shadow-sm">
                <ScanSearch size={26} />
              </span>
              <p className="mt-4 text-sm font-semibold">Awaiting an image</p>
              <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-muted">
                Upload a traffic sign image and run analysis to see the
                predicted class, class probabilities, and OOD diagnostics.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-1.5 text-[10px] font-medium text-muted">
                {["3 classes", "96 × 96 input", "ImageNet + OOD"].map((item) => (
                  <span
                    key={item}
                    className="rounded-md border border-line bg-white px-2 py-1"
                  >
                    {item}
                  </span>
                ))}
              </div>
            </div>
          ) : (
            <div className="mt-5">
              <div
                className={`rounded-xl border p-5 ${
                  recognized
                    ? "border-success/15 bg-success-soft"
                    : "border-danger/15 bg-danger-soft"
                }`}
              >
                <div className="flex items-center justify-between gap-3">
                  <span
                    className={`inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-[0.16em] ${
                      recognized ? "text-success" : "text-danger"
                    }`}
                  >
                    {recognized ? (
                      <ShieldCheck size={15} />
                    ) : (
                      <ShieldAlert size={15} />
                    )}
                    {result.status}
                  </span>
                  <span className="text-[11px] text-muted">
                    {statusDetail}
                  </span>
                </div>
                <div className="mt-3 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                  <div className="min-w-0">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-muted">
                      {recognized ? "Predicted class" : "Result"}
                    </p>
                    <h3 className="mt-1 text-2xl font-semibold leading-tight tracking-tight text-ink">
                      {resultTitle}
                    </h3>
                    <p className="mt-1.5 text-xs text-muted">
                      {result.model_executed === false
                        ? "Selected model"
                        : "Model"}{" "}
                      ·{" "}
                      <span className="font-medium text-ink">
                        {resultModelName}
                      </span>
                      {result.model_executed === false
                        ? " · not executed"
                        : ""}
                    </p>
                    {!recognized && (
                      <p className="mt-1 text-xs text-muted">
                        {filterRejected ? "ImageNet label" : "Top candidate"} ·{" "}
                        <span className="font-medium text-ink">
                          {filterRejected
                            ? filterLabel ?? "Unknown"
                            : predictedClass}
                        </span>
                      </p>
                    )}
                  </div>
                  <div className="shrink-0 sm:text-right">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-muted">
                      {confidenceLabel}
                    </p>
                    <p className="mt-0.5 text-3xl font-semibold leading-none tracking-tight tabular-nums text-ink">
                      {confidenceValue != null ? (
                        <>
                          {Number(confidenceValue).toFixed(2)}
                          <span className="text-base text-muted">%</span>
                        </>
                      ) : (
                        <span className="text-base text-muted">—</span>
                      )}
                    </p>
                  </div>
                </div>
              </div>

              {filterStatus && (
                <div className="mt-6">
                  <div className="flex items-end justify-between gap-3">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
                        Pre-filter
                      </p>
                      <h3 className="mt-1 text-sm font-semibold tracking-tight">
                        Google ImageNet Pre-Filter
                      </h3>
                    </div>
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[10px] font-semibold ${
                        filterStatus === "PASSED"
                          ? "border-success/15 bg-success-soft text-success"
                          : filterStatus === "REJECTED"
                            ? "border-danger/15 bg-danger-soft text-danger"
                            : "border-warning/20 bg-warning-soft text-warning"
                      }`}
                    >
                      {filterStatus === "PASSED" ? (
                        <CheckCircle2 size={12} />
                      ) : filterStatus === "REJECTED" ? (
                        <ShieldAlert size={12} />
                      ) : (
                        <AlertTriangle size={12} />
                      )}
                      {filterStatusLabel(filterStatus)}
                    </span>
                  </div>
                  <div
                    className={`mt-3 rounded-xl border p-4 ${
                      filterStatus === "PASSED"
                        ? "border-line bg-canvas/60"
                        : filterStatus === "REJECTED"
                          ? "border-danger/15 bg-danger-soft/60"
                          : "border-warning/20 bg-warning-soft/60"
                    }`}
                  >
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div>
                        <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-muted">
                          ImageNet label
                        </p>
                        <p className="mt-1 break-words text-sm font-semibold text-ink">
                          {filterLabel ?? "—"}
                        </p>
                      </div>
                      <div>
                        <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-muted">
                          Confidence
                        </p>
                        <p className="mt-1 text-sm font-semibold tabular-nums text-ink">
                          {filterConfidence != null
                            ? `${Number(filterConfidence).toFixed(2)}%`
                            : "—"}
                        </p>
                      </div>
                    </div>
                    <p className="mt-3 text-xs leading-relaxed text-muted">
                      {filterReason ||
                        "No ImageNet pre-filter explanation was returned."}
                    </p>
                  </div>
                </div>
              )}

              {filterRejected && (
                <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-line bg-canvas/60 px-3.5 py-3 text-xs leading-relaxed text-muted">
                  <Info size={14} className="mt-0.5 shrink-0" />
                  <span>
                    Hybrid OOD skipped because the ImageNet pre-filter rejected
                    this image.
                  </span>
                </div>
              )}

              {!recognized && !filterRejected && (
                <div className="mt-4 rounded-xl border border-danger/15 bg-danger-soft p-4">
                  <div className="flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.14em] text-danger">
                    <AlertTriangle size={14} />
                    Why this was rejected
                  </div>
                  <ul className="mt-2.5 space-y-1.5 text-xs leading-relaxed text-ink/80">
                    {reasons.map((reason) => (
                      <li key={reason} className="flex gap-2">
                        <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-danger" />
                        <span>{reason}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {!filterRejected && (
                <div className="mt-6">
                  <div className="flex items-end justify-between gap-3">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
                        Distribution
                      </p>
                      <h3 className="mt-1 text-sm font-semibold tracking-tight">
                        Class probabilities
                      </h3>
                    </div>
                    <span className="text-[11px] text-muted">Softmax output</span>
                  </div>
                <div className="mt-3 h-[190px] w-full min-w-0">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={probabilities}
                      layout="vertical"
                      margin={{ top: 0, right: 24, bottom: 0, left: 0 }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        horizontal={false}
                        stroke="#EEF0F2"
                      />
                      <XAxis
                        type="number"
                        domain={[0, 100]}
                        ticks={[0, 25, 50, 75, 100]}
                        tickFormatter={(value) => `${value}%`}
                        tick={{ fill: "#777E87", fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={104}
                        tickFormatter={(value) => shortClassName(String(value))}
                        tick={{ fill: "#4B5159", fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        cursor={{ fill: "rgba(23, 25, 29, 0.03)" }}
                        formatter={(value) => `${Number(value).toFixed(2)}%`}
                        labelFormatter={(label) => shortClassName(String(label))}
                        contentStyle={{
                          borderRadius: 10,
                          border: "1px solid #E5E7EB",
                          boxShadow: "0 8px 24px rgba(23, 25, 29, 0.08)",
                          fontSize: 12,
                        }}
                        labelStyle={{ color: "#17191D", fontWeight: 600 }}
                      />
                      <Bar
                        dataKey="value"
                        barSize={18}
                        radius={[0, 4, 4, 0]}
                        background={{ fill: "#F1F2F4" }}
                      >
                        {probabilities.map((entry) => (
                          <Cell
                            key={entry.name}
                            fill={
                              entry.name === predictedClass
                                ? "#C62828"
                                : "#CFD3D8"
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <ul className="mt-2 space-y-1.5">
                  {probabilities.map((entry) => (
                    <li
                      key={entry.name}
                      className="flex items-center justify-between gap-3 text-xs"
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <span
                          className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                            entry.name === predictedClass
                              ? "bg-accent"
                              : "bg-line"
                          }`}
                        />
                        <span className="truncate text-muted">
                          {entry.name}
                        </span>
                      </span>
                      <span className="shrink-0 font-semibold tabular-nums text-ink">
                        {entry.value.toFixed(2)}%
                      </span>
                    </li>
                  ))}
                </ul>
                </div>
              )}

              {ood && (
                <div className="mt-6">
                  <div className="flex items-end justify-between gap-3">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted">
                        Diagnostics
                      </p>
                      <h3 className="mt-1 text-sm font-semibold tracking-tight">
                        Hybrid OOD analysis
                      </h3>
                    </div>
                    {oodStatus && (
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[10px] font-semibold ${
                          oodStatus === "PASSED"
                            ? "border-success/15 bg-success-soft text-success"
                            : oodStatus === "REJECTED"
                              ? "border-danger/15 bg-danger-soft text-danger"
                              : "border-warning/20 bg-warning-soft text-warning"
                        }`}
                      >
                        {oodStatus === "PASSED" ? (
                          <CheckCircle2 size={12} />
                        ) : oodStatus === "REJECTED" ? (
                          <ShieldAlert size={12} />
                        ) : (
                          <AlertTriangle size={12} />
                        )}
                        {oodStatusLabel(oodStatus)}
                      </span>
                    )}
                  </div>
                  <div className="mt-3 grid gap-2.5 sm:grid-cols-3">
                    <DiagnosticCard
                      label="OOD confidence"
                      value={`${Number(ood.confidence_score).toFixed(2)}%`}
                      helper={`Threshold ${ood.confidence_threshold}%`}
                      passed={ood.confidence_score >= ood.confidence_threshold}
                    />
                    <DiagnosticCard
                      label="Probability margin"
                      value={`${Number(ood.probability_margin).toFixed(2)}%`}
                      helper={`Threshold ${ood.margin_threshold}%`}
                      passed={
                        ood.probability_margin >= ood.margin_threshold
                      }
                    />
                    <DiagnosticCard
                      label="Feature distance"
                      value={Number(ood.feature_distance).toFixed(2)}
                      helper={`Max allowed ${Number(
                        ood.feature_distance_threshold,
                      ).toFixed(2)}`}
                      passed={
                        ood.feature_distance <= ood.feature_distance_threshold
                      }
                    />
                  </div>
                  {ood.feature_layer && (
                    <p className="mt-3 flex items-center gap-1.5 text-[11px] text-muted">
                      <Info size={12} className="shrink-0" />
                      Feature distance measured at{" "}
                      <span className="font-medium text-ink">
                        {ood.feature_layer}
                      </span>
                      .
                    </p>
                  )}
                  {result.ood_calibration && (
                    <p className="mt-2 flex items-center gap-1.5 text-[11px] text-muted">
                      <Info size={12} className="shrink-0" />
                      OOD calibration artifact ·{" "}
                      <span className="font-medium text-ink">
                        {result.ood_calibration}
                      </span>
                    </p>
                  )}
                </div>
              )}

              <p className="mt-5 border-t border-line pt-4 text-[11px] leading-relaxed text-muted">
                {filterRejected
                  ? "The ImageNet pre-filter rejected this image before the selected classifier and Hybrid OOD screening. Results are probabilistic and do not guarantee perfect recognition."
                  : "Hybrid OOD detection combines softmax confidence, probability margin, and feature-space distance. Results are probabilistic and do not guarantee perfect recognition."}
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
