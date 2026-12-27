export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export type ModelId =
  | "custom_cnn_original"
  | "custom_cnn_augmented"
  | "mobilenetv2_original"
  | "mobilenetv2_augmented";

export type ModelInfo = {
  model_id: ModelId;
  name: string;
  architecture: string;
  scenario: "Original" | "Augmented";
  accuracy: number;
  filename: string;
  available: boolean;
  ood_calibration_available: boolean;
  ood_calibration: string;
};

export type ModelsResponse = {
  models: ModelInfo[];
  default_model_id?: ModelId;
};

export type HealthResponse = {
  status: string;
  model_available: boolean;
  model: string;
  ood_calibration_available: boolean;
  ood_calibration: string;
  default_model_id?: ModelId;
  available_models?: ModelId[];
};

export type OODAnalysis = {
  confidence_score: number;
  probability_margin: number;
  feature_distance: number;
  confidence_threshold: number;
  margin_threshold: number;
  feature_distance_threshold: number;
  feature_layer?: string;
  rejection_reasons?: string[];
  rejection_reason?: string | null;
};

export type ImageFilterStatus = "PASSED" | "REJECTED" | "UNAVAILABLE";
export type OODStatus = "PASSED" | "REJECTED" | "SKIPPED" | "UNAVAILABLE";

export type PredictionResponse = {
  success: boolean;
  prediction: string;
  predicted_class?: string;
  confidence: number;
  status: "RECOGNIZED" | "UNKNOWN";
  threshold: number;
  probabilities: Record<string, number>;
  ood_analysis?: OODAnalysis | null;
  ood_status?: OODStatus;
  model_id?: ModelId;
  model_name?: string;
  model_architecture?: string;
  model_scenario?: string;
  model_test_accuracy?: number;
  model_executed?: boolean;
  ood_calibration?: string;
  ood_calibration_available?: boolean;
  image_filter_status?: ImageFilterStatus;
  image_filter_label?: string | null;
  image_filter_confidence?: number | null;
  image_filter_reason?: string | null;
  note?: string;
};

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/api/health`, {
    cache: "no-store",
    signal,
  });
  if (!response.ok) {
    throw new Error("Health check failed");
  }
  return (await response.json()) as HealthResponse;
}

export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse> {
  const response = await fetch(`${API_BASE_URL}/api/models`, {
    cache: "no-store",
    signal,
  });
  if (!response.ok) {
    throw new Error("Model list request failed");
  }
  return (await response.json()) as ModelsResponse;
}
