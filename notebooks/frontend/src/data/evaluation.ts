import type { ModelId } from "@/lib/api";

export type ExperimentKey =
  | "custom-cnn-original"
  | "custom-cnn-augmented"
  | "mobilenetv2-original"
  | "mobilenetv2-augmented";

export type HistoryPoint = {
  epoch: number;
  trainAccuracy: number;
  trainLoss: number;
  valAccuracy: number;
  valLoss: number;
};

export type Experiment = {
  key: ExperimentKey;
  modelId: ModelId;
  name: string;
  architecture: "Custom CNN" | "MobileNetV2";
  scenario: "Original" | "Augmented";
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusionMatrix: number[][];
  history: HistoryPoint[];
};

export type DatasetInfo = {
  images: number;
  classes: number;
  size: string;
  splits: {
    training: number;
    validation: number;
    testing: number;
  };
  class_distribution: Array<{
    name: string;
    training: number;
    validation: number;
    testing: number;
  }>;
};

type HistoryTuple = [number, number, number, number, number];

function toHistory(rows: HistoryTuple[]): HistoryPoint[] {
  return rows.map(([epoch, trainAccuracy, trainLoss, valAccuracy, valLoss]) => ({
    epoch,
    trainAccuracy,
    trainLoss,
    valAccuracy,
    valLoss,
  }));
}

export const CLASSES = [
  "Speed Limit 30 km/h",
  "Speed Limit 50 km/h",
  "Yield",
] as const;

export const SHORT_CLASSES = ["SL 30", "SL 50", "Yield"];

const customCnnOriginalHistory: HistoryTuple[] = [
  [1, 0.7824, 0.8489, 0.5905, 1.2106],
  [2, 0.9479, 0.1427, 0.8763, 0.285],
  [3, 0.9664, 0.0914, 0.9457, 0.2073],
  [4, 0.9655, 0.1122, 0.9195, 0.2717],
  [5, 0.9757, 0.1014, 0.9336, 0.2642],
  [6, 0.9813, 0.0736, 0.8954, 0.5864],
  [7, 0.9905, 0.0301, 0.993, 0.0375],
  [8, 0.9966, 0.0112, 0.992, 0.024],
  [9, 0.9957, 0.0135, 0.994, 0.0131],
  [10, 0.9968, 0.0117, 0.9819, 0.0609],
  [11, 0.9955, 0.011, 0.995, 0.0192],
  [12, 0.9978, 0.006, 0.995, 0.0092],
  [13, 0.9968, 0.0092, 0.994, 0.0209],
  [14, 0.9966, 0.0093, 0.9859, 0.0592],
  [15, 0.995, 0.016, 0.9668, 0.1729],
  [16, 0.9972, 0.0082, 0.995, 0.0242],
  [17, 0.9994, 0.0029, 0.999, 0.0062],
  [18, 0.9994, 0.0023, 0.998, 0.0048],
  [19, 0.9996, 0.0023, 0.999, 0.0062],
  [20, 0.9994, 0.0018, 0.998, 0.0038],
  [21, 0.9991, 0.0021, 0.999, 0.004],
  [22, 0.9994, 0.0021, 0.999, 0.0028],
  [23, 0.9991, 0.0024, 0.998, 0.0042],
  [24, 0.9998, 0.00082566, 0.998, 0.0068],
  [25, 1.0, 0.00071536, 0.998, 0.0043],
  [26, 1.0, 0.00067368, 0.997, 0.0049],
  [27, 0.9998, 0.00072944, 0.997, 0.0055],
  [28, 0.9994, 0.0014, 0.997, 0.0055],
  [29, 0.9998, 0.00073738, 0.997, 0.0052],
];

const customCnnAugmentedHistory: HistoryTuple[] = [
  [1, 0.6833, 1.2195, 0.3672, 4.4039],
  [2, 0.8076, 0.3977, 0.6559, 1.3606],
  [3, 0.8996, 0.2318, 0.8934, 0.2105],
  [4, 0.9084, 0.2558, 0.8974, 0.3049],
  [5, 0.9379, 0.1613, 0.9658, 0.0706],
  [6, 0.9554, 0.1294, 0.8934, 0.4131],
  [7, 0.9573, 0.1595, 0.9416, 0.1519],
  [8, 0.9797, 0.0628, 0.9799, 0.0522],
  [9, 0.9632, 0.124, 0.9748, 0.0726],
  [10, 0.9782, 0.0665, 0.995, 0.0192],
  [11, 0.9873, 0.0395, 0.9899, 0.0281],
  [12, 0.9873, 0.0393, 0.997, 0.0099],
  [13, 0.9933, 0.0217, 0.998, 0.0066],
  [14, 0.9927, 0.02, 0.995, 0.0078],
  [15, 0.9968, 0.0088, 0.998, 0.0137],
  [16, 0.9955, 0.0155, 0.9889, 0.0358],
  [17, 0.9959, 0.0109, 0.994, 0.0136],
  [18, 0.995, 0.0152, 0.996, 0.0252],
  [19, 0.9961, 0.0119, 0.997, 0.0183],
  [20, 0.997, 0.0094, 0.998, 0.015],
];

const mobilenetv2OriginalHistory: HistoryTuple[] = [
  [1, 0.8401, 0.3386, 0.9014, 0.2276],
  [2, 0.9259, 0.1799, 0.9316, 0.185],
  [3, 0.9433, 0.1333, 0.9396, 0.1399],
  [4, 0.9677, 0.0938, 0.9527, 0.1231],
  [5, 0.9716, 0.0752, 0.9577, 0.1084],
  [6, 0.9787, 0.0572, 0.9608, 0.1009],
  [7, 0.981, 0.0548, 0.9577, 0.0999],
  [8, 0.9853, 0.0385, 0.9658, 0.0892],
  [9, 0.9894, 0.0315, 0.9648, 0.0866],
  [10, 0.9938, 0.0227, 0.9487, 0.1493],
  [11, 0.9782, 0.056, 0.9608, 0.1103],
  [12, 0.9912, 0.0249, 0.9708, 0.0848],
  [13, 0.9931, 0.0203, 0.9688, 0.0919],
  [14, 0.9957, 0.015, 0.9738, 0.0777],
  [15, 0.9948, 0.0166, 0.9728, 0.0754],
  [16, 0.9961, 0.016, 0.9678, 0.0887],
  [17, 0.9942, 0.0145, 0.9547, 0.1087],
  [18, 0.9953, 0.0132, 0.9738, 0.078],
  [19, 0.9981, 0.0058, 0.9728, 0.077],
  [20, 0.9985, 0.0052, 0.9759, 0.0739],
  [21, 0.9994, 0.0032, 0.9769, 0.0758],
  [22, 0.9994, 0.0035, 0.9618, 0.133],
  [23, 0.9976, 0.0061, 0.9748, 0.0739],
  [24, 0.9998, 0.003, 0.9748, 0.083],
  [25, 0.9996, 0.0028, 0.9738, 0.0746],
  [26, 0.9998, 0.002, 0.9718, 0.0787],
  [27, 0.9991, 0.0029, 0.9728, 0.0785],
];

const mobilenetv2AugmentedHistory: HistoryTuple[] = [
  [1, 0.8158, 0.3804, 0.8581, 0.286],
  [2, 0.892, 0.2459, 0.9205, 0.1926],
  [3, 0.9188, 0.1953, 0.9276, 0.1777],
  [4, 0.9317, 0.1715, 0.9235, 0.1817],
  [5, 0.9392, 0.1527, 0.9215, 0.1717],
  [6, 0.9392, 0.1395, 0.9215, 0.186],
  [7, 0.9457, 0.1283, 0.9477, 0.1484],
  [8, 0.9489, 0.1224, 0.9507, 0.1353],
  [9, 0.9604, 0.1016, 0.9437, 0.1463],
  [10, 0.9552, 0.1195, 0.9205, 0.201],
  [11, 0.9647, 0.0868, 0.9366, 0.1553],
  [12, 0.9718, 0.0778, 0.9588, 0.1098],
  [13, 0.972, 0.0712, 0.9507, 0.1399],
  [14, 0.978, 0.0622, 0.9638, 0.0985],
  [15, 0.9806, 0.0559, 0.9618, 0.1125],
  [16, 0.9791, 0.064, 0.9547, 0.1314],
  [17, 0.9802, 0.0569, 0.9567, 0.1258],
  [18, 0.9817, 0.0512, 0.9618, 0.1],
  [19, 0.9847, 0.0458, 0.9507, 0.1343],
  [20, 0.9845, 0.0418, 0.9598, 0.1162],
  [21, 0.9899, 0.0358, 0.9577, 0.1169],
];

export const EXPERIMENTS: Experiment[] = [
  {
    key: "custom-cnn-original",
    modelId: "custom_cnn_original",
    name: "Custom CNN Original",
    architecture: "Custom CNN",
    scenario: "Original",
    accuracy: 99.89949748743719,
    precision: 99.90167158308752,
    recall: 99.8998998998999,
    f1: 99.90063785756858,
    confusionMatrix: [
      [332, 1, 0],
      [0, 338, 0],
      [0, 0, 324],
    ],
    history: toHistory(customCnnOriginalHistory),
  },
  {
    key: "custom-cnn-augmented",
    modelId: "custom_cnn_augmented",
    name: "Custom CNN Augmented",
    architecture: "Custom CNN",
    scenario: "Augmented",
    accuracy: 99.79899497487436,
    precision: 99.80128057051134,
    recall: 99.80128057051134,
    f1: 99.80128057051134,
    confusionMatrix: [
      [332, 1, 0],
      [1, 337, 0],
      [0, 0, 324],
    ],
    history: toHistory(customCnnAugmentedHistory),
  },
  {
    key: "mobilenetv2-original",
    modelId: "mobilenetv2_original",
    name: "MobileNetV2 Original",
    architecture: "MobileNetV2",
    scenario: "Original",
    accuracy: 97.28643216080401,
    precision: 97.31818127969105,
    recall: 97.31654731654731,
    f1: 97.31722215435191,
    confusionMatrix: [
      [319, 14, 0],
      [13, 325, 0],
      [0, 0, 324],
    ],
    history: toHistory(mobilenetv2OriginalHistory),
  },
  {
    key: "mobilenetv2-augmented",
    modelId: "mobilenetv2_augmented",
    name: "MobileNetV2 Augmented",
    architecture: "MobileNetV2",
    scenario: "Augmented",
    accuracy: 97.38693467336684,
    precision: 97.4635810710577,
    recall: 97.40776279237818,
    f1: 97.41513168812081,
    confusionMatrix: [
      [314, 19, 0],
      [7, 331, 0],
      [0, 0, 324],
    ],
    history: toHistory(mobilenetv2AugmentedHistory),
  },
];

export const RANKED_EXPERIMENTS = [...EXPERIMENTS].sort(
  (a, b) => b.accuracy - a.accuracy,
);

export const DATASET_INFO: DatasetInfo = {
  images: 6630,
  classes: 3,
  size: "96x96 RGB",
  splits: {
    training: 4641,
    validation: 994,
    testing: 995,
  },
  class_distribution: [
    {
      name: "Speed Limit 30 km/h",
      training: 1554,
      validation: 333,
      testing: 333,
    },
    {
      name: "Speed Limit 50 km/h",
      training: 1575,
      validation: 337,
      testing: 338,
    },
    { name: "Yield", training: 1512, validation: 324, testing: 324 },
  ],
};

export const PREPROCESSING_STEPS = [
  {
    title: "RGB conversion",
    detail: "Every image is converted to a 3-channel RGB signal.",
  },
  {
    title: "Resize to 96 × 96",
    detail: "Images are resized to 96 × 96 px using LANCZOS resampling.",
  },
  {
    title: "Normalize pixels",
    detail: "Pixel values are scaled from 0–255 to 0–1 with ÷ 255.0.",
  },
];

export const AUGMENTATION_SETTINGS = [
  { label: "Rotation range", value: "8°" },
  { label: "Width shift", value: "8%" },
  { label: "Height shift", value: "8%" },
  { label: "Zoom range", value: "10%" },
  { label: "Fill mode", value: "nearest" },
];

export function formatPercent(value: number): string {
  return `${value.toFixed(2)}%`;
}

export function formatCount(value: number): string {
  return value.toLocaleString("en-US");
}
