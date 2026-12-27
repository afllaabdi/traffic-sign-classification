import type { Metadata } from "next";
import { DatasetExplorer } from "@/components/dataset-explorer";

export const metadata: Metadata = {
  title: "Dataset Explorer | SIGNIFY",
  description:
    "Explore class distribution, dataset splits, preprocessing, and augmentation for the SIGNIFY dataset.",
};

export default function DatasetExplorerPage() {
  return <DatasetExplorer />;
}
