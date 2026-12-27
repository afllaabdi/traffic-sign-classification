import type { Metadata } from "next";
import { RecognitionStudio } from "@/components/recognition-studio";

export const metadata: Metadata = {
  title: "Recognition Studio | SIGNIFY",
  description:
    "Upload a traffic sign image and inspect prediction probabilities with hybrid OOD diagnostics.",
};

export default function RecognitionStudioPage() {
  return <RecognitionStudio />;
}
