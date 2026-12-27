import type { Metadata } from "next";
import { ModelAnalytics } from "@/components/model-analytics";

export const metadata: Metadata = {
  title: "Model Analytics | SIGNIFY",
  description:
    "Compare model metrics, training curves, and confusion matrices across four experiments.",
};

export default function ModelAnalyticsPage() {
  return <ModelAnalytics />;
}
