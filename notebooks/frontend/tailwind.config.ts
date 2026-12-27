import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#F4F5F7",
        surface: "#FFFFFF",
        ink: {
          DEFAULT: "#17191D",
          soft: "#2B2F36",
        },
        accent: {
          DEFAULT: "#C62828",
          hover: "#A81F1F",
          soft: "#FBEBEB",
        },
        muted: "#777E87",
        line: "#E5E7EB",
        success: {
          DEFAULT: "#16845B",
          soft: "#ECF8F2",
        },
        warning: {
          DEFAULT: "#D99A28",
          soft: "#FCF6E8",
        },
        danger: {
          DEFAULT: "#C62828",
          soft: "#FDF1F1",
        },
      },
      fontFamily: {
        sans: [
          "Inter",
          "Segoe UI",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "sans-serif",
        ],
      },
      boxShadow: {
        card: "0 1px 2px rgba(23, 25, 29, 0.04), 0 8px 24px rgba(23, 25, 29, 0.03)",
        pop: "0 12px 32px rgba(23, 25, 29, 0.12)",
      },
    },
  },
  plugins: [],
};

export default config;
