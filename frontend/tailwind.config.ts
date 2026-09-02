import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        background: "#080a0f",
        foreground: "#f0f4fc",
        lab: {
          surface: "#0e111a",
          surfaceHover: "#151926",
          panel: "#121622",
          border: "#1e2436",
          borderBright: "#2e3752",
          cyan: "#00f0ff",
          cyanGlow: "rgba(0, 240, 255, 0.15)",
          mint: "#00ff9d",
          mintGlow: "rgba(0, 255, 157, 0.15)",
          amber: "#ffb700",
          amberGlow: "rgba(255, 183, 0, 0.15)",
          magenta: "#ff2d95",
          magentaGlow: "rgba(255, 45, 149, 0.15)",
          blue: "#3894ff",
          muted: "#8a94a8",
          darkMuted: "#4b5568",
        },
      },
      fontFamily: {
        mono: [
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "Consolas",
          "Liberation Mono",
          "Courier New",
          "monospace",
        ],
      },
      animation: {
        "pulse-subtle": "pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite",
        "scan-line": "scanline 8s linear infinite",
      },
      keyframes: {
        scanline: {
          "0%": { transform: "translateY(-100%)" },
          "100%": { transform: "translateY(1000%)" },
        },
      },
    },
  },
  plugins: [],
};

export default config;
