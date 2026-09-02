"use client";

import React from "react";
import {
  Activity,
  Box,
  Eye,
  Hand,
  Layers,
  RotateCcw,
  Sliders,
  Sparkles,
  Terminal,
} from "lucide-react";
import { ControlSettings, TrackingMode } from "@/types/vision";

interface TrackingControlsProps {
  settings: ControlSettings;
  onUpdateSettings: (newSettings: Partial<ControlSettings>) => void;
  onReset: () => void;
}

export const TrackingControls: React.FC<TrackingControlsProps> = ({
  settings,
  onUpdateSettings,
  onReset,
}) => {
  const modes: TrackingMode[] = ["Face + Hands", "Face Only", "Hands Only"];

  return (
    <div className="bg-lab-surface rounded-lg border border-lab-border p-3.5 select-none font-mono text-xs shadow-xl">
      <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4">
        {/* Left: Mode Selector Buttons */}
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 text-lab-muted mr-1">
            <Sliders className="w-3.5 h-3.5 text-lab-cyan" />
            <span className="font-bold text-foreground">TRACKING MODE:</span>
          </div>

          <div className="flex items-center gap-1 p-0.5 bg-lab-panel rounded border border-lab-border">
            {modes.map((m) => (
              <button
                key={m}
                onClick={() => onUpdateSettings({ mode: m })}
                className={`px-2.5 py-1 rounded text-[11px] font-semibold transition-all ${
                  settings.mode === m
                    ? "bg-lab-cyan text-black shadow-[0_0_10px_rgba(0,240,255,0.4)]"
                    : "text-lab-muted hover:text-foreground hover:bg-lab-surface"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        {/* Right: Feature Toggles */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Face Tracking Toggle */}
          <button
            onClick={() => onUpdateSettings({ faceTracking: !settings.faceTracking })}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border transition-all ${
              settings.faceTracking
                ? "bg-lab-cyan/15 border-lab-cyan/60 text-lab-cyan"
                : "bg-lab-panel border-lab-border text-lab-muted hover:border-lab-borderBright"
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>FACE [{settings.faceTracking ? "ON" : "OFF"}]</span>
          </button>

          {/* Hand Tracking Toggle */}
          <button
            onClick={() => onUpdateSettings({ handTracking: !settings.handTracking })}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border transition-all ${
              settings.handTracking
                ? "bg-lab-amber/15 border-lab-amber/60 text-lab-amber"
                : "bg-lab-panel border-lab-border text-lab-muted hover:border-lab-borderBright"
            }`}
          >
            <Hand className="w-3.5 h-3.5" />
            <span>HANDS [{settings.handTracking ? "ON" : "OFF"}]</span>
          </button>

          {/* Gesture Recognition Toggle */}
          <button
            onClick={() => onUpdateSettings({ gestureRecognition: !settings.gestureRecognition })}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border transition-all ${
              settings.gestureRecognition
                ? "bg-lab-magenta/15 border-lab-magenta/60 text-lab-magenta"
                : "bg-lab-panel border-lab-border text-lab-muted hover:border-lab-borderBright"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>GESTURES [{settings.gestureRecognition ? "ON" : "OFF"}]</span>
          </button>

          {/* Face Mesh Toggle */}
          <button
            onClick={() => onUpdateSettings({ faceMesh: !settings.faceMesh })}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border transition-all ${
              settings.faceMesh
                ? "bg-lab-panel border-lab-borderBright text-foreground"
                : "bg-lab-panel border-lab-border text-lab-muted hover:text-foreground"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>MESH [{settings.faceMesh ? "ON" : "OFF"}]</span>
          </button>

          {/* Hand Skeleton Bones Toggle */}
          <button
            onClick={() => onUpdateSettings({ handBones: !settings.handBones })}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border transition-all ${
              settings.handBones
                ? "bg-lab-panel border-lab-borderBright text-foreground"
                : "bg-lab-panel border-lab-border text-lab-muted hover:text-foreground"
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            <span>BONES [{settings.handBones ? "ON" : "OFF"}]</span>
          </button>

          {/* Bounding Boxes Toggle */}
          <button
            onClick={() => onUpdateSettings({ boundingBoxes: !settings.boundingBoxes })}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border transition-all ${
              settings.boundingBoxes
                ? "bg-lab-panel border-lab-borderBright text-foreground"
                : "bg-lab-panel border-lab-border text-lab-muted hover:text-foreground"
            }`}
          >
            <Box className="w-3.5 h-3.5" />
            <span>BOXES [{settings.boundingBoxes ? "ON" : "OFF"}]</span>
          </button>

          {/* Reset Pipeline */}
          <button
            onClick={onReset}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded border border-red-500/30 bg-red-500/10 text-red-400 hover:bg-red-500/20 transition-colors ml-auto"
            title="Re-initialize vision trackers and buffers"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>RESET</span>
          </button>
        </div>
      </div>
    </div>
  );
};
