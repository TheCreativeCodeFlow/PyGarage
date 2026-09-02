"use client";

import React, { useState } from "react";
import {
  Camera,
  Crosshair,
  Eye,
  Hand,
  Layers,
  Maximize2,
  Minimize2,
  Radio,
  Sparkles,
} from "lucide-react";
import {
  ConnectionStatus,
  ControlSettings,
  TrackingState,
} from "@/types/vision";

interface VisionViewportProps {
  state: TrackingState;
  status: ConnectionStatus;
  settings: ControlSettings;
  streamUrl?: string;
  isSimulating: boolean;
  onToggleSimulate: () => void;
}

export const VisionViewport: React.FC<VisionViewportProps> = ({
  state,
  status,
  settings,
  streamUrl,
  isSimulating,
  onToggleSimulate,
}) => {
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  const toggleFullscreen = () => {
    const el = document.getElementById("vision-viewport-container");
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen?.().catch(() => {});
      setIsFullscreen(true);
    } else {
      document.exitFullscreen?.().catch(() => {});
      setIsFullscreen(false);
    }
  };

  return (
    <div
      id="vision-viewport-container"
      className="relative flex-1 flex flex-col min-h-[420px] lg:min-h-[520px] bg-lab-surface rounded-lg border border-lab-border overflow-hidden shadow-2xl"
    >
      {/* Viewport Header Bar */}
      <div className="h-9 px-3 bg-lab-panel/90 border-b border-lab-border flex items-center justify-between text-xs font-mono select-none">
        <div className="flex items-center gap-2 text-lab-muted">
          <Camera className="w-3.5 h-3.5 text-lab-cyan" />
          <span className="font-semibold text-foreground">VIEWPORT_01</span>
          <span className="text-lab-darkMuted">•</span>
          <span>{state.resolution.width}x{state.resolution.height}</span>
          <span className="text-lab-darkMuted">•</span>
          <span className="text-lab-mint font-semibold">{state.fps.toFixed(1)} FPS</span>
        </div>

        {/* Viewport Toolbar Buttons */}
        <div className="flex items-center gap-1">
          <button
            onClick={() => setShowGrid(!showGrid)}
            className={`p-1 rounded transition-colors ${
              showGrid
                ? "bg-lab-border text-lab-cyan"
                : "text-lab-muted hover:text-foreground"
            }`}
            title="Toggle Technical Alignment Grid"
          >
            <Crosshair className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={toggleFullscreen}
            className="p-1 rounded text-lab-muted hover:text-foreground transition-colors"
            title="Toggle Fullscreen"
          >
            {isFullscreen ? (
              <Minimize2 className="w-3.5 h-3.5" />
            ) : (
              <Maximize2 className="w-3.5 h-3.5" />
            )}
          </button>
        </div>
      </div>

      {/* Main View Area */}
      <div className={`relative flex-1 flex items-center justify-center overflow-hidden bg-[#05070b] ${showGrid ? "lab-grid-bg" : ""}`}>
        {/* Subtle Scanlines */}
        <div className="absolute inset-0 scanlines pointer-events-none opacity-40 z-10" />

        {/* Technical Corner Registration Brackets */}
        <div className="absolute top-3 left-3 w-4 h-4 border-t-2 border-l-2 border-lab-cyan/60 pointer-events-none z-20" />
        <div className="absolute top-3 right-3 w-4 h-4 border-t-2 border-r-2 border-lab-cyan/60 pointer-events-none z-20" />
        <div className="absolute bottom-3 left-3 w-4 h-4 border-b-2 border-l-2 border-lab-cyan/60 pointer-events-none z-20" />
        <div className="absolute bottom-3 right-3 w-4 h-4 border-b-2 border-r-2 border-lab-cyan/60 pointer-events-none z-20" />

        {/* Center Reticle */}
        <div className="absolute w-6 h-6 border border-lab-border/40 rounded-full pointer-events-none flex items-center justify-center opacity-30">
          <div className="w-1.5 h-1.5 bg-lab-cyan rounded-full" />
        </div>

        {/* Content Mode 1: Real-time Connected Backend Video Stream */}
        {status === "CONNECTED" && streamUrl ? (
          <div className="relative w-full h-full flex items-center justify-center z-10 select-none overflow-hidden">
            {/* Live MJPEG Stream Element */}
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={streamUrl}
              alt="PyGarage Real-time Vision Stream"
              className="w-full h-full object-contain pointer-events-none"
            />

            <div className="absolute bottom-3 left-4 text-[11px] font-mono text-lab-mint bg-lab-panel/90 px-2.5 py-1 rounded border border-lab-mint/40 flex items-center gap-2 shadow-[0_0_10px_rgba(0,255,157,0.2)]">
              <span className="w-2 h-2 rounded-full bg-lab-mint animate-pulse" />
              <span className="font-semibold">LIVE PYTHON BACKEND STREAM ACTIVE</span>
            </div>
          </div>
        ) : isSimulating ? (
          /* Content Mode 2: Simulated Standby Overlays */
          <div className="relative w-full h-full flex items-center justify-center z-10 select-none">
            {/* Synthetic Face Bounding Box & Landmarks Overlay */}
            {settings.faceTracking && state.faces.map((face) => (
              <div
                key={`face-${face.id}`}
                className="absolute border border-lab-cyan/80 bg-lab-cyan/5 rounded transition-all duration-150"
                style={{
                  left: "32%",
                  top: "22%",
                  width: "36%",
                  height: "46%",
                  boxShadow: "0 0 15px rgba(0,240,255,0.15)",
                }}
              >
                {/* Face ID Tag */}
                <div className="absolute -top-6 left-0 px-2 py-0.5 bg-lab-panel border border-lab-cyan/80 text-[11px] font-mono text-lab-cyan font-bold rounded flex items-center gap-1">
                  <Eye className="w-3 h-3" />
                  <span>Face #{face.id}</span>
                  <span className="text-[9px] text-lab-muted">({Math.round(face.confidence * 100)}%)</span>
                </div>

                {/* Simulated Mesh Dots if enabled */}
                {settings.faceMesh && (
                  <div className="w-full h-full relative opacity-60">
                    <div className="absolute top-[35%] left-[30%] w-1.5 h-1.5 bg-lab-cyan rounded-full" />
                    <div className="absolute top-[35%] right-[30%] w-1.5 h-1.5 bg-lab-cyan rounded-full" />
                    <div className="absolute top-[52%] left-[50%] w-1.5 h-1.5 bg-lab-cyan rounded-full -translate-x-1/2" />
                    <div className="absolute bottom-[28%] left-[50%] w-2 h-1 bg-lab-cyan/80 rounded-full -translate-x-1/2" />
                  </div>
                )}
              </div>
            ))}

            {/* Synthetic Hand Bounding Box & Skeleton Overlay */}
            {settings.handTracking && state.hands.map((hand) => (
              <div
                key={`hand-${hand.id}`}
                className="absolute border border-lab-amber/80 bg-lab-amber/5 rounded transition-all duration-150"
                style={{
                  left: "14%",
                  top: "42%",
                  width: "22%",
                  height: "44%",
                  boxShadow: "0 0 15px rgba(255,183,0,0.15)",
                }}
              >
                {/* Hand Tag */}
                <div className="absolute -top-6 left-0 px-2 py-0.5 bg-lab-panel border border-lab-amber/80 text-[11px] font-mono text-lab-amber font-bold rounded flex items-center gap-1.5">
                  <Hand className="w-3 h-3" />
                  <span>{hand.handedness.toUpperCase()} #{hand.id}</span>
                </div>

                {/* Recognized Gesture Badge */}
                {settings.gestureRecognition && hand.gesture && hand.gesture !== "NONE" && (
                  <div className="absolute -bottom-7 left-0 px-2 py-0.5 bg-lab-panel border border-lab-magenta text-[10px] font-mono text-lab-magenta font-bold rounded animate-pulse">
                    GESTURE: {hand.gesture.replace("_", " ")}
                  </div>
                )}
              </div>
            ))}

            {/* Simulated Frame Note */}
            <div className="absolute bottom-3 left-4 text-[11px] font-mono text-lab-cyan bg-lab-panel/90 px-2.5 py-1 rounded border border-lab-border flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-lab-cyan animate-ping" />
              <span>STANDBY SIMULATION ACTIVE</span>
            </div>
          </div>
        ) : (
          /* Content Mode 3: Standby Screen (Disconnected & not simulating) */
          <div className="flex flex-col items-center justify-center text-center p-6 z-20 max-w-md">
            <div className="relative mb-4 flex items-center justify-center">
              <div className="w-16 h-16 rounded-full bg-lab-panel border border-lab-border flex items-center justify-center shadow-lg">
                <Radio className="w-7 h-7 text-lab-muted animate-pulse" />
              </div>
              <div className="absolute inset-0 rounded-full border border-lab-cyan/30 animate-ping opacity-25" />
            </div>

            <h3 className="font-mono font-bold text-sm text-foreground tracking-wider mb-1">
              STANDBY // AWAITING BACKEND STREAM
            </h3>
            <p className="font-mono text-xs text-lab-muted mb-4 leading-relaxed">
              Start the Python vision streaming server locally or activate the frontend simulation mode to inspect UI telemetry.
            </p>

            <div className="flex flex-col sm:flex-row items-center gap-2">
              <button
                onClick={onToggleSimulate}
                className="flex items-center gap-2 px-3.5 py-1.5 bg-lab-cyan/15 hover:bg-lab-cyan/25 border border-lab-cyan/50 text-lab-cyan font-mono text-xs font-semibold rounded transition-all shadow-[0_0_15px_rgba(0,240,255,0.2)]"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>START UI SIMULATION</span>
              </button>

              <code className="text-[11px] font-mono bg-lab-panel px-3 py-1.5 rounded border border-lab-border text-lab-muted">
                python experiments/face_tracking/server.py
              </code>
            </div>
          </div>
        )}
      </div>

      {/* Viewport Telemetry Footer */}
      <div className="h-8 px-4 bg-lab-panel/90 border-t border-lab-border flex items-center justify-between text-[11px] font-mono text-lab-muted select-none">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-1.5">
            <span className="text-lab-darkMuted">FACES:</span>
            <span className="text-foreground font-semibold">{state.faces.length}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-lab-darkMuted">HANDS:</span>
            <span className="text-foreground font-semibold">{state.hands.length}</span>
          </div>
          {state.hands.length > 0 && state.hands[0].gesture && (
            <div className="flex items-center gap-1.5">
              <span className="text-lab-darkMuted">GESTURE:</span>
              <span className="text-lab-magenta font-semibold">
                {state.hands[0].gesture.replace("_", " ")}
              </span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 text-lab-mint">
          <span className="w-1.5 h-1.5 rounded-full bg-lab-mint animate-pulse" />
          <span>REAL-TIME PIPELINE</span>
        </div>
      </div>
    </div>
  );
};
