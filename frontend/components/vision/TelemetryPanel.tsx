"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowDown,
  Pause,
  Play,
  Terminal,
  Trash2,
} from "lucide-react";
import {
  EventCategory,
  TelemetryEvent,
  TrackingState,
} from "@/types/vision";

interface TelemetryPanelProps {
  events: TelemetryEvent[];
  state: TrackingState;
  onClearEvents: () => void;
}

export const TelemetryPanel: React.FC<TelemetryPanelProps> = ({
  events,
  state,
  onClearEvents,
}) => {
  const [isPaused, setIsPaused] = useState<boolean>(false);
  const [autoScroll, setAutoScroll] = useState<boolean>(true);
  const scrollRef = useRef<HTMLDivElement>(null);

  // Auto-scroll when new events arrive
  useEffect(() => {
    if (autoScroll && !isPaused && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [events, autoScroll, isPaused]);

  const getCategoryBadgeClass = (category: EventCategory) => {
    switch (category) {
      case "FACE":
        return "bg-lab-cyan/15 text-lab-cyan border-lab-cyan/40";
      case "HAND":
        return "bg-lab-amber/15 text-lab-amber border-lab-amber/40";
      case "FINGER":
        return "bg-lab-mint/15 text-lab-mint border-lab-mint/40";
      case "GESTURE":
        return "bg-lab-magenta/15 text-lab-magenta border-lab-magenta/40";
      case "PERFORMANCE":
        return "bg-lab-blue/15 text-lab-blue border-lab-blue/40";
      case "TRACKING":
        return "bg-yellow-500/15 text-yellow-400 border-yellow-500/40";
      case "SYSTEM":
      default:
        return "bg-gray-700/30 text-gray-300 border-gray-600/40";
    }
  };

  return (
    <div className="w-full lg:w-[380px] xl:w-[420px] flex flex-col h-full bg-lab-surface rounded-lg border border-lab-border overflow-hidden shadow-2xl">
      {/* Panel Header */}
      <div className="h-9 px-3 bg-lab-panel/90 border-b border-lab-border flex items-center justify-between text-xs font-mono select-none">
        <div className="flex items-center gap-2 text-foreground font-semibold">
          <Terminal className="w-3.5 h-3.5 text-lab-cyan" />
          <span>TELEMETRY CONSOLE</span>
        </div>

        {/* Console Controls */}
        <div className="flex items-center gap-1">
          <button
            onClick={() => setAutoScroll(!autoScroll)}
            className={`px-1.5 py-0.5 rounded text-[10px] flex items-center gap-1 border transition-colors ${
              autoScroll
                ? "bg-lab-cyan/15 border-lab-cyan text-lab-cyan"
                : "bg-lab-panel border-lab-border text-lab-muted"
            }`}
            title="Toggle Auto-Scroll"
          >
            <ArrowDown className="w-3 h-3" />
            <span>AUTO</span>
          </button>
          <button
            onClick={() => setIsPaused(!isPaused)}
            className={`px-1.5 py-0.5 rounded text-[10px] flex items-center gap-1 border transition-colors ${
              isPaused
                ? "bg-lab-amber/15 border-lab-amber text-lab-amber"
                : "bg-lab-panel border-lab-border text-lab-muted hover:text-foreground"
            }`}
            title="Pause / Resume Live Feed"
          >
            {isPaused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
            <span>{isPaused ? "RESUME" : "PAUSE"}</span>
          </button>
          <button
            onClick={onClearEvents}
            className="p-1 rounded text-lab-muted hover:text-red-400 hover:bg-red-500/10 border border-transparent hover:border-red-500/30 transition-colors"
            title="Clear In-Memory Buffer"
          >
            <Trash2 className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* Notice Banner */}
      <div className="px-3 py-1 bg-lab-panel/50 border-b border-lab-border flex items-center justify-between text-[10px] font-mono select-none">
        <div className="flex items-center gap-1.5 text-lab-mint">
          <span className="w-1.5 h-1.5 rounded-full bg-lab-mint animate-pulse" />
          <span>LIVE SESSION ONLY</span>
        </div>
        <span className="text-lab-darkMuted">MAX BUFFER: 100</span>
      </div>

      {/* Scrollable Event Stream */}
      <div
        ref={scrollRef}
        className="flex-1 p-2.5 overflow-y-auto space-y-1.5 font-mono text-xs select-text min-h-[260px]"
      >
        {events.length === 0 ? (
          <div className="h-full flex items-center justify-center text-center text-lab-muted text-xs p-6 select-none">
            No telemetry events recorded yet.
          </div>
        ) : (
          events.map((ev) => (
            <div
              key={ev.id}
              className="flex items-start gap-2 p-1.5 rounded bg-lab-panel/40 border border-lab-border/60 hover:border-lab-borderBright transition-colors text-[11px]"
            >
              {/* Timestamp */}
              <span className="text-lab-darkMuted whitespace-nowrap pt-0.5">
                {ev.timestamp}
              </span>

              {/* Category Pill */}
              <span
                className={`px-1.5 py-0.2 rounded border text-[9px] font-bold tracking-wider whitespace-nowrap ${getCategoryBadgeClass(
                  ev.category
                )}`}
              >
                {ev.category}
              </span>

              {/* Message */}
              <span className="text-foreground break-all leading-tight">
                {ev.message}
              </span>
            </div>
          ))
        )}
      </div>

      {/* Current State Summary Footer */}
      <div className="p-3 bg-lab-panel border-t border-lab-border select-none font-mono">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-bold text-foreground">CURRENT STATE</span>
          <span className="text-[10px] text-lab-mint font-semibold">
            {state.fps.toFixed(1)} FPS
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 text-xs">
          {/* Faces Count */}
          <div className="p-2 rounded bg-lab-surface border border-lab-border">
            <span className="text-[10px] text-lab-muted block mb-0.5">FACES DETECTED</span>
            <span className="font-bold text-lab-cyan text-sm">{state.faces.length}</span>
          </div>

          {/* Hands Count */}
          <div className="p-2 rounded bg-lab-surface border border-lab-border">
            <span className="text-[10px] text-lab-muted block mb-0.5">HANDS DETECTED</span>
            <span className="font-bold text-lab-amber text-sm">{state.hands.length}</span>
          </div>
        </div>

        {/* Hand & Finger States Detail */}
        {state.hands.length > 0 && (
          <div className="mt-2 p-2 rounded bg-lab-surface border border-lab-border space-y-1 text-[11px]">
            {state.hands.map((hand) => (
              <div key={`hud-hand-${hand.id}`} className="flex flex-col gap-0.5">
                <div className="flex items-center justify-between">
                  <span className="text-lab-amber font-semibold">
                    {hand.handedness} Hand #{hand.id}
                  </span>
                  {hand.gesture && hand.gesture !== "NONE" && (
                    <span className="px-1.5 py-0.2 text-[9px] font-bold rounded bg-lab-magenta/20 text-lab-magenta border border-lab-magenta/40">
                      {hand.gesture.replace("_", " ")}
                    </span>
                  )}
                </div>

                {hand.fingerStates && (
                  <div className="flex items-center gap-2 text-[10px] text-lab-muted">
                    <span>
                      T:{hand.fingerStates.thumb === "OPEN" ? "O" : "C"} I:
                      {hand.fingerStates.index === "OPEN" ? "O" : "C"} M:
                      {hand.fingerStates.middle === "OPEN" ? "O" : "C"} R:
                      {hand.fingerStates.ring === "OPEN" ? "O" : "C"} P:
                      {hand.fingerStates.pinky === "OPEN" ? "O" : "C"}
                    </span>
                    <span>({hand.fingerStates.openCount} Open)</span>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
