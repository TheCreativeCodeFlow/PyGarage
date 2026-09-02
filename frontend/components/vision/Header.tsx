"use client";

import React, { useEffect, useState } from "react";
import { Activity, Radio, Sparkles, Wifi, WifiOff } from "lucide-react";
import { ConnectionStatus, TrackingMode } from "@/types/vision";

interface HeaderProps {
  status: ConnectionStatus;
  mode: TrackingMode;
  isSimulating: boolean;
  onToggleSimulate: () => void;
  onReconnect: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  status,
  mode,
  isSimulating,
  onToggleSimulate,
  onReconnect,
}) => {
  const [timeStr, setTimeStr] = useState<string>("");

  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      setTimeStr(now.toLocaleTimeString("en-US", { hour12: false }));
    };
    updateTime();
    const timer = setInterval(updateTime, 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <header className="h-14 border-b border-lab-border bg-lab-surface/80 backdrop-blur-md px-4 lg:px-6 flex items-center justify-between z-30 select-none">
      {/* Brand & Laboratory Identity */}
      <div className="flex items-center gap-3">
        <div className="flex items-center justify-center w-8 h-8 rounded border border-lab-cyan/30 bg-lab-cyan/10 text-lab-cyan font-mono font-bold text-sm shadow-[0_0_10px_rgba(0,240,255,0.2)]">
          PG
        </div>
        <div className="flex flex-col">
          <div className="flex items-center gap-2">
            <span className="font-bold tracking-wider text-sm text-foreground">
              PyGarage
            </span>
            <span className="text-lab-darkMuted text-xs font-mono">/</span>
            <span className="font-mono text-xs font-semibold text-lab-cyan tracking-wider">
              VISION LAB
            </span>
            <span className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-lab-border/60 text-lab-muted border border-lab-border">
              v1.2.0
            </span>
          </div>
          <span className="text-[10px] font-mono text-lab-muted">
            REAL-TIME MULTI-ENTITY COMPUTER VISION
          </span>
        </div>
      </div>

      {/* Middle Status / Mode Badges */}
      <div className="hidden md:flex items-center gap-3 font-mono text-xs">
        {/* Active Mode Pill */}
        <div className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-lab-panel border border-lab-border text-foreground">
          <Activity className="w-3.5 h-3.5 text-lab-mint" />
          <span className="text-lab-muted">MODE:</span>
          <span className="text-lab-mint font-semibold">{mode}</span>
        </div>

        {/* Transient Session Badge */}
        <div className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-lab-panel border border-lab-border text-foreground">
          <span className="w-2 h-2 rounded-full bg-lab-mint animate-pulse" />
          <span className="text-lab-muted">STORAGE:</span>
          <span className="text-lab-mint font-semibold">IN-MEMORY ONLY</span>
        </div>
      </div>

      {/* Right Controls & Connection Status */}
      <div className="flex items-center gap-3">
        {/* Standby Simulation Toggle */}
        <button
          onClick={onToggleSimulate}
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-mono transition-all border ${
            isSimulating
              ? "bg-lab-cyan/15 border-lab-cyan text-lab-cyan shadow-[0_0_10px_rgba(0,240,255,0.2)]"
              : "bg-lab-panel border-lab-border text-lab-muted hover:border-lab-borderBright hover:text-foreground"
          }`}
          title="Toggle Standby Vision Simulation for UI inspection"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>{isSimulating ? "SIMULATION: ON" : "SIMULATION: STANDBY"}</span>
        </button>

        {/* Backend Connection Indicator */}
        <div
          onClick={status === "DISCONNECTED" ? onReconnect : undefined}
          className={`flex items-center gap-2 px-3 py-1 rounded text-xs font-mono border cursor-pointer select-none transition-colors ${
            status === "CONNECTED"
              ? "bg-lab-mint/10 border-lab-mint/40 text-lab-mint"
              : status === "CONNECTING"
              ? "bg-lab-amber/10 border-lab-amber/40 text-lab-amber animate-pulse"
              : "bg-lab-panel border-lab-border text-lab-muted hover:border-red-500/40"
          }`}
          title={
            status === "CONNECTED"
              ? "Backend stream connected"
              : "Click to attempt backend reconnection"
          }
        >
          {status === "CONNECTED" ? (
            <Wifi className="w-3.5 h-3.5" />
          ) : (
            <WifiOff className="w-3.5 h-3.5" />
          )}
          <span className="font-semibold">
            {status === "CONNECTED"
              ? "CONNECTED"
              : status === "CONNECTING"
              ? "CONNECTING..."
              : "BACKEND DISCONNECTED"}
          </span>
        </div>

        {/* Local Clock */}
        <div className="hidden lg:block font-mono text-xs text-lab-muted px-2 py-1 bg-lab-panel rounded border border-lab-border">
          {timeStr || "--:--:--"}
        </div>
      </div>
    </header>
  );
};
