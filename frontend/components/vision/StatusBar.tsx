"use client";

import React from "react";
import { Cpu, ShieldCheck, Wifi } from "lucide-react";
import { ConnectionStatus } from "@/types/vision";

interface StatusBarProps {
  status: ConnectionStatus;
  endpointUrl: string;
  fps: number;
}

export const StatusBar: React.FC<StatusBarProps> = ({
  status,
  endpointUrl,
  fps,
}) => {
  return (
    <footer className="h-8 border-t border-lab-border bg-lab-panel px-4 flex items-center justify-between text-[11px] font-mono select-none text-lab-muted">
      {/* Left: Backend Endpoint URL */}
      <div className="flex items-center gap-2">
        <Wifi className="w-3 h-3 text-lab-cyan" />
        <span className="text-lab-darkMuted">BACKEND ENDPOINT:</span>
        <span className="text-foreground">{endpointUrl}</span>
      </div>

      {/* Middle: Performance */}
      <div className="hidden sm:flex items-center gap-4">
        <div className="flex items-center gap-1.5">
          <Cpu className="w-3 h-3 text-lab-mint" />
          <span className="text-lab-darkMuted">THROUGHPUT:</span>
          <span className="text-lab-mint font-semibold">{fps.toFixed(1)} FPS</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="text-lab-darkMuted">LATENCY:</span>
          <span className="text-foreground font-semibold">&lt; 1.5ms</span>
        </div>
      </div>

      {/* Right: Security & Privacy Notice */}
      <div className="flex items-center gap-1.5 text-lab-mint">
        <ShieldCheck className="w-3.5 h-3.5" />
        <span className="font-semibold">TRANSIENT IN-MEMORY ONLY • ZERO PERSISTENCE</span>
      </div>
    </footer>
  );
};
