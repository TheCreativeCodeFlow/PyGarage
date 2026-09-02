"use client";

import React, { useEffect, useRef, useState } from "react";
import { Header } from "@/components/vision/Header";
import { StatusBar } from "@/components/vision/StatusBar";
import { TelemetryPanel } from "@/components/vision/TelemetryPanel";
import { TrackingControls } from "@/components/vision/TrackingControls";
import { VisionViewport } from "@/components/vision/VisionViewport";
import { backendClient } from "@/lib/backend/client";
import { MockVisionProvider } from "@/lib/mock/mockProvider";
import {
  ConnectionStatus,
  ControlSettings,
  TelemetryEvent,
  TrackingState,
} from "@/types/vision";

export default function VisionLabPage() {
  // Connection and Simulation State
  const [status, setStatus] = useState<ConnectionStatus>("DISCONNECTED");
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const mockProviderRef = useRef<MockVisionProvider>(new MockVisionProvider());
  const stopSimulationRef = useRef<(() => void) | null>(null);

  // Tracking State
  const [trackingState, setTrackingState] = useState<TrackingState>({
    mode: "Face + Hands",
    faces: [],
    hands: [],
    fps: 0,
    resolution: { width: 1280, height: 720 },
    timestamp: Date.now(),
  });

  // Telemetry Events List (Bounded In-Memory Buffer)
  const [events, setEvents] = useState<TelemetryEvent[]>([]);

  // Control Settings
  const [settings, setSettings] = useState<ControlSettings>({
    mode: "Face + Hands",
    faceTracking: true,
    handTracking: true,
    gestureRecognition: true,
    faceMesh: false,
    handBones: true,
    boundingBoxes: true,
    telemetryLog: true,
    hudOverlay: true,
  });

  // Connect to Real Backend Client on Mount
  useEffect(() => {
    const unsubStatus = backendClient.onStatus((newStatus) => {
      setStatus(newStatus);
      if (newStatus === "CONNECTED") {
        // If real backend connects, turn off simulation
        if (stopSimulationRef.current) {
          stopSimulationRef.current();
          stopSimulationRef.current = null;
        }
        setIsSimulating(false);
      }
    });

    const unsubTracking = backendClient.onTracking((newState) => {
      setTrackingState(newState);
    });

    const unsubTelemetry = backendClient.onTelemetry((newEvent) => {
      setEvents((prev) => {
        const next = [...prev, newEvent];
        return next.length > 100 ? next.slice(next.length - 100) : next;
      });
    });

    // Attempt initial connection to backend
    backendClient.connect();

    return () => {
      unsubStatus();
      unsubTracking();
      unsubTelemetry();
      backendClient.disconnect();
    };
  }, []);

  // Handle Simulation Mode Toggle
  const toggleSimulation = () => {
    if (isSimulating) {
      if (stopSimulationRef.current) {
        stopSimulationRef.current();
        stopSimulationRef.current = null;
      }
      setIsSimulating(false);
      setTrackingState((prev) => ({ ...prev, faces: [], hands: [], fps: 0 }));
    } else {
      setIsSimulating(true);
      const stop = mockProviderRef.current.start(
        (mockState) => setTrackingState(mockState),
        (mockEvent) => {
          setEvents((prev) => {
            const next = [...prev, mockEvent];
            return next.length > 100 ? next.slice(next.length - 100) : next;
          });
        }
      );
      stopSimulationRef.current = stop;
    }
  };

  // Handle Settings Update
  const updateSettings = (newSettings: Partial<ControlSettings>) => {
    setSettings((prev) => {
      const updated = { ...prev, ...newSettings };
      // Forward command to backend client
      if (newSettings.mode !== undefined) {
        backendClient.sendCommand({ action: "SET_MODE", payload: newSettings.mode });
      }
      if (newSettings.faceMesh !== undefined) {
        backendClient.sendCommand({ action: "TOGGLE_FACE_MESH" });
      }
      if (newSettings.handBones !== undefined) {
        backendClient.sendCommand({ action: "TOGGLE_HAND_BONES" });
      }
      if (newSettings.boundingBoxes !== undefined) {
        backendClient.sendCommand({ action: "TOGGLE_BOUNDING_BOXES" });
      }
      if (newSettings.gestureRecognition !== undefined) {
        backendClient.sendCommand({ action: "TOGGLE_GESTURES" });
      }
      return updated;
    });
  };

  // Handle Clear Log
  const handleClearEvents = () => {
    setEvents([
      {
        id: Math.random().toString(36).substring(2, 9),
        timestamp: new Date().toLocaleTimeString("en-US", { hour12: false }),
        category: "SYSTEM",
        message: "Log buffer cleared by user",
        severity: "INFO",
      },
    ]);
  };

  // Handle Reset Pipeline
  const handleReset = () => {
    backendClient.sendCommand({ action: "RESET" });
    setEvents((prev) => [
      ...prev,
      {
        id: Math.random().toString(36).substring(2, 9),
        timestamp: new Date().toLocaleTimeString("en-US", { hour12: false }),
        category: "TRACKING",
        message: "Vision pipeline re-initialized",
        severity: "INFO",
      },
    ]);
  };

  return (
    <div className="flex flex-col h-screen w-screen overflow-hidden bg-background text-foreground">
      {/* Top Header */}
      <Header
        status={status}
        mode={settings.mode}
        isSimulating={isSimulating}
        onToggleSimulate={toggleSimulation}
        onReconnect={() => backendClient.connect()}
      />

      {/* Main Laboratory Workspace */}
      <main className="flex-1 p-3 md:p-4 overflow-hidden flex flex-col gap-3 min-h-0">
        {/* Top Section: Viewport + Telemetry Panel (Responsive side-by-side / stacked) */}
        <div className="flex-1 flex flex-col lg:flex-row gap-3 min-h-0 overflow-hidden">
          {/* Left / Center Viewport */}
          <VisionViewport
            state={trackingState}
            status={status}
            settings={settings}
            streamUrl={backendClient.getStreamUrl()}
            isSimulating={isSimulating}
            onToggleSimulate={toggleSimulation}
          />

          {/* Right Telemetry Console */}
          {settings.telemetryLog && (
            <TelemetryPanel
              events={events}
              state={trackingState}
              onClearEvents={handleClearEvents}
            />
          )}
        </div>

        {/* Bottom Section: Hardware Tracking Controls */}
        <TrackingControls
          settings={settings}
          onUpdateSettings={updateSettings}
          onReset={handleReset}
        />
      </main>

      {/* Bottom Status & Security Bar */}
      <StatusBar
        status={status}
        endpointUrl={backendClient.getEndpointUrl()}
        fps={trackingState.fps}
      />
    </div>
  );
}
