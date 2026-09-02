/**
 * Strongly-typed data models for PyGarage Computer Vision Laboratory.
 */

export type FingerState = "OPEN" | "CLOSED";

export interface FingerStates {
  thumb: FingerState;
  index: FingerState;
  middle: FingerState;
  ring: FingerState;
  pinky: FingerState;
  openCount: number;
}

export type GestureType =
  | "OPEN_PALM"
  | "FIST"
  | "POINT"
  | "PEACE"
  | "THREE_FINGERS"
  | "THUMBS_UP"
  | "THUMBS_DOWN"
  | "PINCH"
  | "NONE";

export type TrackingMode = "Face + Hands" | "Face Only" | "Hands Only";

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Face {
  id: number;
  boundingBox: BoundingBox;
  confidence: number;
  totalLandmarks: number;
}

export interface Hand {
  id: number;
  handedness: "Left" | "Right" | "Unknown";
  confidence: number;
  boundingBox: BoundingBox;
  fingerStates?: FingerStates;
  gesture?: GestureType;
}

export interface TrackingState {
  mode: TrackingMode;
  faces: Face[];
  hands: Hand[];
  fps: number;
  resolution: {
    width: number;
    height: number;
  };
  timestamp: number;
}

export type EventCategory =
  | "SYSTEM"
  | "FACE"
  | "HAND"
  | "FINGER"
  | "GESTURE"
  | "PERFORMANCE"
  | "TRACKING";

export type EventSeverity = "INFO" | "WARNING" | "ERROR";

export interface TelemetryEvent {
  id: string;
  timestamp: string; // HH:MM:SS
  category: EventCategory;
  message: string;
  severity: EventSeverity;
}

export interface ControlSettings {
  mode: TrackingMode;
  faceTracking: boolean;
  handTracking: boolean;
  gestureRecognition: boolean;
  faceMesh: boolean;
  handBones: boolean;
  boundingBoxes: boolean;
  telemetryLog: boolean;
  hudOverlay: boolean;
}

export type ConnectionStatus = "DISCONNECTED" | "CONNECTING" | "CONNECTED" | "STANDBY";

export interface ControlCommand {
  action:
    | "SET_MODE"
    | "TOGGLE_FACE_MESH"
    | "TOGGLE_HAND_BONES"
    | "TOGGLE_BOUNDING_BOXES"
    | "TOGGLE_GESTURES"
    | "TOGGLE_LOG"
    | "RESET";
  payload?: any;
}
