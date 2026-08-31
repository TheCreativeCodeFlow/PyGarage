"""Facial and hand landmark, skeleton connection, and telemetry visualization module."""

from typing import List, Optional, Tuple, Union
import cv2
from mediapipe.tasks.python.vision import FaceLandmarksConnections, HandLandmarksConnections
import numpy as np

from .config import VisualizerConfig
from .face_tracker import FaceTrackingResult
from .hand_tracker import HandResult, HandsTrackingResult
from .tracker_manager import CombinedTrackingResult


class Visualizer:
    """Renders face and hand landmarks, skeleton connections, and telemetry overlays."""

    def __init__(self, config: Optional[VisualizerConfig] = None):
        self._config = config or VisualizerConfig()
        self.show_dots = self._config.initial_show_dots
        self.show_face_mesh = self._config.initial_show_face_mesh
        self.show_hand_connections = self._config.initial_show_hand_connections
        self.show_hud = self._config.initial_show_hud

        # Cache topology connections for maximum rendering performance
        self._face_tesselation = list(FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION)
        self._hand_connections = list(HandLandmarksConnections.HAND_CONNECTIONS)

    @property
    def show_mesh(self) -> bool:
        """Backward compatibility property for show_face_mesh."""
        return self.show_face_mesh

    @show_mesh.setter
    def show_mesh(self, val: bool) -> None:
        self.show_face_mesh = val

    def toggle_dots(self) -> bool:
        """Toggles landmark dot visibility for both face and hands."""
        self.show_dots = not self.show_dots
        return self.show_dots

    def toggle_face_mesh(self) -> bool:
        """Toggles face mesh wireframe visibility."""
        self.show_face_mesh = not self.show_face_mesh
        return self.show_face_mesh

    def toggle_mesh(self) -> bool:
        """Alias for toggle_face_mesh."""
        return self.toggle_face_mesh()

    def toggle_hand_connections(self) -> bool:
        """Toggles hand skeleton bone connection visibility."""
        self.show_hand_connections = not self.show_hand_connections
        return self.show_hand_connections

    def toggle_hud(self) -> bool:
        """Toggles HUD information overlay."""
        self.show_hud = not self.show_hud
        return self.show_hud

    def render(
        self,
        frame: np.ndarray,
        tracking_result: Union[CombinedTrackingResult, FaceTrackingResult],
        fps: float = 0.0,
    ) -> np.ndarray:
        """Renders enabled visualizations onto the given frame.

        Args:
            frame: Input BGR video frame.
            tracking_result: CombinedTrackingResult (or standalone FaceTrackingResult).
            fps: Smoothed frames-per-second metric.

        Returns:
            The annotated BGR frame.
        """
        # Unpack result structure (support both unified and standalone)
        if isinstance(tracking_result, CombinedTrackingResult):
            face_res = tracking_result.face
            hands_res = tracking_result.hands
            mode_name = tracking_result.mode.value
        else:
            face_res = tracking_result
            hands_res = HandsTrackingResult()
            mode_name = "Face Only"

        output_frame = frame

        # 1. Render Face Mesh if enabled
        if self.show_face_mesh and face_res.detected:
            output_frame = self._draw_face_mesh(output_frame, face_res.pixel_landmarks)

        # 2. Render Face Dots if enabled
        if self.show_dots and face_res.detected:
            output_frame = self._draw_face_dots(output_frame, face_res.pixel_landmarks)

        # 3. Render Hand Skeleton Connections if enabled
        if self.show_hand_connections and hands_res.detected:
            output_frame = self._draw_hand_connections(output_frame, hands_res.hands)

        # 4. Render Hand Landmark Dots if enabled
        if self.show_dots and hands_res.detected:
            output_frame = self._draw_hand_dots(output_frame, hands_res.hands)

        # 5. Render Hand Left / Right Labels
        if hands_res.detected:
            output_frame = self._draw_hand_labels(output_frame, hands_res.hands)

        # 6. Render Diagnostic Telemetry HUD
        if self.show_hud:
            output_frame = self._draw_hud(output_frame, face_res, hands_res, mode_name, fps)

        return output_frame

    def _draw_face_mesh(
        self,
        frame: np.ndarray,
        faces_pixel_landmarks: List[List[Tuple[int, int]]],
    ) -> np.ndarray:
        """Draws facial mesh lines connecting facial landmark points."""
        mesh_color = self._config.face_mesh_color
        mesh_thickness = self._config.face_mesh_thickness

        for face_pts in faces_pixel_landmarks:
            num_pts = len(face_pts)
            for conn in self._face_tesselation:
                if conn.start < num_pts and conn.end < num_pts:
                    pt1 = face_pts[conn.start]
                    pt2 = face_pts[conn.end]
                    cv2.line(frame, pt1, pt2, mesh_color, mesh_thickness, cv2.LINE_AA)

        return frame

    def _draw_face_dots(
        self,
        frame: np.ndarray,
        faces_pixel_landmarks: List[List[Tuple[int, int]]],
    ) -> np.ndarray:
        """Draws anti-aliased circles at each facial landmark position."""
        dot_color = self._config.face_dot_color
        dot_radius = self._config.face_dot_radius
        dot_thickness = self._config.face_dot_thickness

        for face_pts in faces_pixel_landmarks:
            for pt in face_pts:
                cv2.circle(frame, pt, dot_radius, dot_color, dot_thickness, cv2.LINE_AA)

        return frame

    def _draw_hand_connections(
        self,
        frame: np.ndarray,
        hands: List[HandResult],
    ) -> np.ndarray:
        """Draws skeletal bone lines connecting hand landmarks."""
        conn_color = self._config.hand_connection_color
        conn_thickness = self._config.hand_connection_thickness

        for hand in hands:
            pts = hand.pixel_landmarks
            num_pts = len(pts)
            for conn in self._hand_connections:
                if conn.start < num_pts and conn.end < num_pts:
                    pt1 = pts[conn.start]
                    pt2 = pts[conn.end]
                    cv2.line(frame, pt1, pt2, conn_color, conn_thickness, cv2.LINE_AA)

        return frame

    def _draw_hand_dots(
        self,
        frame: np.ndarray,
        hands: List[HandResult],
    ) -> np.ndarray:
        """Draws landmark dots on detected hands."""
        dot_color = self._config.hand_dot_color
        dot_radius = self._config.hand_dot_radius
        dot_thickness = self._config.hand_dot_thickness

        for hand in hands:
            for pt in hand.pixel_landmarks:
                cv2.circle(frame, pt, dot_radius, dot_color, dot_thickness, cv2.LINE_AA)

        return frame

    def _draw_hand_labels(
        self,
        frame: np.ndarray,
        hands: List[HandResult],
    ) -> np.ndarray:
        """Draws stylish Left/Right handedness tags near the wrist of each detected hand."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1

        for hand in hands:
            if not hand.wrist:
                continue

            # Position tag slightly above or below the wrist
            wx, wy = hand.wrist.as_pixel_tuple()
            label_text = f"{hand.handedness.upper()} ({int(hand.confidence * 100)}%)"

            # Determine accent color
            accent = (
                self._config.left_hand_accent
                if hand.handedness.lower() == "left"
                else self._config.right_hand_accent
            )

            (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
            bx = max(10, min(w - tw - 20, wx - int(tw / 2)))
            by = max(th + 15, min(h - 15, wy + 35))

            # Draw label background pill
            pad_x, pad_y = 8, 5
            rect_x1, rect_y1 = bx - pad_x, by - th - pad_y
            rect_x2, rect_y2 = bx + tw + pad_x, by + baseline + pad_y

            # Ensure valid slicing
            if rect_x1 >= 0 and rect_y1 >= 0 and rect_x2 < w and rect_y2 < h:
                sub = frame[rect_y1:rect_y2, rect_x1:rect_x2]
                bg = np.full(sub.shape, self._config.hand_label_bg_color, dtype=np.uint8)
                cv2.addWeighted(sub, 0.3, bg, 0.7, 0, sub)
                frame[rect_y1:rect_y2, rect_x1:rect_x2] = sub
                # Border accent
                cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), accent, 1, cv2.LINE_AA)

            # Draw text
            cv2.putText(
                frame,
                label_text,
                (bx, by),
                font,
                font_scale,
                accent,
                font_thickness,
                cv2.LINE_AA,
            )

        return frame

    def _draw_hud(
        self,
        frame: np.ndarray,
        face_res: FaceTrackingResult,
        hands_res: HandsTrackingResult,
        mode_name: str,
        fps: float,
    ) -> np.ndarray:
        """Draws unified diagnostic HUD panel with performance and detection telemetry."""
        h, w = frame.shape[:2]

        face_str = (
            f"YES ({face_res.total_landmarks_per_face} pts)"
            if face_res.detected
            else "NO"
        )

        left_str = "YES" if hands_res.left_hand else "NO"
        right_str = "YES" if hands_res.right_hand else "NO"
        hands_str = f"{hands_res.num_hands} (Left: {left_str}, Right: {right_str})"

        lines = [
            f"Mode: {mode_name} | FPS: {fps:.1f}",
            f"Face: {face_str}",
            f"Hands: {hands_str}",
            f"Dots: {'ON' if self.show_dots else 'OFF'} | Face Mesh: {'ON' if self.show_face_mesh else 'OFF'} | Hand Bones: {'ON' if self.show_hand_connections else 'OFF'}",
            "[T] Mode  [M] Face Mesh  [C] Hand Bones  [D] Dots  [F] HUD  [R] Reset  [Q] Exit",
        ]

        # HUD Geometry
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = self._config.font_scale
        font_thickness = self._config.font_thickness
        line_spacing = int(22 * font_scale / 0.52)
        pad_x, pad_y = 12, 10
        panel_w = 475
        panel_h = pad_y * 2 + len(lines) * line_spacing

        # Ensure panel fits on frame
        panel_w = min(panel_w, w - 20)
        panel_h = min(panel_h, h - 20)

        # Draw semi-transparent panel background
        sub_img = frame[10 : 10 + panel_h, 10 : 10 + panel_w]
        bg_rect = np.full(sub_img.shape, self._config.hud_bg_color, dtype=np.uint8)
        cv2.addWeighted(
            sub_img,
            1.0 - self._config.hud_bg_alpha,
            bg_rect,
            self._config.hud_bg_alpha,
            0,
            sub_img,
        )
        frame[10 : 10 + panel_h, 10 : 10 + panel_w] = sub_img

        # Render text lines
        y_cursor = 10 + pad_y + int(14 * font_scale / 0.52)
        for i, line in enumerate(lines):
            # Shortcut hints rendered in muted color
            text_color = (
                (180, 180, 180)
                if i == len(lines) - 1
                else self._config.hud_text_color
            )
            cv2.putText(
                frame,
                line,
                (10 + pad_x, y_cursor),
                font,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )
            y_cursor += line_spacing

        return frame
