"""Facial and hand landmark, skeleton connection, bounding box, and telemetry visualization module."""

from typing import List, Optional, Tuple, Union
import cv2
from mediapipe.tasks.python.vision import FaceLandmarksConnections, HandLandmarksConnections
import numpy as np

from .config import VisualizerConfig
from .face_tracker import FaceResult, FaceTrackingResult
from .finger_analyzer import FingerState, FingerStates
from .hand_tracker import HandResult, HandsTrackingResult
from .tracker_manager import CombinedTrackingResult


class Visualizer:
    """Renders multi-face and multi-hand landmarks, skeleton wireframes, bounding boxes, and finger states."""

    def __init__(self, config: Optional[VisualizerConfig] = None):
        self._config = config or VisualizerConfig()
        self.show_dots = self._config.initial_show_dots
        self.show_face_mesh = self._config.initial_show_face_mesh
        self.show_hand_connections = self._config.initial_show_hand_connections
        self.show_boxes = self._config.initial_show_boxes
        self.show_hud = self._config.initial_show_hud
        self.show_log_panel = getattr(self._config, "initial_show_log_panel", True)
        self.show_gestures = getattr(self._config, "initial_show_gestures", True)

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

    def toggle_bounding_boxes(self) -> bool:
        """Toggles bounding boxes and entity identifier tags."""
        self.show_boxes = not self.show_boxes
        return self.show_boxes

    def toggle_boxes(self) -> bool:
        """Alias for toggle_bounding_boxes."""
        return self.toggle_bounding_boxes()

    def toggle_gestures(self) -> bool:
        """Toggles hand gesture badge display."""
        self.show_gestures = not self.show_gestures
        return self.show_gestures

    def toggle_log_panel(self) -> bool:
        """Toggles visibility of the right-side Live Detection Log panel."""
        self.show_log_panel = not self.show_log_panel
        return self.show_log_panel

    def toggle_hud(self) -> bool:
        """Toggles HUD information overlay."""
        self.show_hud = not self.show_hud
        return self.show_hud

    def render(
        self,
        frame: np.ndarray,
        tracking_result: Union[CombinedTrackingResult, FaceTrackingResult],
        fps: float = 0.0,
        log_panel_canvas: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Renders enabled visualizations onto the given frame.

        Args:
            frame: Input BGR video frame.
            tracking_result: CombinedTrackingResult (or standalone FaceTrackingResult).
            fps: Smoothed frames-per-second metric.
            log_panel_canvas: Optional right-side log panel canvas to composite horizontally.

        Returns:
            The annotated BGR frame (or composite side-by-side frame).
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

        # -------------------------------------------------------------
        # 1. Render Multi-Face Overlays
        # -------------------------------------------------------------
        if face_res.detected and face_res.faces:
            # Face Mesh Wireframe
            if self.show_face_mesh:
                output_frame = self._draw_face_meshes(output_frame, face_res.faces)

            # Face Landmark Dots
            if self.show_dots:
                output_frame = self._draw_face_dots(output_frame, face_res.faces)

            # Face Bounding Boxes & Tracking IDs
            if self.show_boxes and self._config.show_face_boxes:
                output_frame = self._draw_face_boxes(output_frame, face_res.faces)

        # -------------------------------------------------------------
        # 2. Render Multi-Hand Overlays
        # -------------------------------------------------------------
        if hands_res.detected and hands_res.hands:
            # Hand Skeleton Bones
            if self.show_hand_connections:
                output_frame = self._draw_hand_connections(output_frame, hands_res.hands)

            # Hand Landmark Dots
            if self.show_dots:
                output_frame = self._draw_hand_dots(output_frame, hands_res.hands)

            # Hand Bounding Boxes (Optional)
            if self.show_boxes and self._config.show_hand_boxes:
                output_frame = self._draw_hand_boxes(output_frame, hands_res.hands)

            # Handedness Tags & Finger State Badges
            output_frame = self._draw_hand_labels_and_states(output_frame, hands_res.hands)

        # -------------------------------------------------------------
        # 3. Diagnostic Telemetry HUD
        # -------------------------------------------------------------
        if self.show_hud:
            output_frame = self._draw_hud(output_frame, face_res, hands_res, mode_name, fps)

        # -------------------------------------------------------------
        # 4. Composite with Right-Side Live Log Panel
        # -------------------------------------------------------------
        if self.show_log_panel and log_panel_canvas is not None:
            # Match heights if canvas height differs
            if log_panel_canvas.shape[0] != output_frame.shape[0]:
                log_panel_canvas = cv2.resize(
                    log_panel_canvas,
                    (log_panel_canvas.shape[1], output_frame.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            output_frame = np.hstack([output_frame, log_panel_canvas])

        return output_frame

    def _draw_face_meshes(self, frame: np.ndarray, faces: List[FaceResult]) -> np.ndarray:
        """Draws facial mesh lines for all detected faces."""
        mesh_color = self._config.face_mesh_color
        mesh_thickness = self._config.face_mesh_thickness

        for face in faces:
            pts = face.pixel_landmarks
            num_pts = len(pts)
            for conn in self._face_tesselation:
                if conn.start < num_pts and conn.end < num_pts:
                    pt1 = pts[conn.start]
                    pt2 = pts[conn.end]
                    cv2.line(frame, pt1, pt2, mesh_color, mesh_thickness, cv2.LINE_AA)

        return frame

    def _draw_face_dots(self, frame: np.ndarray, faces: List[FaceResult]) -> np.ndarray:
        """Draws landmark dots for all detected faces with entity-distinct colors."""
        dot_radius = self._config.face_dot_radius
        dot_thickness = self._config.face_dot_thickness
        palette = self._config.face_palette

        for face in faces:
            color = palette[(face.face_id - 1) % len(palette)] if palette else self._config.face_dot_color
            for pt in face.pixel_landmarks:
                cv2.circle(frame, pt, dot_radius, color, dot_thickness, cv2.LINE_AA)

        return frame

    def _draw_face_boxes(self, frame: np.ndarray, faces: List[FaceResult]) -> np.ndarray:
        """Draws bounding boxes and session tracking ID headers for each face."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        font_thickness = 1
        palette = self._config.face_palette

        for face in faces:
            bx, by, bw, bh = face.bounding_box
            if bw <= 0 or bh <= 0:
                continue

            color = palette[(face.face_id - 1) % len(palette)] if palette else (255, 200, 0)

            # Draw outer bounding rectangle
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, self._config.box_thickness, cv2.LINE_AA)

            # Tag text: "Face #1"
            tag_text = f"Face #{face.face_id}"
            (tw, th), baseline = cv2.getTextSize(tag_text, font, font_scale, font_thickness)

            tag_x1, tag_y1 = bx, max(0, by - th - 8)
            tag_x2, tag_y2 = bx + tw + 10, by

            if tag_x1 >= 0 and tag_y1 >= 0 and tag_x2 < w and tag_y2 < h:
                # Semi-transparent tag background
                sub = frame[tag_y1:tag_y2, tag_x1:tag_x2]
                bg = np.full(sub.shape, (25, 25, 25), dtype=np.uint8)
                cv2.addWeighted(sub, 0.3, bg, 0.7, 0, sub)
                frame[tag_y1:tag_y2, tag_x1:tag_x2] = sub
                cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x2, tag_y2), color, 1, cv2.LINE_AA)

            cv2.putText(
                frame,
                tag_text,
                (bx + 5, by - 4),
                font,
                font_scale,
                color,
                font_thickness,
                cv2.LINE_AA,
            )

        return frame

    def _draw_hand_connections(self, frame: np.ndarray, hands: List[HandResult]) -> np.ndarray:
        """Draws skeletal bone lines connecting hand landmarks for all hands."""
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

    def _draw_hand_dots(self, frame: np.ndarray, hands: List[HandResult]) -> np.ndarray:
        """Draws landmark dots on all detected hands."""
        dot_color = self._config.hand_dot_color
        dot_radius = self._config.hand_dot_radius
        dot_thickness = self._config.hand_dot_thickness

        for hand in hands:
            for pt in hand.pixel_landmarks:
                cv2.circle(frame, pt, dot_radius, dot_color, dot_thickness, cv2.LINE_AA)

        return frame

    def _draw_hand_boxes(self, frame: np.ndarray, hands: List[HandResult]) -> np.ndarray:
        """Draws optional bounding boxes around detected hands."""
        for hand in hands:
            bx, by, bw, bh = hand.bounding_box
            if bw > 0 and bh > 0:
                accent = (
                    self._config.left_hand_accent
                    if hand.handedness.lower() == "left"
                    else self._config.right_hand_accent
                )
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), accent, 1, cv2.LINE_AA)
        return frame

    def _draw_hand_labels_and_states(self, frame: np.ndarray, hands: List[HandResult]) -> np.ndarray:
        """Draws stylish Left/Right tags and finger state summaries near the wrist/palm."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        for hand in hands:
            if not hand.wrist:
                continue

            wx, wy = hand.wrist.as_pixel_tuple()
            accent = (
                self._config.left_hand_accent
                if hand.handedness.lower() == "left"
                else self._config.right_hand_accent
            )

            # Line 1: "LEFT #1 (98%)"
            title_text = f"{hand.handedness.upper()} #{hand.hand_id} ({int(hand.confidence * 100)}%)"

            # Line 2: Finger States summary "T:O I:O M:C R:C P:C (3 Open)"
            state_text = ""
            if self._config.show_finger_states and hand.finger_states is not None:
                fs: FingerStates = hand.finger_states
                state_text = f"{fs.as_short_summary()} ({fs.open_count} Open)"

            # Line 3: Recognized Gesture "Gesture: PEACE"
            gesture_text = ""
            if self.show_gestures and hand.gesture and hand.gesture != "NONE":
                gesture_display = hand.gesture.replace("_", " ")
                gesture_text = f"Gesture: {gesture_display}"

            font_scale_title = 0.46
            font_scale_states = 0.40
            font_scale_gesture = 0.42
            (tw1, th1), b1 = cv2.getTextSize(title_text, font, font_scale_title, 1)
            tw2, th2 = (0, 0)
            if state_text:
                (tw2, th2), _ = cv2.getTextSize(state_text, font, font_scale_states, 1)
            tw3, th3 = (0, 0)
            if gesture_text:
                (tw3, th3), _ = cv2.getTextSize(gesture_text, font, font_scale_gesture, 1)

            box_w = max(tw1, tw2, tw3) + 16
            extra_h = (th2 + 8 if state_text else 0) + (th3 + 8 if gesture_text else 0)
            box_h = th1 + extra_h + 12

            # Anchor box safely near wrist
            bx = max(10, min(w - box_w - 10, wx - box_w // 2))
            by = max(10, min(h - box_h - 10, wy + 25))

            # Render background pill
            sub = frame[by : by + box_h, bx : bx + box_w]
            if sub.shape[0] > 0 and sub.shape[1] > 0:
                bg = np.full(sub.shape, self._config.hand_label_bg_color, dtype=np.uint8)
                cv2.addWeighted(sub, 0.25, bg, 0.75, 0, sub)
                frame[by : by + box_h, bx : bx + box_w] = sub
                cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), accent, 1, cv2.LINE_AA)

            # Draw Title
            y_cursor = by + th1 + 4
            cv2.putText(frame, title_text, (bx + 8, y_cursor), font, font_scale_title, accent, 1, cv2.LINE_AA)

            # Draw Finger States
            if state_text:
                y_cursor += th2 + 6
                cv2.putText(frame, state_text, (bx + 8, y_cursor), font, font_scale_states, (220, 220, 220), 1, cv2.LINE_AA)

            # Draw Gesture Badge
            if gesture_text:
                y_cursor += th3 + 6
                gesture_color = getattr(self._config, "gesture_text_color", (255, 255, 100))
                cv2.putText(frame, gesture_text, (bx + 8, y_cursor), font, font_scale_gesture, gesture_color, 1, cv2.LINE_AA)

        return frame

    def _draw_hud(
        self,
        frame: np.ndarray,
        face_res: FaceTrackingResult,
        hands_res: HandsTrackingResult,
        mode_name: str,
        fps: float,
    ) -> np.ndarray:
        """Draws unified multi-entity diagnostic HUD panel."""
        h, w = frame.shape[:2]

        # Face summary string
        if face_res.detected and face_res.faces:
            face_ids = ", ".join([f"#{f.face_id}" for f in face_res.faces])
            face_str = f"{face_res.num_faces} [{face_ids}]"
        else:
            face_str = "None"

        # Hands summary string
        if hands_res.detected and hands_res.hands:
            hand_summaries = []
            for hnd in hands_res.hands:
                h_type = "L" if hnd.handedness.lower() == "left" else "R"
                g_str = f" ({hnd.gesture})" if hnd.gesture and hnd.gesture != "NONE" else ""
                open_cnt = f"{hnd.finger_states.open_count}O" if hnd.finger_states else ""
                hand_summaries.append(f"{h_type}#{hnd.hand_id} {open_cnt}{g_str}".strip())
            hands_str = f"{hands_res.num_hands} [{', '.join(hand_summaries)}]"
        else:
            hands_str = "None"

        lines = [
            f"PyGarage Multi-Vision | Mode: {mode_name} | FPS: {fps:.1f}",
            f"Faces: {face_str}",
            f"Hands: {hands_str}",
            f"Dots: {'ON' if self.show_dots else 'OFF'} | Mesh: {'ON' if self.show_face_mesh else 'OFF'} | Bones: {'ON' if self.show_hand_connections else 'OFF'} | Boxes: {'ON' if self.show_boxes else 'OFF'} | Gestures: {'ON' if self.show_gestures else 'OFF'}",
            "[T] Mode  [M] Mesh  [C] Bones  [B] Boxes  [G] Gestures  [D] Dots  [F] HUD  [R] Reset  [Q] Exit",
        ]

        # HUD Geometry
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = self._config.font_scale
        font_thickness = self._config.font_thickness
        line_spacing = int(22 * font_scale / 0.52)
        pad_x, pad_y = 12, 10
        panel_w = 560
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
