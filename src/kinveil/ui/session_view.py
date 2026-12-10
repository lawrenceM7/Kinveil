from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np

from .voxel_cube import VoxelCube

if TYPE_CHECKING:
    from kinveil.audio.stt import Transcript
    from kinveil.audio.voice.active_speaker import ActiveSpeakerResult
    from kinveil.vision.face import TrackSnapshot


class AssistantAudioMeter:
    """Thread-safe render-audio envelope used by the assistant visualization."""

    def __init__(self, *, clock: Callable[[], float] = monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._level = 0.0
        self._updated_at = float("-inf")

    def observe(self, samples: np.ndarray, sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float32))))
        target = float(np.clip((rms - 0.004) / 0.14, 0.0, 1.0))
        target = math.sqrt(target)
        now = self._clock()
        with self._lock:
            attack = 0.72 if target >= self._level else 0.25
            self._level += (target - self._level) * attack
            self._updated_at = now

    def level(self) -> float:
        now = self._clock()
        with self._lock:
            elapsed = max(0.0, now - self._updated_at)
            return float(np.clip(self._level * math.exp(-elapsed / 0.18), 0.0, 1.0))


@dataclass(frozen=True)
class SessionViewLayout:
    canvas_width: int = 1180
    canvas_height: int = 650
    panel_size: int = 500
    panel_gap: int = 12
    corner_radius: int = 20

    def __post_init__(self) -> None:
        if min(self.canvas_width, self.canvas_height, self.panel_size) <= 0:
            raise ValueError("view dimensions must be positive")
        if self.panel_gap < 0 or self.corner_radius < 0:
            raise ValueError("gap and corner radius cannot be negative")
        if self.panel_size * 2 + self.panel_gap > self.canvas_width:
            raise ValueError("two panels do not fit within the canvas")
        if self.panel_size > self.canvas_height:
            raise ValueError("panel does not fit within the canvas")

    @property
    def left_origin(self) -> tuple[int, int]:
        width = self.panel_size * 2 + self.panel_gap
        return ((self.canvas_width - width) // 2, (self.canvas_height - self.panel_size) // 2)

    @property
    def right_origin(self) -> tuple[int, int]:
        left, top = self.left_origin
        return (left + self.panel_size + self.panel_gap, top)


class KinveilSessionView:
    """Draw the live camera and the rotating, audio-reactive voxel assistant."""

    def __init__(self, layout: SessionViewLayout | None = None, *, pixel_scale: int = 1) -> None:
        logical = layout or SessionViewLayout()
        self.window_size = (logical.canvas_width, logical.canvas_height)
        self.pixel_scale = pixel_scale
        self.layout = SessionViewLayout(
            canvas_width=logical.canvas_width * pixel_scale,
            canvas_height=logical.canvas_height * pixel_scale,
            panel_size=logical.panel_size * pixel_scale,
            panel_gap=logical.panel_gap * pixel_scale,
            corner_radius=logical.corner_radius * pixel_scale,
        )
        self._cube = VoxelCube(self.layout.panel_size)
        self._canvas_template = self._make_canvas_background()
        self._assistant_template = self._make_assistant_background()
        shading = self._make_vignette(self.layout.panel_size)
        self._vignette = np.repeat(shading[..., None], 3, axis=2)
        self._panel_mask: np.ndarray | None = None

    def render(
        self,
        cv2: object,
        camera_frame: np.ndarray,
        faces: tuple[TrackSnapshot, ...],
        active: tuple[tuple[ActiveSpeakerResult, Transcript | None], ...],
        *,
        pending_enrollment: TrackSnapshot | None = None,
        status_message: str = "",
        show_transcripts: bool = True,
        assistant_speaking: bool = False,
        assistant_audio_level: float = 0.0,
        now: float | None = None,
    ) -> np.ndarray:
        timestamp = monotonic() if now is None else now
        canvas = self._canvas_background()
        left = self._camera_panel(cv2, camera_frame, faces, active)
        right = self._assistant_panel(
            cv2,
            timestamp,
            assistant_speaking,
            float(np.clip(assistant_audio_level, 0.0, 1.0)),
        )
        self._paste_panel(cv2, canvas, left, self.layout.left_origin)
        self._paste_panel(cv2, canvas, right, self.layout.right_origin)
        self._draw_panel_border(cv2, canvas, self.layout.left_origin, active=bool(active))
        self._draw_panel_border(
            cv2,
            canvas,
            self.layout.right_origin,
            active=assistant_speaking,
        )
        self._draw_footer(
            cv2,
            canvas,
            active,
            pending_enrollment,
            status_message,
            show_transcripts,
            assistant_speaking,
        )
        return canvas

    def _canvas_background(self) -> np.ndarray:
        return self._canvas_template.copy()

    def _make_canvas_background(self) -> np.ndarray:
        height = self.layout.canvas_height
        width = self.layout.canvas_width
        yy, xx = np.mgrid[0:height, 0:width]
        center_x = width * 0.5
        center_y = height * 0.48
        radius = np.sqrt(((xx - center_x) / width) ** 2 + ((yy - center_y) / height) ** 2)
        glow = np.clip(1.0 - radius * 2.1, 0.0, 1.0)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[..., 0] = (9 + glow * 4).astype(np.uint8)
        canvas[..., 1] = (9 + glow * 3).astype(np.uint8)
        canvas[..., 2] = (11 + glow * 5).astype(np.uint8)
        return canvas

    def _make_assistant_background(self) -> np.ndarray:
        size = self.layout.panel_size
        yy, xx = np.mgrid[0:size, 0:size]
        distance = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / size
        radial = np.clip(1.0 - distance * 2.2, 0.0, 1.0)
        panel = np.zeros((size, size, 3), dtype=np.uint8)
        panel[..., 0] = (7 + radial * 4).astype(np.uint8)
        panel[..., 1] = (6 + radial * 9).astype(np.uint8)
        panel[..., 2] = (8 + radial * 18).astype(np.uint8)
        return panel

    def _camera_panel(
        self,
        cv2: object,
        frame: np.ndarray,
        faces: tuple[TrackSnapshot, ...],
        active: tuple[tuple[ActiveSpeakerResult, Transcript | None], ...],
    ) -> np.ndarray:
        size = self.layout.panel_size
        source_height, source_width = frame.shape[:2]
        side = min(source_height, source_width)
        focus_x = source_width / 2
        focus_y = source_height / 2
        if faces:
            focus_x = float(np.mean([(face.box.left + face.box.right) / 2 for face in faces]))
            focus_y = float(np.mean([(face.box.top + face.box.bottom) / 2 for face in faces]))
        crop_left = int(np.clip(round(focus_x - side / 2), 0, source_width - side))
        crop_top = int(np.clip(round(focus_y - side / 2), 0, source_height - side))
        crop = frame[crop_top : crop_top + side, crop_left : crop_left + side]
        interpolation = cv2.INTER_AREA if side >= size else cv2.INTER_LINEAR
        panel = cv2.resize(crop, (size, size), interpolation=interpolation)
        panel = cv2.convertScaleAbs(panel, alpha=0.92, beta=-4)
        scale = size / side
        active_ids = {result.face_track_id for result, _ in active}
        for face in faces:
            left = round((face.box.left - crop_left) * scale)
            top = round((face.box.top - crop_top) * scale)
            right = round((face.box.right - crop_left) * scale)
            bottom = round((face.box.bottom - crop_top) * scale)
            if right <= 0 or bottom <= 0 or left >= size or top >= size:
                continue
            left = int(np.clip(left, 0, size - 1))
            right = int(np.clip(right, 0, size - 1))
            top = int(np.clip(top, 0, size - 1))
            bottom = int(np.clip(bottom, 0, size - 1))
            speaking = face.track_id in active_ids
            color = (82, 229, 114) if speaking else (52, 151, 255)
            unit = self.pixel_scale
            cv2.rectangle(panel, (left, top), (right, bottom), color, 2 * unit, cv2.LINE_AA)
            self._label_chip(cv2, panel, face.label, (left, max(28 * unit, top - 7 * unit)), color)
        unit = self.pixel_scale
        cv2.circle(panel, (20 * unit, 20 * unit), 6 * unit, (66, 225, 91), -1, cv2.LINE_AA)
        cv2.putText(
            panel,
            "CAMERA",
            (34 * unit, 25 * unit),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38 * unit,
            (218, 224, 220),
            unit,
            cv2.LINE_AA,
        )
        cv2.multiply(panel, self._vignette, dst=panel, scale=1 / 255, dtype=cv2.CV_8U)
        return panel

    def _assistant_panel(
        self,
        cv2: object,
        now: float,
        speaking: bool,
        audio_level: float,
    ) -> np.ndarray:
        panel = self._assistant_template.copy()
        energy = audio_level if speaking else 0.0
        self._cube.draw(cv2, panel, now, energy)
        self._draw_assistant_status(cv2, panel, speaking, energy)
        cv2.multiply(panel, self._vignette, dst=panel, scale=1 / 255, dtype=cv2.CV_8U)
        return panel

    def _paste_panel(
        self,
        cv2: object,
        canvas: np.ndarray,
        panel: np.ndarray,
        origin: tuple[int, int],
    ) -> None:
        x, y = origin
        size = self.layout.panel_size
        if self._panel_mask is None:
            self._panel_mask = np.zeros((size, size), dtype=np.uint8)
            self._fill_rounded_rectangle(
                cv2,
                self._panel_mask,
                (0, 0),
                (size - 1, size - 1),
                self.layout.corner_radius,
                255,
            )
        target = canvas[y : y + size, x : x + size]
        cv2.copyTo(panel, self._panel_mask, target)

    def _draw_panel_border(
        self,
        cv2: object,
        canvas: np.ndarray,
        origin: tuple[int, int],
        *,
        active: bool,
    ) -> None:
        x, y = origin
        size = self.layout.panel_size
        color = (25, 122, 238) if active else (39, 52, 67)
        self._stroke_rounded_rectangle(
            cv2,
            canvas,
            (x, y),
            (x + size - 1, y + size - 1),
            self.layout.corner_radius,
            color,
        )

    def _draw_footer(
        self,
        cv2: object,
        canvas: np.ndarray,
        active: tuple[tuple[ActiveSpeakerResult, Transcript | None], ...],
        pending_enrollment: TrackSnapshot | None,
        status_message: str,
        show_transcripts: bool,
        assistant_speaking: bool,
    ) -> None:
        _, panel_top = self.layout.left_origin
        unit = self.pixel_scale
        baseline = panel_top + self.layout.panel_size + 32 * unit
        if pending_enrollment is not None:
            text = f"Save {pending_enrollment.label} for future visits?  Y / N"
            color = (72, 194, 255)
        elif status_message:
            text = status_message
            color = (72, 194, 255)
        elif active:
            values = []
            for result, transcript in active:
                if show_transcripts and transcript is not None and transcript.text:
                    values.append(f"{result.label}: {transcript.text}")
                else:
                    values.append(result.label)
            text = "   |   ".join(values)
            color = (226, 229, 232)
        elif assistant_speaking:
            text = "Kinveil is speaking"
            color = (50, 151, 255)
        else:
            text = "Listening"
            color = (148, 154, 160)
        text = self._truncate(text, 108)
        cv2.putText(
            canvas,
            text,
            (self.layout.left_origin[0], baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5 * unit,
            color,
            unit,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Q / ESC",
            (self.layout.right_origin[0] + self.layout.panel_size - 58 * unit, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35 * unit,
            (86, 91, 96),
            unit,
            cv2.LINE_AA,
        )

    def _draw_assistant_status(
        self,
        cv2: object,
        panel: np.ndarray,
        speaking: bool,
        energy: float,
    ) -> None:
        color = (28, int(118 + energy * 60), 245) if speaking else (32, 91, 150)
        unit = self.pixel_scale
        cv2.circle(panel, (20 * unit, 20 * unit), 6 * unit, color, -1, cv2.LINE_AA)
        cv2.putText(
            panel,
            "KINVEIL",
            (34 * unit, 25 * unit),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38 * unit,
            (216, 220, 226),
            unit,
            cv2.LINE_AA,
        )

    def _label_chip(
        self,
        cv2: object,
        panel: np.ndarray,
        label: str,
        position: tuple[int, int],
        color: tuple[int, int, int],
    ) -> None:
        unit = self.pixel_scale
        text = self._truncate(label, 26)
        (width, height), _baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.42 * unit, unit
        )
        x, y = position
        x = int(np.clip(x, 2 * unit, max(2 * unit, panel.shape[1] - width - 10 * unit)))
        cv2.rectangle(
            panel, (x, y - height - 7 * unit), (x + width + 8 * unit, y + 3 * unit), (8, 11, 13), -1
        )
        cv2.putText(
            panel,
            text,
            (x + 4 * unit, y - 2 * unit),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * unit,
            color,
            unit,
            cv2.LINE_AA,
        )

    @staticmethod
    def _make_vignette(size: int) -> np.ndarray:
        yy, xx = np.mgrid[0:size, 0:size]
        dx = (xx - size / 2) / (size / 2)
        dy = (yy - size / 2) / (size / 2)
        values = np.clip(1.08 - 0.22 * (dx * dx + dy * dy), 0.72, 1.0)
        return np.rint(values * 255).astype(np.uint8)

    @staticmethod
    def _fill_rounded_rectangle(
        cv2: object,
        image: np.ndarray,
        top_left: tuple[int, int],
        bottom_right: tuple[int, int],
        radius: int,
        color: int | tuple[int, int, int],
    ) -> None:
        x1, y1 = top_left
        x2, y2 = bottom_right
        radius = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for center in (
            (x1 + radius, y1 + radius),
            (x2 - radius, y1 + radius),
            (x1 + radius, y2 - radius),
            (x2 - radius, y2 - radius),
        ):
            cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)

    @staticmethod
    def _stroke_rounded_rectangle(
        cv2: object,
        image: np.ndarray,
        top_left: tuple[int, int],
        bottom_right: tuple[int, int],
        radius: int,
        color: tuple[int, int, int],
    ) -> None:
        x1, y1 = top_left
        x2, y2 = bottom_right
        cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), color, 1, cv2.LINE_AA)
        cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), color, 1, cv2.LINE_AA)
        cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), color, 1, cv2.LINE_AA)
        cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), color, 1, cv2.LINE_AA)
        cv2.ellipse(image, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, 1)
        cv2.ellipse(image, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, 1)
        cv2.ellipse(image, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, 1)
        cv2.ellipse(image, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, 1)

    @staticmethod
    def _truncate(value: str, maximum: int) -> str:
        return value if len(value) <= maximum else value[: maximum - 1] + "…"
