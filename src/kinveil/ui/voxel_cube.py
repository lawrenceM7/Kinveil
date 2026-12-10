"""Shaded, audio-reactive voxels with a slow rotation around the vertical axis."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_EDGE = 8
_LAYER = (_EDGE - 1) / 2
_ELEVATION = 0.48
_TURN_SECONDS = 52.0
_LEVELS = 24


@dataclass(frozen=True)
class _Stamp:
    color: np.ndarray
    opaque: np.ndarray
    fringe: tuple[np.ndarray, np.ndarray]
    base_weight: np.ndarray


class VoxelCube:
    """Draw a dense amber cube whose surface responds to the playback envelope."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._pitch = size * 0.060
        radius = math.ceil(self._pitch * 0.8) + 2
        size_in_pixels = radius * 2 + 1
        samples = (np.arange(2 * size_in_pixels, dtype=np.float32) + 0.5) / 2
        yy, xx = np.meshgrid(samples, samples, indexing="ij")
        self._stamp_points = (np.stack((xx, yy), axis=-1) - radius - 0.5) / self._pitch
        grid = np.indices((_EDGE, _EDGE, _EDGE)).reshape(3, -1).T - _LAYER
        boundary = np.abs(grid) == _LAYER
        shell = boundary.any(axis=1)
        self._centers = grid[shell]
        self._normals = (np.sign(grid) * boundary)[shell]
        self._normals /= np.linalg.norm(self._normals, axis=1, keepdims=True)
        self._screen_origin = size * np.array([0.5, 0.455])
        self._started_at: float | None = None
        self._variation = 0.055 + 0.045 * np.sin(self._centers @ [2.4, 1.6, 3.1])
        self._axes = np.arange(12) % 3
        self._surface_layers = np.repeat([_LAYER, -_LAYER], 6)
        self._phases = np.arange(12) * 2.39996
        self._widths = np.tile([1.05, 1.18, 1.29, 1.42, 0.97, 1.16], 2)
        low_size = max(1, size // 4)
        y, x = np.mgrid[:low_size, :low_size] / low_size
        self._reflection = np.exp(-((x - 0.5) / 0.24)**2 - ((y - 0.86) / 0.045)**2)

    def _pulses(self, now: float) -> np.ndarray:
        """Blend moving, differently sized clusters across all six faces."""
        phase = self._phases
        locations = np.column_stack(
            (
                2.65 * np.sin(now * 2.28 + phase),
                2.70 * np.sin(now * 1.51 + phase * 1.6),
                2.60 * np.sin(now * 2.93 + phase * 0.7),
            )
        )
        locations[np.arange(phase.size), self._axes] = self._surface_layers
        strength = 0.54 + 0.46 * np.sin(now * (4.6 + 0.89 * self._axes) + phase)
        offsets = self._centers[:, None, :] - locations
        distances = np.sum(offsets**2, axis=-1)
        patches = strength * np.exp(-0.5 * distances / self._widths**2)
        return 1.0 - np.prod(1.0 - patches, axis=1)

    def draw(self, cv2: object, panel: np.ndarray, now: float, energy: float) -> None:
        if self._started_at is None:
            self._started_at = now
        projection, view = self._view_at(now - self._started_at)
        idle = self._pulses(now * 0.33)
        drive = energy**0.52
        voice = self._pulses(now) * drive if energy else 0.0
        pulse = 0.25 * idle * (1 - drive) + voice
        lift = 0.36 * idle**1.25 * (1 - drive) + 1.40 * voice**1.30
        centers = self._centers + self._normals * lift[:, None]
        positions = np.rint(centers @ projection.T * self._pitch + self._screen_origin).astype(int)
        levels = np.rint((_LEVELS - 1) * np.clip(pulse + self._variation, 0.0, 1.0)).astype(int)
        order = np.argsort(centers @ view, kind="stable")
        material = self._project_material(cv2, projection, view)
        stamps = {
            level: self._make_stamp(cv2, material, level / (_LEVELS - 1))
            for level in np.unique(levels)
        }

        for index in order:
            x, y = positions[index]
            stamp = stamps[levels[index]]
            radius = stamp.color.shape[0] // 2
            left, top = x - radius, y - radius
            right, bottom = left + stamp.color.shape[1], top + stamp.color.shape[0]
            # Sprites near the edges have transparent padding. Clip that padding
            # so drawing also works when a caller supplies a very small panel.
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(self._size, right), min(self._size, bottom)
            if x0 < x1 and y0 < y1:
                crop = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
                cv2.copyTo(stamp.color[crop], stamp.opaque[crop], panel[y0:y1, x0:x1])
                rows, cols = stamp.fringe
                y_pixels, x_pixels = rows + top, cols + left
                weight = stamp.base_weight
                if (x0, y0, x1, y1) != (left, top, right, bottom):
                    inside = (
                        (x_pixels >= x0) & (x_pixels < x1) & (y_pixels >= y0) & (y_pixels < y1)
                    )
                    rows, cols = rows[inside], cols[inside]
                    y_pixels, x_pixels = y_pixels[inside], x_pixels[inside]
                    weight = weight[inside]
                below = panel[y_pixels, x_pixels].astype(np.uint16)
                panel[y_pixels, x_pixels] = (
                    stamp.color[rows, cols] + (below * weight + 127) // 255
                )

        self._add_bloom(cv2, panel, energy)

    @staticmethod
    def _view_at(elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        yaw = math.pi / 4 + math.tau * elapsed / _TURN_SECONDS
        sine, cosine = math.sin(yaw), math.cos(yaw)
        height, horizon = math.sin(_ELEVATION), math.cos(_ELEVATION)
        projection = np.array(
            [[cosine, 0.0, -sine], [sine * height, -horizon, cosine * height]], dtype=np.float32
        )
        depth = np.array([sine * horizon, height, cosine * horizon], dtype=np.float32)
        return projection, depth

    def _project_material(
        self, cv2: object, projection: np.ndarray, view: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project the visible sides once for every voxel in the frame."""
        points = self._stamp_points
        base = np.zeros((*points.shape[:2], 3), dtype=np.float32)
        glow = np.zeros_like(base)
        coverage = np.zeros(points.shape[:2], dtype=np.float32)

        for axis in range(3):
            if abs(view[axis]) < 0.0001:
                continue
            tangent = [other for other in range(3) if other != axis]
            side = projection[:, axis] * np.sign(view[axis])
            facing = 0.84 - 0.19 * side[0] if axis != 1 else 1.13
            origin = 0.5 * (side - projection[:, tangent].sum(axis=1))
            transform = np.linalg.inv(projection[:, tangent])
            u, v = ((points - origin) @ transform.T).transpose(2, 0, 1)
            edge_distance = np.minimum.reduce([u, v, 1 - u, 1 - v])
            visible = edge_distance >= 0
            edge = edge_distance[visible]
            rim = np.exp(-edge * 32)
            bevel = np.exp(-edge * 9)
            gradient = (0.30 + 0.70 * v[visible]) * (0.63 + 0.37 * u[visible])
            # Amber edges transmit more light than the thicker colored interior.
            base[visible] = (
                np.array([3, 8, 26], dtype=np.float32)
                + facing * gradient[:, None] * [4, 19, 53]
                + bevel[:, None] * [2, 23, 66]
                + rim[:, None] * [7, 53, 100]
            )
            glow[visible] = (
                (0.68 + 0.32 * gradient[:, None]) * [32, 156, 226] + rim[:, None] * [25, 57, 25]
            )
            coverage[visible] = 255.0

        size = (points.shape[1] // 2, points.shape[0] // 2)
        return (
            cv2.resize(base, size, interpolation=cv2.INTER_AREA),
            cv2.resize(glow, size, interpolation=cv2.INTER_AREA),
            cv2.resize(coverage, size, interpolation=cv2.INTER_AREA),
        )

    @staticmethod
    def _make_stamp(
        cv2: object, material: tuple[np.ndarray, np.ndarray, np.ndarray], emission: float
    ) -> _Stamp:
        base, glow, coverage = material
        diameter = 2 * round((base.shape[0] // 2) * (0.894 + 0.10 * emission)) + 1
        size = (diameter, diameter)
        image = cv2.addWeighted(base, 1, glow, emission, 0)
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        alpha = np.rint(cv2.resize(coverage, size, interpolation=cv2.INTER_LINEAR)).astype(np.uint8)
        # Keep partially covered edge pixels premultiplied during compositing.
        image = np.minimum(image, alpha[..., None])
        fringe = np.nonzero((alpha > 0) & (alpha < 255))
        return _Stamp(
            image.astype(np.uint8),
            (alpha == 255).astype(np.uint8),
            fringe,
            (255 - alpha[fringe]).astype(np.uint16)[:, None],
        )

    def _add_bloom(self, cv2: object, panel: np.ndarray, energy: float) -> None:
        size = self._reflection.shape[0]
        lighting = cv2.resize(panel, (size, size), interpolation=cv2.INTER_AREA)
        red, warm = lighting[..., 2], lighting[..., 1]
        light = np.maximum(red.astype(np.float32) - 50.0, 0.0) * 0.24 + warm * 0.44
        near = cv2.GaussianBlur(light, (0, 0), max(0.7, size * 0.014))
        far = cv2.GaussianBlur(light, (0, 0), max(0.8, size * 0.043))
        amber = near * 0.78 + far * 0.65 + self._reflection * (26 + 48 * energy)
        cast = np.stack([amber * 0.045, amber * 0.37, amber], axis=-1)
        cast = cv2.resize(np.clip(cast, 0, 255).astype(np.uint8), (self._size, self._size))
        cv2.add(panel, cast, dst=panel)
