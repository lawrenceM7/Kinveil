import numpy as np
import pytest

from kinveil.ui import AssistantAudioMeter, KinveilSessionView, SessionViewLayout
from kinveil.ui.voxel_cube import VoxelCube


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_assistant_audio_meter_tracks_render_audio_and_decays() -> None:
    clock = _Clock()
    meter = AssistantAudioMeter(clock=clock)

    meter.observe(np.full(480, 0.12, dtype=np.float32), 24_000)
    active = meter.level()

    assert active > 0.5
    clock.now += 0.5
    assert meter.level() < active * 0.1


def test_session_layout_keeps_two_equal_panels_centered() -> None:
    layout = SessionViewLayout(
        canvas_width=600,
        canvas_height=340,
        panel_size=240,
        panel_gap=10,
    )

    assert layout.left_origin == (55, 50)
    assert layout.right_origin == (305, 50)


def test_cube_view_renders_at_double_density_and_animates_at_idle() -> None:
    cv2 = pytest.importorskip("cv2")
    layout = SessionViewLayout(
        canvas_width=600,
        canvas_height=340,
        panel_size=240,
        panel_gap=10,
        corner_radius=12,
    )
    view = KinveilSessionView(layout, pixel_scale=2)
    camera = np.full((240, 320, 3), (38, 32, 28), dtype=np.uint8)

    idle = view.render(cv2, camera, (), (), now=4.0)
    idle_later = view.render(cv2, camera, (), (), now=5.2)
    speaking = view.render(
        cv2,
        camera,
        (),
        (),
        assistant_speaking=True,
        assistant_audio_level=0.8,
        now=4.0,
    )
    speaking_later = view.render(
        cv2,
        camera,
        (),
        (),
        assistant_speaking=True,
        assistant_audio_level=0.8,
        now=5.2,
    )
    assert view.window_size == (600, 340)
    assert idle.shape == (680, 1200, 3)
    right_x, right_y = view.layout.right_origin
    size = view.layout.panel_size
    cube_area = (
        slice(right_y + 60, right_y + size),
        slice(right_x, right_x + size),
        2,
    )
    first = speaking[cube_area].astype(int)
    later = speaking_later[cube_area].astype(int)
    quiet = idle[cube_area].astype(int)
    quiet_later = idle_later[cube_area].astype(int)
    assert np.count_nonzero(np.abs(quiet_later - quiet) > 15) > 50
    assert first.sum() > quiet.sum()
    assert np.abs(later - first).mean() > np.abs(quiet_later - quiet).mean()
    assert np.count_nonzero(first > later + 25) > 50
    assert np.count_nonzero(later > first + 25) > 50


def test_cube_rotation_changes_the_silhouette_even_without_a_pulse(monkeypatch) -> None:
    cv2 = pytest.importorskip("cv2")
    cube = VoxelCube(240)
    monkeypatch.setattr(cube, "_pulses", lambda _time: np.zeros_like(cube._variation))

    def width_at(time: float) -> int:
        panel = np.zeros((240, 240, 3), dtype=np.uint8)
        cube.draw(cv2, panel, time, 0.0)
        _, columns = np.where(panel[..., 2] > 80)
        return int(np.ptp(columns))

    diagonal_width = width_at(0.0)
    assert diagonal_width > width_at(6.5) * 1.25
    assert abs(diagonal_width - width_at(52.0)) <= 1
