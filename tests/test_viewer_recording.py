# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

from itertools import count
from pathlib import Path
from subprocess import CalledProcessError
from types import SimpleNamespace

import numpy as np
import pytest

from utils import video, viewer_recording

pytest.importorskip("moderngl_window")
pytest.importorskip("imgui_bundle")

from utils import viewer_3d  # noqa: E402


@pytest.fixture
def viewer_harness(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        viewer_3d, "time_module", SimpleNamespace(time=lambda: clock.now)
    )
    events = []
    monkeypatch.setattr(viewer_3d.imgui.backends, "opengl3_new_frame", lambda: None)
    monkeypatch.setattr(viewer_3d.imgui, "new_frame", lambda: None)
    monkeypatch.setattr(viewer_3d.imgui, "render", lambda: None)
    monkeypatch.setattr(viewer_3d.imgui, "get_draw_data", lambda: None)
    sessions = count()

    def new_frame_dir(**_):
        frame_dir = tmp_path / f"frames_{next(sessions)}"
        frame_dir.mkdir()
        return str(frame_dir)

    monkeypatch.setattr(viewer_recording.tempfile, "mkdtemp", new_frame_dir)

    def encode(directory, **kwargs):
        assert kwargs == {
            "framerate": 10,
            "output_dir": str(Path("~/Desktop").expanduser()),
            "output_name": "viz_tracker_fixture.mp4",
            "crf": 14,
            "preset": "slow",
            "check": True,
        }
        frames = sorted(Path(directory).glob("image_*.png"))
        events.append(("encode", [int(frame.read_text()) for frame in frames]))
        return "viz_tracker_fixture.mp4"

    monkeypatch.setattr(viewer_recording, "_make_mp4", encode)

    def build(total_frames, autorecord=False):
        viewer = viewer_3d.TrackerViewer.__new__(viewer_3d.TrackerViewer)
        viewer._focus_attempt_frame = 10
        viewer._recorder = viewer_recording._TrackerRecorder(autorecord)
        viewer._rendered_frame_idx = 0
        viewer._record_fps = 10.0
        viewer._seq_name = "fixture"
        viewer.wnd = SimpleNamespace(
            size=(800, 440), close=lambda: events.append(("close",))
        )
        viewer.ctx = SimpleNamespace(
            clear=lambda *_: None, disable=lambda *_: None, DEPTH_TEST=1
        )
        viewer.imgui = SimpleNamespace(
            render=lambda _: events.append(("composite", viewer.current_frame_idx))
        )
        viewer.bg_color_options = [(0.0, 0.0, 0.0)]
        viewer.bg_color_index = 0
        viewer._fps_last_time = 0.0
        viewer._fps_frame_count = 0
        viewer._pending_params = None
        viewer._pending_seek = None
        viewer.follow_view = False
        viewer.is_playing = False
        viewer.current_frame_idx = 0
        viewer.total_frames = total_frames
        viewer._last_step_time = 0.0
        viewer.playback_fps = 10.0
        viewer.show_raw_set = False
        viewer.show_tracked_all_set = False
        viewer.show_tracked_visible_set = False
        viewer.show_axis_lines = False
        viewer.show_trajectory = False
        viewer.show_frustum = False
        viewer.show_global_points = False
        viewer.show_obs_points = False
        viewer._get_3d_viewport_size = lambda: (350, 440)

        def scene():
            events.append(("scene", viewer.current_frame_idx))
            return None, None, np.eye(4, dtype=np.float32)

        def write_frame(path):
            events.append(("capture", viewer.current_frame_idx))
            Path(path).write_text(str(viewer.current_frame_idx))
            return True

        viewer.get_camera_matrices = scene
        viewer._write_recording_frame = write_frame
        viewer._step_to_frame = lambda idx: setattr(viewer, "current_frame_idx", idx)
        viewer.render_ui = lambda: events.append(("ui", viewer.current_frame_idx))
        return viewer

    return build, clock, events


@pytest.mark.parametrize("frame_count", [1, 4])
def test_autorecord_captures_first_through_final_before_encode(
    viewer_harness, frame_count
):
    build, clock, events = viewer_harness
    viewer = build(frame_count, autorecord=True)
    for frame in range(frame_count):
        clock.now = frame / 4
        viewer.on_render(clock.now, 0.25)

    expected = []
    for frame in range(frame_count):
        expected.extend(
            (phase, frame) for phase in ("scene", "ui", "composite", "capture")
        )
    expected.extend([("encode", list(range(frame_count))), ("close",)])
    assert events == expected
    assert not viewer.is_playing
    assert not viewer._recorder.active


def test_manual_step_records_only_after_scene_and_ui_agree(viewer_harness):
    build, _, events = viewer_harness
    viewer = build(2)
    viewer._recorder.start_manual()
    viewer.on_render(0, 0.01)
    viewer.on_render(0, 0.01)  # Paused, same frame.

    viewer.render_ui = viewer._step_forward
    viewer.on_render(0, 0.01)  # The 3D pass still shows frame 0.
    assert [event for event in events if event[0] == "capture"] == [("capture", 0)]

    viewer.on_render(0, 0.01)
    viewer._recorder.stop(viewer._seq_name, viewer._record_fps)
    assert events[-2:] == [("capture", 1), ("encode", [0, 1])]


def test_tracker_params_settle_before_seek_and_manual_stop(viewer_harness):
    build, clock, events = viewer_harness
    viewer = build(4)
    viewer.current_frame_idx = 1
    viewer._recorder.start_manual()
    viewer._cached_params_snapshot = (0.25,)
    viewer._get_params_snapshot = lambda: (0.5,)

    def reset():
        events.append(("reset", viewer._playback))
        viewer.current_frame_idx = 0

    viewer._reset_tracker = reset
    viewer.on_render(0, 0.01)
    viewer._observe_tracker_params()
    viewer._pending_seek = viewer_3d._PendingTrackerSeek(3, 0.1)
    for moment in (0.1, 0.2):
        clock.now = moment
        viewer._observe_tracker_params()
        viewer.on_render(moment, 0.01)
    assert viewer.current_frame_idx == 1
    assert not any(event[0] == "reset" for event in events)

    clock.now = 0.31
    viewer.on_render(clock.now, 0.01)
    assert ("reset", viewer_3d._TrackerPlayback.RECOMPUTING) in events
    assert viewer._cached_params_snapshot == (0.5,)
    assert viewer._pending_params is None
    assert viewer._pending_seek is not None
    assert viewer.current_frame_idx == 1
    assert not viewer.is_playing

    # Stop Rec runs during UI before the newly sought frame can be captured.
    viewer.render_ui = lambda: viewer._recorder.stop(
        viewer._seq_name, viewer._record_fps
    )
    clock.now = 0.41
    viewer.on_render(clock.now, 0.01)
    assert viewer.current_frame_idx == 3
    assert viewer._pending_seek is None
    assert events[-3:] == [("scene", 3), ("encode", [1]), ("composite", 3)]


def test_recompute_restores_playback_and_frame_on_success(viewer_harness):
    build, clock, events = viewer_harness
    viewer = build(4)
    viewer.current_frame_idx = 1
    viewer.is_playing = True
    viewer._last_step_time = 0.32
    viewer._pending_params = viewer_3d._PendingTrackerParameters((0.5,), 0)
    viewer._reset_tracker = lambda: setattr(viewer, "current_frame_idx", 0)
    clock.now = 0.33

    viewer.on_render(clock.now, 0.01)

    assert viewer.is_playing
    assert viewer.current_frame_idx == 1
    assert events[0] == ("scene", 1)


def test_encoder_failure_clears_recording_without_reporting_success(
    viewer_harness, monkeypatch, capsys
):
    build, _, events = viewer_harness
    viewer = build(1, autorecord=True)
    monkeypatch.setattr(viewer_recording, "_make_mp4", video._make_mp4)
    monkeypatch.setattr(video, "find_ffmpeg", lambda *_: "ffmpeg")
    monkeypatch.setattr(video, "get_video_codec", lambda: "libx264")

    def fail(command, *, check):
        assert check
        raise CalledProcessError(1, command)

    monkeypatch.setattr(video.subprocess, "run", fail)
    with pytest.raises(CalledProcessError):
        viewer.on_render(0, 0.01)

    assert not viewer._recorder.active
    assert not viewer.is_playing
    assert events[-2:] == [("capture", 0), ("close",)]
    assert "Video saved" not in capsys.readouterr().out
    viewer._recorder.start_manual()
    assert viewer._recorder.active


def test_failed_frame_write_does_not_acknowledge_final_frame(
    viewer_harness, monkeypatch
):
    build, _, events = viewer_harness
    viewer = build(1, autorecord=True)

    def fail(_):
        raise OSError("disk full")

    with monkeypatch.context() as failing_write:
        failing_write.setattr(viewer, "_write_recording_frame", fail)
        with pytest.raises(OSError, match="disk full"):
            viewer.on_render(0, 0.01)

    assert events[-1] == ("composite", 0)
    assert viewer._recorder.active

    viewer.on_render(0, 0.01)
    assert events[-3:] == [("capture", 0), ("encode", [0]), ("close",)]


def test_stop_button_keeps_autorecord_armed_at_start_of_sequence(viewer_harness):
    build, clock, events = viewer_harness
    viewer = build(2, autorecord=True)

    viewer.on_render(0, 0.01)
    viewer._recorder.stop(viewer._seq_name, viewer._record_fps)
    assert events[-1] == ("encode", [0])

    viewer.on_render(0, 0.01)
    clock.now = 0.25
    viewer.on_render(clock.now, 0.01)
    assert events[-4:] == [
        ("composite", 1),
        ("capture", 1),
        ("encode", [0, 1]),
        ("close",),
    ]


def test_automatic_advance_waits_for_failed_middle_frame(viewer_harness, monkeypatch):
    build, clock, events = viewer_harness
    viewer = build(3, autorecord=True)
    viewer.on_render(0, 0.01)
    clock.now = 0.25
    with monkeypatch.context() as failed:
        failed.setattr(viewer, "_write_recording_frame", lambda _: False)
        with pytest.raises(RuntimeError, match="Framebuffer"):
            viewer.on_render(clock.now, 0.01)
    clock.now = 0.5
    viewer.on_render(clock.now, 0.01)
    assert events[-1] == ("capture", 1)
    clock.now = 0.75
    viewer.on_render(clock.now, 0.01)
    assert events[-3:] == [("capture", 2), ("encode", [0, 1, 2]), ("close",)]


def test_headless_encoding_keeps_existing_output_and_failure_policy(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(video, "find_ffmpeg", lambda *_: "ffmpeg")
    monkeypatch.setattr(video, "get_video_codec", lambda: "libx264")
    runs = []
    monkeypatch.setattr(
        video.subprocess, "run", lambda cmd, *, check: runs.append((cmd, check))
    )
    target = tmp_path / "room name.mp4"
    result = video.make_mp4(
        tmp_path, 10, image_glob="camera *.jpg", output_name=target.name
    )
    assert result == str(target)
    [(command, check)] = runs
    assert check is False
    assert command[-1] == str(target)
    assert command[command.index("-i") + 1] == str(tmp_path / "camera *.jpg")
