# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from utils.video import _make_mp4


class _RecorderStatus(Enum):
    IDLE = auto()
    AUTOMATIC_ARMED = auto()
    ENCODING = auto()


class _CaptureMode(Enum):
    MANUAL = auto()
    AUTOMATIC = auto()


@dataclass
class _CaptureSession:
    directory: str
    mode: _CaptureMode
    frames_written: int = 0
    last_frame: int | None = None
    final_frame: int | None = None


class _TrackerRecorder:
    def __init__(self, autorecord: bool) -> None:
        self._state: _RecorderStatus | _CaptureSession = (
            _RecorderStatus.AUTOMATIC_ARMED if autorecord else _RecorderStatus.IDLE
        )

    @property
    def active(self) -> bool:
        return isinstance(self._state, _CaptureSession)

    def awaiting_capture(self, frame: int) -> bool:
        session = self._state
        return (
            isinstance(session, _CaptureSession)
            and session.mode is _CaptureMode.AUTOMATIC
            and session.last_frame != frame
        )

    def start_if_armed(self, frame: int) -> bool:
        if self._state is not _RecorderStatus.AUTOMATIC_ARMED or frame != 0:
            return False
        self._start(_CaptureMode.AUTOMATIC)
        print("[REC] Autorecord armed: will stop + write video at sequence end")
        return True

    def start_manual(self) -> None:
        if self._state is _RecorderStatus.IDLE:
            self._start(_CaptureMode.MANUAL)
        elif self._state is _RecorderStatus.AUTOMATIC_ARMED:
            self._start(_CaptureMode.AUTOMATIC)

    def _start(self, mode: _CaptureMode) -> None:
        directory = tempfile.mkdtemp(prefix="viz_tracker_rec_")
        self._state = _CaptureSession(directory, mode)
        print(f"[REC] Recording started — frames -> {directory}")

    def reached_playback_end(self, frame: int) -> None:
        session = self._state
        if (
            isinstance(session, _CaptureSession)
            and session.mode is _CaptureMode.AUTOMATIC
        ):
            session.final_frame = frame

    def capture(self, frame: int, write_frame: Callable[[str], bool]) -> bool:
        """Acknowledge the frame after its PNG is saved. Return true at auto-end."""
        session = self._state
        if not isinstance(session, _CaptureSession):
            return False
        if frame != session.last_frame:
            path = os.path.join(
                session.directory, f"image_{session.frames_written:05d}.png"
            )
            if not write_frame(path):
                if session.mode is _CaptureMode.AUTOMATIC:
                    raise RuntimeError("[REC] Framebuffer is too small to record")
                return False
            session.last_frame = frame
            session.frames_written += 1
        return frame == session.final_frame

    def stop(self, sequence_name: str, fps: float) -> None:
        session = self._state
        if not isinstance(session, _CaptureSession):
            return
        self._state = _RecorderStatus.ENCODING
        try:
            print(f"[REC] Recording stopped — {session.frames_written} frames captured")
            if session.frames_written:
                self._encode(session.directory, sequence_name, fps)
        finally:
            self._state = (
                _RecorderStatus.AUTOMATIC_ARMED
                if session.mode is _CaptureMode.AUTOMATIC
                else _RecorderStatus.IDLE
            )

    @staticmethod
    def _encode(directory: str, sequence_name: str, fps: float) -> None:
        output_dir = os.path.expanduser("~/Desktop")
        base_name = f"viz_tracker_{sequence_name}"
        output_name = f"{base_name}.mp4"
        suffix = 1
        while os.path.exists(os.path.join(output_dir, output_name)):
            output_name = f"{base_name}_{suffix}.mp4"
            suffix += 1
        mp4_path = _make_mp4(
            directory,
            framerate=int(fps),
            output_dir=output_dir,
            output_name=output_name,
            crf=14,
            preset="slow",
            check=True,
        )
        print(f"[REC] Video saved to {mp4_path}")
