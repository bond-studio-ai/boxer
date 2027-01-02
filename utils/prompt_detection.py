"""Own the staged 2D detection and 3D lift for a single viewer frame."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic

import numpy as np


@dataclass(frozen=True)
class DetectionRequest:
    frame: int
    prompt: str


@dataclass(frozen=True)
class DetectionBoxes:
    boxes: np.ndarray
    scores: np.ndarray
    colors: list[tuple[float, float, float]]


@dataclass(frozen=True)
class DetectionPreview:
    boxes: DetectionBoxes
    datum: dict


@dataclass(frozen=True)
class DetectionResult:
    boxes: DetectionBoxes
    estimates: list[tuple[float, bool]]


@dataclass(frozen=True)
class _Detecting:
    request: DetectionRequest
    painted: bool = False


@dataclass(frozen=True)
class _Previewing:
    request: DetectionRequest
    preview: DetectionPreview
    painted: bool = False


@dataclass(frozen=True)
class _Showing:
    request: DetectionRequest
    result: DetectionResult
    expires_at: float


class PromptDetection:
    def __init__(self, clock: Callable[[], float] = monotonic):
        self._clock = clock
        self._stage: _Detecting | _Previewing | _Showing | None = None

    def request(self, frame: int, prompt: str) -> None:
        if self._stage is None:
            self._stage = _Detecting(DetectionRequest(frame, prompt))

    def cancel(self) -> None:
        self._stage = None

    def render_next(
        self,
        frame: int,
        *,
        draw: Callable[[DetectionRequest | DetectionBoxes | DetectionResult], None],
        detect: Callable[[DetectionRequest], DetectionPreview | None],
        lift: Callable[[DetectionRequest, DetectionPreview], DetectionResult],
    ) -> None:
        stage = self._stage
        if stage is None:
            return
        if stage.request.frame != frame:
            self.cancel()
            return

        match stage:
            case _Detecting(request, False):
                draw(request)
                self._stage = replace(stage, painted=True)
            case _Detecting(request, True):
                draw(request)
                self.cancel()
                preview = detect(request)
                if preview is not None:
                    self._stage = _Previewing(request, preview)
            case _Previewing(_, preview, False):
                draw(preview.boxes)
                self._stage = replace(stage, painted=True)
            case _Previewing(request, preview, True):
                draw(preview.boxes)
                self.cancel()
                result = lift(request, preview)
                self._stage = _Showing(request, result, self._clock() + 2.0)
            case _Showing(_, result, expires_at):
                if self._clock() >= expires_at:
                    self.cancel()
                else:
                    draw(result)
