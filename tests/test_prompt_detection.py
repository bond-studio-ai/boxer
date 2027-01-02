from types import SimpleNamespace

import numpy as np
import pytest

from utils.prompt_detection import (
    DetectionBoxes,
    DetectionPreview,
    DetectionRequest,
    DetectionResult,
    PromptDetection,
)


@pytest.fixture
def driver():
    clock = SimpleNamespace(now=0.0)
    controller = PromptDetection(lambda: clock.now)
    events = []
    boxes = DetectionBoxes(np.array([[0, 1, 2, 3]]), np.array([0.8]), [(0, 0, 1)])
    preview = DetectionPreview(boxes, {"image": "frame 1"})
    lifted = DetectionResult(boxes, [(0.9, True)])

    def detect(request):
        events.append(("detect", request))
        return preview

    def lift(request, actual_preview):
        assert actual_preview is preview
        events.append(("lift", request))
        clock.now += 3
        return lifted

    def render(frame=1):
        controller.render_next(
            frame,
            draw=lambda payload: events.append(("draw", type(payload))),
            detect=detect,
            lift=lift,
        )

    return controller, render, events, clock


def test_preview_has_its_own_render_before_lift_and_expires_after_compute(driver):
    controller, render, events, clock = driver
    controller.request(1, "desk")
    render()
    controller.request(1, "edited without replacing the request")
    render()
    assert events == [
        ("draw", DetectionRequest),
        ("draw", DetectionRequest),
        ("detect", DetectionRequest(1, "desk")),
    ]
    render()
    assert events[-1] == ("draw", DetectionBoxes)
    render()
    assert events[-1] == ("lift", DetectionRequest(1, "desk"))
    render()
    assert events[-1] == ("draw", DetectionResult)
    clock.now += 2
    render()
    assert events.count(("draw", DetectionResult)) == 1


@pytest.mark.parametrize("renders_before_seek", [1, 2, 3, 4])
def test_seeking_retires_a_detection_and_its_overlay(driver, renders_before_seek):
    controller, render, events, _ = driver
    controller.request(1, "desk")
    for _ in range(renders_before_seek):
        render()
    events.clear()
    render(2)
    render(1)
    assert events == []
    controller.request(2, "new frame")
    render(2)
    assert events == [("draw", DetectionRequest)]


def test_clearing_a_request_discards_its_preview(driver):
    controller, render, events, _ = driver
    controller.request(1, "desk")
    render()
    render()
    render()
    controller.cancel()
    events.clear()
    render()
    assert events == []
