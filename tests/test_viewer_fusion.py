from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("moderngl_window")
pytest.importorskip("imgui_bundle")

from utils import fuse_3d_boxes, viewer_3d  # noqa: E402


class Detections:
    def __init__(self, labels, probabilities):
        self.labels = labels
        self.prob = torch.tensor(probabilities)

    def text_string(self):
        return self.labels

    def __getitem__(self, mask):
        return [label for label, includes in zip(self.labels, mask) if includes]


@pytest.fixture
def fusion_viewer():
    viewer = viewer_3d.SequenceOBBViewer.__new__(viewer_3d.SequenceOBBViewer)
    viewer.fusion_iou_threshold = 0.3
    viewer.fusion_min_detections = 4
    viewer.fusion_confidence_weighting = "robust"
    viewer.fusion_samp_per_dim = 8
    viewer.fusion_semantic_threshold = 0.7
    viewer.fusion_enable_nms = True
    viewer.fusion_nms_iou_threshold = 0.6
    viewer.prob_threshold = 0.5
    viewer.shower_fixture_prob_threshold = 0.4
    viewer.all_obbs = Detections(["chair"], [0.8])
    viewer.total_detections = 1
    viewer._filtered_detections = None
    viewer._semantic_embeddings = torch.zeros(1, 1)
    viewer._last_fusion = None

    released = []
    viewer.tracked_all_instance_vao = SimpleNamespace(
        release=lambda: released.append("vao")
    )
    viewer.tracked_all_instance_vbo = SimpleNamespace(
        release=lambda: released.append("vbo")
    )
    viewer.tracked_all_instance_count = 12
    viewer.tracked_all_instances = [SimpleNamespace(obb="previous")]
    viewer.tracked_all_text_labels = ["previous"]
    viewer.tracked_all_label_positions = [(0, 0, 0)]
    viewer.tracked_all_label_colors = [(0, 0, 1)]
    viewer._rgb_tracked_all_color_cache = ["previous"]
    viewer._rgb_tracked_all_color_mode_cache = viewer_3d.COLOR_MODE_RANDOM
    viewer._rgb_projected_tracked_all_lines = ["previous"]
    viewer._rgb_projected_tracked_all_labels = ["previous"]
    viewer.total_frames = 0
    return viewer, released


@pytest.mark.parametrize("empty_input", [True, False])
def test_empty_fusion_retires_previous_geometry_and_rgb(
    fusion_viewer, monkeypatch, empty_input
):
    viewer, released = fusion_viewer
    if empty_input:
        viewer.prob_threshold = 0.9
    else:
        monkeypatch.setattr(
            fuse_3d_boxes,
            "BoundingBox3DFuser",
            lambda **_: SimpleNamespace(fuse=lambda detections, **_: []),
        )

    viewer._run_fusion()
    assert viewer.tracked_all_instances == []
    assert viewer.tracked_all_instance_count == 0
    assert viewer.tracked_all_instance_vao is None
    assert viewer.tracked_all_instance_vbo is None
    assert released == ["vao", "vbo"]
    assert viewer.tracked_all_text_labels == []
    assert viewer.tracked_all_label_positions == []
    assert viewer.tracked_all_label_colors == []
    assert viewer._rgb_tracked_all_color_cache is None
    assert viewer._rgb_projected_tracked_all_lines == []
    assert viewer._rgb_projected_tracked_all_labels == []
    assert viewer._last_fusion.settings == viewer._fusion_settings()
    assert viewer._last_fusion.source is viewer.all_obbs


def test_filtered_results_own_the_input_and_both_thresholds(fusion_viewer):
    viewer, _ = fusion_viewer
    viewer.all_obbs = Detections(["chair", "shower fixture"], [0.8, 0.45])
    assert viewer._get_filtered_obbs()[0] == ["chair", "shower fixture"]
    old = viewer._get_filtered_obbs()[0]
    assert viewer._get_filtered_obbs()[0] is old
    viewer.shower_fixture_prob_threshold = 0.5
    assert viewer._get_filtered_obbs()[0] == ["chair"]
    viewer.all_obbs = Detections(["vanity"], [0.9])
    assert viewer._get_filtered_obbs()[0] == ["vanity"]


def test_random_palette_refreshes_once_in_each_theme(fusion_viewer):
    viewer, _ = fusion_viewer
    viewer.color_mode = viewer_3d.COLOR_MODE_RANDOM
    refresh = []
    viewer._build_geometry_cache = lambda: refresh.append(
        ("raw", viewer.bg_color_index)
    )
    viewer._build_tracked_all_geometry = lambda: refresh.append(
        ("fused", viewer.bg_color_index)
    )
    viewer._rebuild_rgb_projections = lambda: refresh.append(
        ("rgb", viewer.bg_color_index)
    )

    for theme in (1, 0):
        viewer.visual_theme_mode = theme
        viewer._rgb_tracked_all_color_cache = ["previous"]
        viewer._apply_visual_theme()
        assert viewer._rgb_tracked_all_color_cache is None
    assert refresh == [
        ("raw", 3),
        ("fused", 3),
        ("rgb", 3),
        ("raw", 0),
        ("fused", 0),
        ("rgb", 0),
    ]


@pytest.mark.parametrize("track_color_mode", range(5))
def test_tracker_theme_rebuilds_the_tracker_in_both_directions(track_color_mode):
    viewer = viewer_3d.TrackerViewer.__new__(viewer_3d.TrackerViewer)
    viewer.total_frames = 1
    viewer.track_color_mode = track_color_mode
    refresh = []
    viewer._rebuild_current_view = lambda: refresh.append(viewer.bg_color_index)
    for theme in (1, 0):
        viewer.visual_theme_mode = theme
        viewer._apply_visual_theme()
    assert refresh == [3, 0]
