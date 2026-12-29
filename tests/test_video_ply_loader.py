import json

import cv2
import numpy as np
import pytest

from loaders.video_ply_loader import (
    VideoPlyLoader,
    _intrinsics_for_display_orientation,
    _load_poses_with_nearest_intrinsics,
    _read_binary_ply_xyz,
)


def test_explicit_loader_paths_must_be_supplied_together():
    with pytest.raises(ValueError, match="must be provided together"):
        VideoPlyLoader(video_path="video.mp4")


def test_load_poses_uses_frame_over_fps_and_drops_distant_samples(tmp_path):
    poses = tmp_path / "output_poses_registered.txt"
    poses.write_text("0 0 0 0 0 0 0 1\n2 1 0 0 0 0 0 1\n4 2 0 0 0 0 0 1\n")
    samples = {
        "data": {
            "0.02": {
                "timestamp": 0.02,
                "cameraIntrinsics": [100, 0, 0, 0, 101, 0, 50, 40, 1],
                "cameraResolution": {"width": 100, "height": 80},
            },
            "1.04": {
                "timestamp": 1.04,
                "cameraIntrinsics": [110, 0, 0, 0, 111, 0, 51, 41, 1],
                "cameraResolution": {"width": 100, "height": 80},
            },
            "2.06": {
                "timestamp": 2.06,
                "cameraIntrinsics": [120, 0, 0, 0, 121, 0, 52, 42, 1],
                "cameraResolution": {"width": 100, "height": 80},
            },
        }
    }
    arkit = tmp_path / "arkit_poses.json"
    arkit.write_text(json.dumps(samples))

    rows, matched, deltas = _load_poses_with_nearest_intrinsics(
        str(poses), str(arkit), fps=2.0, max_time_delta_s=0.05
    )

    assert rows[:, 0].tolist() == [0.0, 2.0]
    assert rows[:, 8].tolist() == [0.0, 1.0]
    assert [sample["timestamp"] for sample in matched] == [0.02, 1.04]
    np.testing.assert_allclose(deltas, [0.02, 0.04])


@pytest.mark.parametrize(
    "clockwise,expected",
    [
        (0, (100, 110, 66, 30, 120, 80)),
        (90, (110, 100, 49, 66, 80, 120)),
        (180, (100, 110, 53, 49, 120, 80)),
        (270, (110, 100, 30, 53, 80, 120)),
        (-90, (110, 100, 30, 53, 80, 120)),
    ],
)
def test_intrinsics_rotate_an_off_center_principal_point(clockwise, expected):
    sample = {
        "cameraIntrinsics": [100, 0, 0, 0, 110, 0, 66, 30, 1],
        "cameraResolution": {"width": 120, "height": 80},
    }
    assert _intrinsics_for_display_orientation(sample, clockwise) == expected


def write_cloud(path, declaration, points):
    path.write_bytes(
        (
            f"ply\n{declaration}element vertex 1\nproperty float x\n"
            "property float y\nproperty float z\nend_header\n"
        ).encode("ascii")
        + points
    )


@pytest.mark.parametrize(
    "declaration", ["format ascii 1.0\n", "format binary_big_endian 1.0\n", ""]
)
def test_non_little_endian_ply_is_rejected_before_mapping(tmp_path, declaration):
    path = tmp_path / "aligned.ply"
    write_cloud(path, declaration, b"000000000000")
    with pytest.raises(ValueError, match="binary little-endian"):
        _read_binary_ply_xyz(str(path), 10)


def test_incomplete_vertex_data_is_rejected_before_mapping(tmp_path):
    path = tmp_path / "aligned.ply"
    write_cloud(path, "format binary_little_endian 1.0\n", b"\0" * 11)
    with pytest.raises(ValueError, match="truncated"):
        _read_binary_ply_xyz(str(path), 10)


def test_loader_uses_registered_pts_for_calibration_seek_and_output(
    tmp_path, monkeypatch
):
    poses = tmp_path / "output_poses_registered.txt"
    poses.write_text("1 0 0 0 0 0 0 1 1.25\n")
    arkit = tmp_path / "arkit_poses.json"
    arkit.write_text(
        json.dumps(
            [
                {
                    "timestamp": 1.25,
                    "cameraIntrinsics": [100, 0, 0, 0, 110, 0, 66, 30, 1],
                    "cameraResolution": {"width": 120, "height": 80},
                }
            ]
        )
    )
    cloud = tmp_path / "aligned.ply"
    write_cloud(
        cloud,
        "format binary_little_endian 1.0\n",
        np.array([1, 2, 3], dtype="<f4").tobytes(),
    )
    (tmp_path / "video.mp4").touch()
    seeks = []

    class Capture:
        def isOpened(self):
            return True

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_MSEC:
                seeks.append(value)
            return True

        def get(self, prop):
            assert prop == cv2.CAP_PROP_ORIENTATION_META
            return 90

        def read(self):
            return True, np.zeros((120, 80, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    monkeypatch.setattr(VideoPlyLoader, "_init_prefetch", lambda self: None)
    loader = VideoPlyLoader(str(tmp_path))
    datum = loader.load(0)
    assert seeks == [1250]
    assert datum["time_ns0"] == 1_250_000_000
    assert datum["img0"].shape[-2:] == (120, 80)
    assert datum["cam0"].c.tolist() == [49, 66]
    np.testing.assert_equal(datum["sdp_w"].numpy(), [[1, 2, 3]])
