"""Unit tests for scripts/calibrate_homography.py and configs/cameras/example_cam.yaml."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.cv_engine.homography import HomographyTransformer
from scripts.calibrate_homography import (
    build_config_dict,
    parse_points_arg,
    render_birdseye_preview,
    save_homography_yaml,
)

EXAMPLE_YAML = Path(__file__).resolve().parent.parent / "configs" / "cameras" / "example_cam.yaml"


def test_example_camera_yaml_loads_in_homography_transformer() -> None:
    tf = HomographyTransformer.from_yaml(EXAMPLE_YAML)
    assert tf.roi_area_m2() == pytest.approx(140.0, abs=1e-2)


def test_parse_points_arg_validation() -> None:
    pts = parse_points_arg("10,20; 110,20; 130,220; 0,220")
    assert len(pts) == 4
    assert pts[0] == (10.0, 20.0)
    assert pts[3] == (0.0, 220.0)

    with pytest.raises(ValueError):
        parse_points_arg("10,20;30,40")
    with pytest.raises(ValueError):
        parse_points_arg("10,20;30,40;50,60;70")


def test_build_save_reload_and_preview(tmp_path: Path) -> None:
    pts = [(100.0, 100.0), (300.0, 100.0), (350.0, 400.0), (50.0, 400.0)]
    cfg = build_config_dict(pts, width_m=7.0, length_m=21.0, camera_id="cam_unit")
    out_yaml = save_homography_yaml(cfg, tmp_path / "cam_unit.yaml")

    tf = HomographyTransformer.from_yaml(out_yaml)
    assert tf.roi_area_m2() == pytest.approx(147.0, abs=1e-1)
    assert tf.to_world((100.0, 100.0))[0] == pytest.approx(0.0, abs=1e-2)
    assert tf.to_world((350.0, 400.0))[1] == pytest.approx(21.0, abs=1e-2)

    frame = np.full((480, 640, 3), 50, dtype=np.uint8)
    preview = render_birdseye_preview(frame, cfg)
    assert preview.ndim == 3 and preview.shape[0] >= 480 and preview.shape[1] > 640
    preview_file = tmp_path / "preview.jpg"
    assert cv2.imwrite(str(preview_file), preview)
    assert preview_file.exists()
