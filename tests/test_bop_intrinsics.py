import json

import numpy as np
import pytest

from datareader import BopBaseReader


@pytest.mark.parametrize("resize", [1, 0.33])
@pytest.mark.parametrize("dtype", [float, int])
def test_get_K_scales_image_coordinates_once(tmp_path, resize, dtype):
  (tmp_path / "rgb").mkdir()
  (tmp_path / "rgb" / "000000.png").touch()
  K = np.array([[1600, 2, 1200], [0, 1500, 900], [0, 0, 1]], dtype=dtype)
  camera = {"0": {"cam_K": K.ravel().tolist(), "depth_scale": 1}}
  (tmp_path / "scene_camera.json").write_text(json.dumps(camera))
  reader = BopBaseReader(str(tmp_path), resize=resize)

  expected = np.diag([resize, resize, 1]) @ K
  first = reader.get_K(0)
  np.testing.assert_allclose(first, expected)
  np.testing.assert_allclose(reader.get_K(0), expected)
  np.testing.assert_array_equal(reader.K_table["000000"], K)
