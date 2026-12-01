import json

import laspy
import numpy as np
import pytest

from pynotation3d import viewpoint as vp

SMALL_CANVAS = (150, 180)  # a 2 degree/pixel canvas keeps the tests fast
SMALL_RES = (2.0, 2.0)


def flat_ground(n=60, extent=10.0, z=0.0, seed=0):
    """A flat sheet of points at height ``z``, spread over a square."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-extent / 2, extent / 2, (n * n, 2))
    return np.c_[xy, np.full(len(xy), z)]


def test_ground_height_on_a_slope():
    x = np.linspace(0, 10, 200)
    xyz = np.c_[x, np.zeros_like(x), 0.5 * x]  # ground rising 0.5 m per metre
    at = [(0.5, 0.0), (5.0, 0.0), (9.5, 0.0)]
    truth = np.array([0.25, 2.5, 4.75])
    got = vp.ground_height(xyz, at, cell=1.0)
    # Biased low on a slope by up to about cell * slope, never above the surface.
    assert np.all(got <= truth + 1e-6)
    np.testing.assert_allclose(got, truth, atol=0.6)
    # A smaller square tracks the surface more closely.
    finer = vp.ground_height(xyz, at, cell=0.25)
    assert np.abs(finer - truth).max() < np.abs(got - truth).max()


def test_ground_height_ignores_canopy_above():
    ground = flat_ground(z=1.0)
    canopy = flat_ground(z=15.0, seed=1)
    got = vp.ground_height(np.vstack([ground, canopy]), [(0.0, 0.0)], cell=1.0)
    np.testing.assert_allclose(got, [1.0], atol=0.1)


def test_ground_height_fills_empty_cells():
    # Query a position far outside the cloud: it takes the nearest filled square.
    got = vp.ground_height(flat_ground(z=2.0), [(100.0, 100.0)], cell=1.0)
    np.testing.assert_allclose(got, [2.0], atol=0.1)


def test_spherical_coords_match_tls_formulas():
    xyz = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [-1.0, 0.0, 0.0]])
    az, el, rng_ = vp.spherical_coords(xyz)
    np.testing.assert_allclose(az, [0.0, 90.0, 0.0, 180.0], atol=1e-9)
    np.testing.assert_allclose(el, [0.0, 0.0, 90.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(rng_, [1.0, 1.0, 2.0, 1.0], atol=1e-9)


def test_spherical_coords_are_relative_to_the_viewpoint():
    az, el, rng_ = vp.spherical_coords(np.array([[5.0, 0.0, 0.0]]), viewpoint=(4.0, 0.0, 0.0))
    np.testing.assert_allclose([az[0], el[0], rng_[0]], [0.0, 0.0, 1.0], atol=1e-9)


def diagnose(xyz, at, **kw):
    return vp.diagnose_viewpoint(xyz, at, canvas_size=SMALL_CANVAS, angular_res=SMALL_RES, cell=1.0, **kw)


def test_viewpoint_under_the_ground_is_flagged():
    d = diagnose(flat_ground(z=0.0), (0.0, 0.0, -3.0))
    assert "under_ground" in d.issues
    assert d.height_above_ground == pytest.approx(-3.0, abs=0.1)
    assert not d.ok


def test_viewpoint_above_the_canopy_is_flagged():
    d = diagnose(flat_ground(z=0.0), (0.0, 0.0, 40.0))
    assert "above_canopy" in d.issues


def test_viewpoint_in_the_open_is_ok():
    d = diagnose(flat_ground(z=0.0), (0.0, 0.0, 1.5))
    assert d.ok, d.issues
    assert d.clearance > 0.5
    assert d.occupied_fraction > 0


def test_viewpoint_inside_a_trunk_is_flagged():
    rng = np.random.default_rng(0)
    ground = flat_ground(z=0.0)
    # A dense column of points around x=0, y=0, i.e. a trunk through the viewpoint.
    trunk = np.c_[rng.normal(0, 0.05, 4000), rng.normal(0, 0.05, 4000), rng.uniform(0, 10, 4000)]
    d = diagnose(np.vstack([ground, trunk]), (0.0, 0.0, 1.5))
    assert "inside_object" in d.issues
    assert d.clearance < 0.5
    assert d.n_within_clearance > 0


def test_occluded_viewpoint_is_flagged_by_near_fraction():
    rng = np.random.default_rng(1)
    # A shell of points half a metre away fills the image with near surfaces.
    direction = rng.normal(size=(20000, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    shell = direction * 0.6 + np.array([0.0, 0.0, 1.5])
    d = diagnose(np.vstack([flat_ground(z=0.0), shell]), (0.0, 0.0, 1.5))
    assert "occluded" in d.issues
    assert d.near_fraction > 0.2


def test_diagnosis_str_is_readable():
    text = str(diagnose(flat_ground(z=0.0), (0.0, 0.0, 1.5)))
    assert "above ground" in text and "nearest point" in text


def scene_with_one_clearing():
    """Flat ground plus dense vegetation everywhere except around (3, 3)."""
    rng = np.random.default_rng(2)
    ground = flat_ground(n=80, extent=10.0, z=0.0)
    stems = rng.uniform(-5, 5, (6000, 2))
    keep = np.linalg.norm(stems - np.array([3.0, 3.0]), axis=1) > 2.0
    stems = stems[keep]
    veg = np.c_[stems, rng.uniform(0, 8, len(stems))]
    return np.vstack([ground, veg])


def test_find_clear_viewpoint_picks_the_clearing():
    found = vp.find_clear_viewpoint(
        scene_with_one_clearing(), step=1.0, canvas_size=SMALL_CANVAS, angular_res=SMALL_RES, cell=1.0,
    )
    assert not found.fallback
    assert np.hypot(found.position[0] - 3.0, found.position[1] - 3.0) < 2.0
    assert found.position[2] == pytest.approx(vp.INSTRUMENT_HEIGHT, abs=0.2)
    assert found.n_candidates > 1


def test_find_clear_viewpoint_flags_when_nothing_is_clear():
    rng = np.random.default_rng(3)
    dense = np.c_[rng.uniform(-5, 5, (40000, 2)), rng.uniform(0, 5, 40000)]
    found = vp.find_clear_viewpoint(
        np.vstack([flat_ground(z=0.0), dense]), step=2.0, min_clearance=1.0,
        canvas_size=SMALL_CANVAS, angular_res=SMALL_RES, cell=1.0,
    )
    assert found.fallback
    assert any("no_clear_viewpoint" in i for i in found.issues)


def test_find_clear_viewpoint_stays_within_bounds():
    found = vp.find_clear_viewpoint(
        flat_ground(extent=20.0), bounds=(-2.0, 2.0, -2.0, 2.0), step=1.0,
        canvas_size=SMALL_CANVAS, angular_res=SMALL_RES, cell=1.0,
    )
    assert -2.0 <= found.position[0] <= 2.0 and -2.0 <= found.position[1] <= 2.0


def test_empty_cloud_raises():
    with pytest.raises(ValueError):
        vp.diagnose_viewpoint(np.zeros((0, 3)), (0, 0, 0))
    with pytest.raises(ValueError):
        vp.find_clear_viewpoint(np.zeros((0, 3)))


def make_las(tmp_path, xyz, offsets=(500_000.0, 4_200_000.0, 0.0)):
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array(offsets)
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0] + offsets[0], xyz[:, 1] + offsets[1], xyz[:, 2]
    path = tmp_path / "scene.las"
    las.write(path)
    return path


def test_shift_to_viewpoint_is_lossless(tmp_path):
    xyz = flat_ground(n=20, z=3.0)
    path = make_las(tmp_path, xyz)
    las = laspy.read(path)
    target = (500_001.0, 4_200_002.0, 1.5)
    shifted = vp.shift_to_viewpoint(las, target)
    np.testing.assert_allclose(np.asarray(shifted.x), np.asarray(las.x) - target[0], atol=1e-9)
    np.testing.assert_allclose(np.asarray(shifted.y), np.asarray(las.y) - target[1], atol=1e-9)
    np.testing.assert_allclose(np.asarray(shifted.z), np.asarray(las.z) - target[2], atol=1e-9)
    assert len(shifted.points) == len(las.points)


def test_diagnose_accepts_a_las_path(tmp_path):
    path = make_las(tmp_path, flat_ground(n=20, z=0.0))
    d = vp.diagnose_viewpoint(path, (500_000.0, 4_200_000.0, 1.5),
                              canvas_size=SMALL_CANVAS, angular_res=SMALL_RES, cell=1.0)
    assert d.ok, d.issues
