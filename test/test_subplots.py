import json

import laspy
import numpy as np
import pytest

from pynotation3d.subplots import split_into_subplots, write_subplots

# UTM-like coordinates, to check the shift survives large header offsets.
X0, Y0 = 500_000.0, 4_200_000.0


def make_las(n=2000, extent=25.0, seed=0):
    rng = np.random.default_rng(seed)
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([X0, Y0, 0.0])
    header.add_extra_dim(laspy.ExtraBytesParams(name="label", type=np.uint8))
    las = laspy.LasData(header)
    las.x = X0 + rng.uniform(0, extent, n)
    las.y = Y0 + rng.uniform(0, extent, n)
    las.z = rng.uniform(-2, 30, n)
    las.red = rng.integers(0, 65535, n, dtype=np.uint16)
    las.intensity = rng.integers(0, 65535, n, dtype=np.uint16)
    las.label = rng.integers(0, 5, n, dtype=np.uint8)
    return las


def test_every_point_in_exactly_one_tile():
    las = make_las()
    subplots = split_into_subplots(las, 10.0)
    assert len(subplots) == 9  # 25 m extent -> 3 x 3 tiles of 10 m
    assert sum(len(sp.las.points) for sp in subplots) == len(las.points)


def test_tiles_are_centred_and_shift_is_recorded():
    las = make_las()
    for sp in split_into_subplots(las, 10.0):
        x, y = np.asarray(sp.las.x), np.asarray(sp.las.y)
        assert x.min() >= -5 - 1e-6 and x.max() < 5 + 1e-6
        assert y.min() >= -5 - 1e-6 and y.max() < 5 + 1e-6
        xmin, xmax, ymin, ymax = sp.bounds
        assert sp.center == ((xmin + xmax) / 2, (ymin + ymax) / 2)
        # Adding the centre back gives the original coordinates.
        orig = (np.asarray(las.x) >= xmin) & (np.asarray(las.x) < xmax) & \
               (np.asarray(las.y) >= ymin) & (np.asarray(las.y) < ymax)
        np.testing.assert_allclose(np.sort(x + sp.center[0]), np.sort(np.asarray(las.x)[orig]), atol=1e-3)


def test_other_dimensions_and_height_unchanged():
    las = make_las()
    sp = split_into_subplots(las, 10.0)[0]
    xmin, xmax, ymin, ymax = sp.bounds
    orig = (np.asarray(las.x) >= xmin) & (np.asarray(las.x) < xmax) & \
           (np.asarray(las.y) >= ymin) & (np.asarray(las.y) < ymax)
    np.testing.assert_allclose(sp.las.z, np.asarray(las.z)[orig], atol=1e-3)
    assert np.array_equal(sp.las.red, np.asarray(las.red)[orig])
    assert np.array_equal(sp.las.label, np.asarray(las.label)[orig])


def make_edge_las():
    """A point every millimetre across scan 55's X range, with its header scale and offsets.

    Points lie exactly on 10 m tile edges, where (x - x0) / 10 rounds to a whole
    number but x0 + 10 * i rounds just above x (this put 2,453 of scan 55's points
    in the wrong tile).
    """
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([-2.93041437, 0.31393329, 7.81528689])
    las = laspy.LasData(header)
    n = 40934 + 40934 + 1
    las.X = np.arange(-40934, -40934 + n, dtype=np.int32)  # x from -43.864 to 37.998
    las.Y = np.full(n, 3000, dtype=np.int32)
    las.Z = np.zeros(n, dtype=np.int32)
    return las


def test_points_on_tile_edges_follow_recorded_bounds():
    las = make_edge_las()
    x = np.asarray(las.x)
    subplots = split_into_subplots(las, 10.0)
    assert sum(len(sp.las.points) for sp in subplots) == len(x)
    for sp in subplots:
        xmin, xmax, _, _ = sp.bounds
        assert len(sp.las.points) == int(((x >= xmin) & (x < xmax)).sum())
        assert float(np.asarray(sp.las.x).max()) < 5.0


def test_centring_is_lossless(tmp_path):
    las = make_edge_las()
    x = np.asarray(las.x)
    paths = write_subplots(split_into_subplots(las, 10.0), tmp_path, "edge")
    manifest = json.loads((tmp_path / "edge_subplots.json").read_text())
    for p, m in zip(paths, manifest):
        back = laspy.read(p)
        xmin, xmax = m["bounds"][:2]
        expected = x[(x >= xmin) & (x < xmax)]
        # Shifting back reproduces the stored coordinates to float precision, not just to the scale.
        np.testing.assert_allclose(np.sort(np.asarray(back.x) + m["center"][0]), np.sort(expected), atol=1e-9)


def test_rectangular_size_origin_and_min_points():
    las = make_las()
    subplots = split_into_subplots(las, (12.5, 25.0), origin=(X0, Y0))
    assert sorted(sp.index for sp in subplots) == [(0, 0), (1, 0)]
    assert split_into_subplots(las, 10.0, min_points=10**6) == []
    with pytest.raises(ValueError):
        split_into_subplots(las, 0)


def test_viewpoint_center_is_the_default_and_leaves_z_alone():
    las = make_las()
    subplots = split_into_subplots(las, 10.0)
    assert all(sp.offset[2] == 0.0 for sp in subplots)
    assert all(sp.offset[:2] == sp.center for sp in subplots)
    assert all(sp.diagnosis is None for sp in subplots)


def test_viewpoint_clear_moves_the_origin_above_the_ground():
    # Ground sloping away from z=0, so the tile centre's Z=0 is below the surface.
    rng = np.random.default_rng(0)
    n = 40000
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([X0, Y0, 0.0])
    las = laspy.LasData(header)
    x = rng.uniform(0, 20, n)
    las.x, las.y = X0 + x, Y0 + rng.uniform(0, 20, n)
    las.z = 2.0 + 0.05 * x  # ground 2 m above the origin's Z
    # min_points drops the slivers made by points sitting exactly on the far edge.
    subplots = split_into_subplots(las, 10.0, min_points=100, viewpoint="clear", step=2.0,
                                   canvas_size=(150, 180), angular_res=(2.0, 2.0), cell=1.0)
    assert len(subplots) == 4
    for sp in subplots:
        assert sp.diagnosis is not None
        assert sp.offset[2] > 2.0  # lifted to above the ground, unlike the default
        assert sp.diagnosis.height_above_ground > 0
        assert "under_ground" not in sp.diagnosis.issues


def test_viewpoint_explicit_position_and_diagnose_flag():
    las = make_las()
    sp = split_into_subplots(las, 25.0, viewpoint=(X0 + 5.0, Y0 + 5.0, 10.0))[0]
    assert sp.offset == pytest.approx((X0 + 5.0, Y0 + 5.0, 10.0))
    assert sp.diagnosis is None  # an explicit position is not diagnosed unless asked

    diagnosed = split_into_subplots(las, 25.0, diagnose=True,
                                    canvas_size=(150, 180), angular_res=(2.0, 2.0), cell=1.0)[0]
    assert diagnosed.offset[2] == 0.0 and diagnosed.diagnosis is not None


def test_write_and_read_back(tmp_path):
    las = make_las()
    paths = write_subplots(split_into_subplots(las, 10.0), tmp_path, "plot")
    manifest = json.loads((tmp_path / "plot_subplots.json").read_text())
    assert [m["file"] for m in manifest] == [p.name for p in paths]
    total = 0
    for p, m in zip(paths, manifest):
        back = laspy.read(p)
        total += len(back.points)
        assert len(back.points) == m["n_points"]
        assert np.abs(np.asarray(back.x)).max() <= 5 + 1e-3
        assert "label" in back.point_format.dimension_names
    assert total == len(las.points)
