"""Diagnose and repair the point a projection is taken from.

The projection measures every point's azimuth and elevation from the coordinate
origin, so the origin is the virtual scanner. A subplot's tile centre is chosen
geometrically, which can put that viewpoint under the terrain, above the canopy,
or inside a trunk; each ruins the image, because every pixel keeps the point
nearest the viewpoint.

Use ``diagnose_viewpoint`` to test a viewpoint, ``find_clear_viewpoint`` to
search for a better one, and ``shift_to_viewpoint`` to move a cloud onto it.
"""
from dataclasses import dataclass, field
from pathlib import Path

import laspy
import numpy as np

from . import fast_projection
from . import _deps

CANVAS_SIZE = (1500, 1800)  # pixels, as used for the annotation images
ANGULAR_RES = (0.2, 0.2)  # degrees per pixel (vertical, horizontal)
INSTRUMENT_HEIGHT = 1.5  # m above ground, roughly a survey tripod
CLEARANCE_RADIUS = 0.5  # m; a point this close counts as being inside something
NEAR_RANGE = 1.0  # m; pixels filled from closer than this are a surface in your face
MAX_NEAR_FRACTION = 0.2  # more than this fraction of filled pixels being near means occluded
MIN_HEIGHT = 0.2  # m above ground, below which the viewpoint counts as under the ground
MAX_HEIGHT = 5.0  # m above ground, above which it is no longer a ground-level view


def _as_xyz(las):
    """Accept a LAS/LAZ path, a ``laspy.LasData`` or an (N, 3) array."""
    if isinstance(las, (str, Path)):
        las = laspy.read(las)
    if isinstance(las, laspy.LasData):
        return np.c_[las.x, las.y, las.z].astype(np.float64)
    xyz = np.asarray(las, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected an (N, 3) array of coordinates, got shape {xyz.shape}")
    return xyz


def spherical_coords(xyz, viewpoint=(0.0, 0.0, 0.0)):
    """Azimuth and elevation in degrees, and range in metres, as seen from ``viewpoint``.

    Mirrors TLS-SphereMap's ``tools/preprocess_point_cloud.add_angle_range_to_df``
    (and the ``calculate_zenith_angles`` it calls), computed on arrays so a
    viewpoint can be scored without building a DataFrame.
    """
    rel = np.asarray(xyz, dtype=np.float64) - np.asarray(viewpoint, dtype=np.float64)
    azimuth = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    azimuth = np.where(azimuth < 0, 360 + azimuth, azimuth)
    rangemeter = np.linalg.norm(rel, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        zenith = np.degrees(np.arccos(np.divide(rel[:, 2], rangemeter, where=rangemeter != 0)))
    zenith[rangemeter == 0] = 0
    return azimuth, 90 - zenith, rangemeter


def ground_height(xyz, at, *, cell=0.5, quantile=0.05):
    """Estimate the terrain height at XY positions ``at``.

    Grids the XY plane into ``cell``-sized squares and takes a low quantile of Z
    in each, then gives every query position the value of the nearest square that
    holds any point, so gaps in the cloud are filled from their surroundings.
    This is the approach FuelDeep3D's ``estimate_ground_z`` uses (see
    ``classify.py``), implemented here so splitting subplots does not require
    FuelDeep3D to be installed.

    On sloping ground the estimate is biased low, because each square's quantile
    sits near the bottom of the slope across that square: expect roughly
    ``cell * slope / 2`` too low, about 0.25 m for a 1 m square on a 1:2 slope.
    Use a smaller ``cell`` on steep terrain. TLS-SphereMap's
    ``tools/classify_ground_csf.py`` (cloth simulation filter) handles slopes
    better but needs the ``CSF`` package, which this environment does not have.

    Args:
        xyz: (N, 3) coordinates, a LAS path or a ``laspy.LasData``.
        at: (M, 2) or (M, 3) query positions; only X and Y are used.
        cell: Grid square side in metres.
        quantile: Quantile of Z taken as ground in each square.

    Returns:
        (M,) array of ground heights.
    """
    from scipy.spatial import cKDTree

    xyz = _as_xyz(xyz)
    at = np.atleast_2d(np.asarray(at, dtype=np.float64))[:, :2]
    if len(xyz) == 0:
        raise ValueError("cannot estimate ground height from an empty point cloud")

    x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
    ix = np.floor((xyz[:, 0] - x0) / cell).astype(np.int64)
    iy = np.floor((xyz[:, 1] - y0) / cell).astype(np.int64)
    keys, inverse = np.unique(np.c_[ix, iy], axis=0, return_inverse=True)
    inverse = inverse.ravel()

    # Per-square quantile of Z, by sorting on (square, z) and indexing into each run.
    order = np.lexsort((xyz[:, 2], inverse))
    groups, zs = inverse[order], xyz[order, 2]
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    counts = np.diff(np.r_[starts, len(groups)])
    cell_z = zs[starts + np.floor(quantile * (counts - 1)).astype(np.int64)]

    centres = np.c_[x0 + (keys[:, 0] + 0.5) * cell, y0 + (keys[:, 1] + 0.5) * cell]
    _, nearest = cKDTree(centres).query(at)
    return cell_z[nearest]


@dataclass
class ViewpointDiagnosis:
    """What a projection taken from ``viewpoint`` would look like."""

    viewpoint: tuple
    clearance: float  # distance to the nearest point
    n_within_clearance: int  # points closer than clearance_radius
    ground_z: float
    height_above_ground: float
    near_fraction: float  # filled pixels whose point is closer than near_range
    occupied_fraction: float  # pixels of the canvas that receive any point
    visible_pixels: int  # filled pixels showing something further than near_range
    issues: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.issues

    def __str__(self):
        state = "ok" if self.ok else ", ".join(self.issues)
        x, y, z = self.viewpoint
        return (f"viewpoint ({x:.2f}, {y:.2f}, {z:.2f}): {state}\n"
                f"  {self.height_above_ground:+.2f} m above ground (ground at z={self.ground_z:.2f})\n"
                f"  nearest point {self.clearance:.3f} m away, {self.n_within_clearance:,} within reach\n"
                f"  {100 * self.occupied_fraction:.1f}% of the image filled, "
                f"{100 * self.near_fraction:.1f}% of it closer than near range, "
                f"{self.visible_pixels:,} usable pixels")


def _pixel_stats(xyz, viewpoint, canvas_size, angular_res, near_range):
    """Occupied-pixel counts for a viewpoint, using the projection's own pixel rule."""
    preprocess = _deps.tls_module("tools.preprocess_point_cloud")
    azimuth, elevation, rangemeter = spherical_coords(xyz, viewpoint)
    x_pix, y_pix = preprocess.map_angle_to_pixel(azimuth, elevation, canvas_size, angular_res)
    winners, pixels = fast_projection.nearest_point_per_pixel(x_pix, y_pix, rangemeter, canvas_size[1])
    won_range = rangemeter[winners]
    near = int((won_range < near_range).sum())
    return len(pixels), near, len(pixels) - near


def diagnose_viewpoint(
    las,
    viewpoint=(0.0, 0.0, 0.0),
    *,
    clearance_radius=CLEARANCE_RADIUS,
    near_range=NEAR_RANGE,
    max_near_fraction=MAX_NEAR_FRACTION,
    min_height=MIN_HEIGHT,
    max_height=MAX_HEIGHT,
    canvas_size=CANVAS_SIZE,
    angular_res=ANGULAR_RES,
    cell=0.5,
    quantile=0.05,
):
    """Report whether ``viewpoint`` is a usable place to project from.

    Flags four issues: ``under_ground`` and ``above_canopy`` from the viewpoint's
    height over the local terrain, ``inside_object`` when a point lies within
    ``clearance_radius``, and ``occluded`` when more than ``max_near_fraction`` of
    the filled image is closer than ``near_range``.

    Args:
        las: LAS/LAZ path, ``laspy.LasData`` or (N, 3) coordinates.
        viewpoint: (x, y, z) to project from, in the cloud's own coordinates.
        clearance_radius: A point closer than this means the viewpoint is inside something.
        near_range: Pixels filled from closer than this count as a surface in your face.
        max_near_fraction: Fraction of filled pixels allowed to be near before flagging.
        min_height, max_height: Allowed height above the local ground.
        canvas_size, angular_res: Projection geometry, matching ``project_point_cloud``.
        cell, quantile: Passed to ``ground_height``.

    Returns:
        ViewpointDiagnosis.
    """
    xyz = _as_xyz(las)
    viewpoint = tuple(float(v) for v in viewpoint)
    if len(xyz) == 0:
        raise ValueError("cannot diagnose a viewpoint against an empty point cloud")

    distances = np.linalg.norm(xyz - np.asarray(viewpoint), axis=1)
    clearance = float(distances.min())
    n_within = int((distances <= clearance_radius).sum())

    ground_z = float(ground_height(xyz, [viewpoint[:2]], cell=cell, quantile=quantile)[0])
    above_ground = viewpoint[2] - ground_z

    occupied, near, visible = _pixel_stats(xyz, viewpoint, canvas_size, angular_res, near_range)
    total = canvas_size[0] * canvas_size[1]
    near_fraction = near / occupied if occupied else 0.0

    issues = []
    if above_ground < min_height:
        issues.append("under_ground")
    elif above_ground > max_height:
        # Only the height over the ground is tested. Being above every point is
        # normal over bare ground and says nothing on its own.
        issues.append("above_canopy")
    if clearance < clearance_radius:
        issues.append("inside_object")
    if near_fraction > max_near_fraction:
        issues.append("occluded")

    return ViewpointDiagnosis(
        viewpoint=viewpoint,
        clearance=clearance,
        n_within_clearance=n_within,
        ground_z=ground_z,
        height_above_ground=float(above_ground),
        near_fraction=float(near_fraction),
        occupied_fraction=occupied / total,
        visible_pixels=visible,
        issues=issues,
    )


@dataclass
class Viewpoint:
    """A viewpoint chosen by ``find_clear_viewpoint``."""

    position: tuple
    diagnosis: ViewpointDiagnosis
    n_candidates: int
    fallback: bool  # no candidate met min_clearance, so this is the least bad

    @property
    def issues(self):
        return self.diagnosis.issues


def find_clear_viewpoint(
    las,
    *,
    bounds=None,
    step=1.0,
    instrument_height=INSTRUMENT_HEIGHT,
    min_clearance=CLEARANCE_RADIUS,
    n_finalists=5,
    near_range=NEAR_RANGE,
    canvas_size=CANVAS_SIZE,
    angular_res=ANGULAR_RES,
    cell=0.5,
    quantile=0.05,
    **diagnosis_kwargs,
):
    """Search for a viewpoint with a clear view, at a fixed height above the ground.

    Candidates sit on a ``step`` grid inside ``bounds``, each placed
    ``instrument_height`` above the local terrain. They are ranked by distance to
    the nearest point, then the ``n_finalists`` best are scored by how many pixels
    actually show something further away than ``near_range``, and the highest
    score wins. Ranking first and projecting only the finalists keeps this to
    seconds rather than a full projection per candidate.

    If no candidate reaches ``min_clearance``, the best one is still returned with
    ``fallback=True`` and the reason in its diagnosis, so a crowded subplot is
    flagged rather than dropped.

    Args:
        las: LAS/LAZ path, ``laspy.LasData`` or (N, 3) coordinates.
        bounds: (xmin, xmax, ymin, ymax) to search in; default the cloud's extent,
            which keeps the viewpoint inside a subplot.
        step: Spacing of candidate positions in metres.
        instrument_height: Height above the local ground for every candidate.
        min_clearance: Distance to the nearest point a candidate should reach.
        n_finalists: How many of the clearest candidates get the visibility score.
        near_range, canvas_size, angular_res, cell, quantile: As for ``diagnose_viewpoint``.
        **diagnosis_kwargs: Passed to the final ``diagnose_viewpoint`` call.

    Returns:
        Viewpoint.
    """
    from scipy.spatial import cKDTree

    xyz = _as_xyz(las)
    if len(xyz) == 0:
        raise ValueError("cannot search for a viewpoint in an empty point cloud")
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")

    if bounds is None:
        bounds = (xyz[:, 0].min(), xyz[:, 0].max(), xyz[:, 1].min(), xyz[:, 1].max())
    xmin, xmax, ymin, ymax = bounds
    # Candidates at square centres, so they stay inside the bounds.
    xs = np.arange(xmin + step / 2, xmax, step) if xmax - xmin > step else [(xmin + xmax) / 2]
    ys = np.arange(ymin + step / 2, ymax, step) if ymax - ymin > step else [(ymin + ymax) / 2]
    grid = np.array([(x, y) for y in ys for x in xs], dtype=np.float64)

    z = ground_height(xyz, grid, cell=cell, quantile=quantile) + instrument_height
    candidates = np.c_[grid, z]

    clearances, _ = cKDTree(xyz).query(candidates)

    ranked = np.argsort(-clearances)[:max(1, n_finalists)]
    best, best_score = None, None
    for i in ranked:
        _, _, visible = _pixel_stats(xyz, candidates[i], canvas_size, angular_res, near_range)
        if best_score is None or visible > best_score:
            best, best_score = int(i), visible

    position = tuple(float(v) for v in candidates[best])
    diagnosis = diagnose_viewpoint(
        xyz, position, near_range=near_range, canvas_size=canvas_size, angular_res=angular_res,
        cell=cell, quantile=quantile, **diagnosis_kwargs,
    )
    fallback = bool(clearances[best] < min_clearance)
    if fallback:
        diagnosis.issues.append(
            f"no_clear_viewpoint (best clearance {clearances[best]:.2f} m < {min_clearance} m)"
        )
    return Viewpoint(position=position, diagnosis=diagnosis, n_candidates=len(candidates), fallback=fallback)


def shift_to_viewpoint(las, viewpoint):
    """Return a copy of ``las`` shifted so ``viewpoint`` sits at the origin.

    The shift is lossless: only the header offsets change, the stored integer
    coordinates are copied unchanged.
    """
    from .subplots import shifted_copy

    if isinstance(las, (str, Path)):
        las = laspy.read(las)
    return shifted_copy(las, np.ones(len(las.points), dtype=bool), viewpoint)
