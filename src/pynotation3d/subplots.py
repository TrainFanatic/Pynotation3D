"""Split a large plot into square subplots, each centred on the origin."""
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np


@dataclass
class Subplot:
    las: laspy.LasData  # points of this subplot, shifted so the viewpoint is at the origin
    index: tuple  # (column, row) of the tile in the grid, from the grid origin
    center: tuple  # (x, y) tile centre in the input's coordinates
    bounds: tuple  # (xmin, xmax, ymin, ymax) of the tile in the input's coordinates
    offset: tuple = (0.0, 0.0, 0.0)  # (x, y, z) subtracted from the points; add it back to undo
    diagnosis: object = None  # ViewpointDiagnosis, when a viewpoint was chosen or checked


def shifted_copy(las, mask, offset):
    """Copy the masked points into a new LasData with ``offset`` (x, y, z) subtracted.

    Only the header offsets change; the stored integer coordinates are copied as
    they are, so the shift is lossless and cannot overflow.
    """
    header = copy.deepcopy(las.header)
    header.offsets = las.header.offsets - np.asarray(offset, dtype=np.float64)
    points = las.points[mask].copy()
    points.offsets = header.offsets
    sub = laspy.LasData(header, points=points)
    sub.update_header()
    return sub


def _tile_index(values, start, size):
    """Tile index of each value, consistent with the bounds ``start + i * size``.

    ``floor((v - start) / size)`` alone can disagree with those bounds for values
    on a tile edge, where the two expressions round differently.
    """
    i = np.floor((values - start) / size).astype(np.int64)
    i[values < start + i * size] -= 1
    i[values >= start + (i + 1) * size] += 1
    return i


def _tile_viewpoint(viewpoint, sub_las, cx, cy, diagnose, viewpoint_kwargs):
    """Resolve the ``viewpoint`` argument for one tile into an (offset, diagnosis) pair.

    ``sub_las`` is the tile already shifted to its centre, so a viewpoint is
    searched for and reported in tile-local coordinates and then folded into the
    offset from the input's coordinates.
    """
    from . import viewpoint as vp

    base = np.array([cx, cy, 0.0])
    if viewpoint == "center":
        local = (0.0, 0.0, 0.0)
        diagnosis = vp.diagnose_viewpoint(sub_las, local, **viewpoint_kwargs) if diagnose else None
    elif viewpoint == "clear":
        found = vp.find_clear_viewpoint(sub_las, **viewpoint_kwargs)
        local, diagnosis = found.position, found.diagnosis
    elif callable(viewpoint):
        local = tuple(float(v) for v in viewpoint(sub_las))
        diagnosis = vp.diagnose_viewpoint(sub_las, local, **viewpoint_kwargs) if diagnose else None
    else:
        # An explicit position, given in the input's coordinates.
        local = tuple(np.asarray(viewpoint, dtype=np.float64) - base)
        diagnosis = vp.diagnose_viewpoint(sub_las, local, **viewpoint_kwargs) if diagnose else None
    return tuple(base + np.asarray(local, dtype=np.float64)), diagnosis


def split_into_subplots(las, size=10.0, *, origin=None, min_points=1,
                        viewpoint="center", diagnose=False, **viewpoint_kwargs):
    """Split a point cloud into a grid of square subplots, each centred on (0, 0).

    The grid covers the X/Y extent of the cloud; height is unlimited. Each point
    goes to exactly one tile (tiles are half-open, [xmin, xmax) x [ymin, ymax)).
    Edge tiles may be partly empty.

    Args:
        las: LAS/LAZ path or ``laspy.LasData``.
        size: Tile side in metres, or ``(size_x, size_y)``.
        origin: (x, y) corner of the grid (default: the cloud's X/Y minimum).
            Use it to align the grid to a plot layout or the scanner position.
        min_points: Tiles with fewer points are left out.
        viewpoint: Where each tile's projection origin goes.
            ``"center"`` (default) puts it at the tile centre with Z unchanged,
            which is the original behaviour; note that this often lands under the
            terrain or above the canopy (see ``pynotation3d.viewpoint``).
            ``"clear"`` searches each tile with ``find_clear_viewpoint``.
            A callable receives the centred tile and returns a local (x, y, z).
            An (x, y, z) tuple is taken in the input's own coordinates.
        diagnose: Also run ``diagnose_viewpoint`` when ``viewpoint`` is not
            ``"clear"`` (which always diagnoses), to fill ``Subplot.diagnosis``.
        **viewpoint_kwargs: Passed to ``find_clear_viewpoint`` or ``diagnose_viewpoint``.

    Returns:
        List of ``Subplot``, ordered by row then column.
    """
    if not isinstance(las, laspy.LasData):
        las = laspy.read(las)
    size_x, size_y = (size, size) if np.isscalar(size) else size
    if size_x <= 0 or size_y <= 0:
        raise ValueError(f"size must be positive, got {size}")
    x, y = np.asarray(las.x), np.asarray(las.y)
    x0, y0 = (x.min(), y.min()) if origin is None else origin

    col = _tile_index(x, x0, size_x)
    row = _tile_index(y, y0, size_y)
    keys, inverse = np.unique(np.c_[row, col], axis=0, return_inverse=True)
    inverse = inverse.ravel()

    subplots = []
    for k, (r, c) in enumerate(keys):
        mask = inverse == k
        if mask.sum() < min_points:
            continue
        xmin, ymin = x0 + c * size_x, y0 + r * size_y
        cx, cy = xmin + size_x / 2, ymin + size_y / 2
        sub = shifted_copy(las, mask, (cx, cy, 0.0))

        offset, diagnosis = (cx, cy, 0.0), None
        if viewpoint != "center" or diagnose:
            offset, diagnosis = _tile_viewpoint(viewpoint, sub, cx, cy, diagnose, viewpoint_kwargs)
            if tuple(offset) != (cx, cy, 0.0):
                # Re-shift from the input cloud, so the stored integers stay exact.
                sub = shifted_copy(las, mask, offset)

        subplots.append(Subplot(
            las=sub,
            index=(int(c), int(r)),
            center=(float(cx), float(cy)),
            bounds=(float(xmin), float(xmin + size_x), float(ymin), float(ymin + size_y)),
            offset=tuple(float(v) for v in offset),
            diagnosis=diagnosis,
        ))
    return subplots


def write_subplots(subplots, out_dir, stem):
    """Write each subplot to ``out_dir/<stem>_c<col>_r<row>.las`` plus ``<stem>_subplots.json``.

    The JSON lists each file with its tile index, bounds, point count, the
    (x, y, z) offset subtracted from the points (add it back to return to the
    input's coordinates) and any viewpoint issues. Returns the list of LAS paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, manifest = [], []
    for sp in subplots:
        path = out_dir / f"{stem}_c{sp.index[0]:03d}_r{sp.index[1]:03d}.las"
        sp.las.write(path)
        paths.append(path)
        manifest.append({
            "file": path.name,
            "index": list(sp.index),
            "center": list(sp.center),
            "bounds": list(sp.bounds),
            "n_points": len(sp.las.points),
            "offset": list(sp.offset),
            "viewpoint_issues": list(sp.diagnosis.issues) if sp.diagnosis else [],
        })
    (out_dir / f"{stem}_subplots.json").write_text(json.dumps(manifest, indent=2))
    return paths
