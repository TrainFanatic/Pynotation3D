"""Command line: ``pynotation3d viewpoint``, ``subplots``, ``project`` and ``backproject``."""
import argparse
from pathlib import Path

from .backproject import backproject_annotation
from .project import project_point_cloud
from .subplots import split_into_subplots, write_subplots
from .viewpoint import diagnose_viewpoint, find_clear_viewpoint


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pynotation3d")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("subplots", help="split a LAS into square subplots, each centred on (0, 0)")
    s.add_argument("las")
    s.add_argument("out_dir")
    s.add_argument("--size", type=float, nargs="+", default=[10.0], metavar="M",
                   help="tile side in metres, or X and Y sides (default: 10)")
    s.add_argument("--origin", type=float, nargs=2, metavar=("X", "Y"),
                   help="grid corner (default: the cloud's X/Y minimum)")
    s.add_argument("--min-points", type=int, default=1, help="leave out tiles with fewer points")
    s.add_argument("--viewpoint", choices=["center", "clear"], default="center",
                   help="center: tile centre with Z unchanged (default); clear: search for an unobstructed viewpoint")
    s.add_argument("--instrument-height", type=float, default=None, metavar="M",
                   help="height above the local ground for a searched viewpoint (default 1.5)")
    s.add_argument("--min-clearance", type=float, default=None, metavar="M",
                   help="distance to the nearest point a searched viewpoint should reach (default 0.5)")
    s.add_argument("--diagnose", action="store_true", help="also diagnose the tile-centre viewpoint")

    v = sub.add_parser("viewpoint", help="report whether a point cloud can be projected from a given centre")
    v.add_argument("las")
    v.add_argument("--at", type=float, nargs=3, metavar=("X", "Y", "Z"), default=[0.0, 0.0, 0.0],
                   help="viewpoint to test, in the cloud's coordinates (default: the origin)")
    v.add_argument("--find-clear", action="store_true", help="search for a better viewpoint and report that instead")
    v.add_argument("--instrument-height", type=float, default=None, metavar="M")
    v.add_argument("--step", type=float, default=1.0, metavar="M", help="candidate spacing when searching")

    p = sub.add_parser("project", help="classify with FuelDeep3D and write the four 2D projections")
    p.add_argument("las")
    p.add_argument("out_dir")
    p.add_argument("--method", choices=["full", "fast"], default="full",
                   help="full: TLS-SphereMap GPU features + projection; fast: CPU projection of the PNG channels only")
    p.add_argument("--fueldeep3d-dir", help="FuelDeep3D extdata/python directory")
    p.add_argument("--model", help="FuelDeep3D model checkpoint (default: bundled model)")
    p.add_argument("--res", type=float, default=0.2, help="angular resolution, degrees per pixel")
    p.add_argument("--recenter", action="store_true", help="project around the X/Y midpoint (off-centre crops)")
    p.add_argument("--overwrite", action="store_true", help="recompute existing intermediate outputs")

    b = sub.add_parser("backproject", help="map an annotated projection back onto the points")
    b.add_argument("annotation")
    b.add_argument("projection", help="*_projection.json or the project output directory")
    b.add_argument("label_map", help="dataset name in TLS-SphereMap's label_maps.json")
    b.add_argument("-o", "--out", help="output LAS")
    b.add_argument("--tolerance", type=int, default=3)
    b.add_argument("--drop-void", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "subplots":
        if len(args.size) not in (1, 2):
            parser.error("--size takes one or two values")
        size = args.size[0] if len(args.size) == 1 else tuple(args.size)
        extra = {k: v for k, v in [("instrument_height", args.instrument_height),
                                   ("min_clearance", args.min_clearance)] if v is not None}
        subplots = split_into_subplots(
            args.las, size, origin=args.origin, min_points=args.min_points,
            viewpoint=args.viewpoint, diagnose=args.diagnose, **extra,
        )
        paths = write_subplots(subplots, args.out_dir, Path(args.las).stem)
        flagged = [sp for sp in subplots if sp.diagnosis and sp.diagnosis.issues]
        print(f"Wrote {len(paths)} subplots to {args.out_dir}")
        for sp in flagged:
            print(f"  {sp.index}: {', '.join(sp.diagnosis.issues)}")
    elif args.command == "viewpoint":
        if args.find_clear:
            extra = {} if args.instrument_height is None else {"instrument_height": args.instrument_height}
            found = find_clear_viewpoint(args.las, step=args.step, **extra)
            print(f"searched {found.n_candidates} candidates"
                  + (" (none met the clearance requirement)" if found.fallback else ""))
            print(found.diagnosis)
        else:
            print(diagnose_viewpoint(args.las, tuple(args.at)))
    elif args.command == "project":
        outputs = project_point_cloud(
            args.las, args.out_dir, method=args.method,
            fueldeep3d_dir=args.fueldeep3d_dir, model_path=args.model,
            h_res=args.res, v_res=args.res, recenter=args.recenter, overwrite=args.overwrite,
        )
        print(f"Wrote {outputs.metadata}")
    else:
        outputs = backproject_annotation(
            args.annotation, args.projection, args.label_map, args.out,
            tolerance=args.tolerance, drop_void=args.drop_void,
        )
        print(f"Wrote {outputs.las}; points per class: {outputs.class_counts}")


if __name__ == "__main__":
    main()
