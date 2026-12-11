#!/usr/bin/env python3
"""
scan3d.py — Command-Line Interface for LiDAR Particle Scanner Pro
=================================================================
Usage examples:
  # 1. Single photo -> 3D LiDAR Particle World + 2D LiDAR Scan PNG + PLY:
  python scan3d.py my_photo.jpg -o my_world_3d.html --export-ply my_world.ply --export-scan ./scans_2d

  # 2. Multiple photos from different angles of the same place (2, 3, 5, 10+ photos!):
  python scan3d.py angle1.jpg angle2.jpg angle3.jpg angle4.jpg -o place_360.html --export-ply place_360.ply

  # 3. Entire folder of photos of a room / street / building:
  python scan3d.py ./room_photos/ -o room_3d.html --quality ultra
"""

import argparse
import glob
import os
import sys
from typing import List

from scanner_engine.pipeline import run_particle_scanner_pipeline

# Windows consoles default to cp1252; keep Arabic/emoji console output safe.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(inputs: List[str]) -> List[str]:
    paths: List[str] = []
    for item in inputs:
        if os.path.isdir(item):
            for fname in sorted(os.listdir(item)):
                if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTS:
                    paths.append(os.path.join(item, fname))
        elif any(ch in item for ch in ("*", "?", "[")):
            for g in sorted(glob.glob(item)):
                if os.path.isfile(g) and os.path.splitext(g)[1].lower() in SUPPORTED_EXTS:
                    paths.append(g)
        elif os.path.isfile(item):
            paths.append(item)
        else:
            print(f"[Warning] Skipping missing path: {item}", file=sys.stderr)
    # Deduplicate preserving order
    seen = set()
    unique = []
    for p in paths:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            unique.append(p)
    return unique


def main():
    parser = argparse.ArgumentParser(
        description="LiDAR Particle Scanner Pro — Convert 1 or N multi-angle photos into a navigable 3D LiDAR Particle World (.html + .ply + .png)."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more image files, glob patterns, or a directory containing multi-angle photos of a place.",
    )
    parser.add_argument(
        "-o", "--output",
        default="output_world_3d.html",
        help="Output standalone interactive 3D WebGL2 HTML file path (default: output_world_3d.html).",
    )
    parser.add_argument(
        "--export-ply",
        default=None,
        help="Optional output path for binary metric 3D point cloud (.ply).",
    )
    parser.add_argument(
        "--export-scan",
        default=None,
        help="Optional directory to save 2D LiDAR particle-scan PNG image(s).",
    )
    parser.add_argument(
        "--style",
        choices=["lidar_cyan", "hybrid_cyber", "true_rgb"],
        default="lidar_cyan",
        help="Particle visual style: 'lidar_cyan' (default iconic black-void cyan/silver LiDAR), 'hybrid_cyber', or 'true_rgb'.",
    )
    parser.add_argument(
        "--gap-mode",
        choices=["full_360", "smart_fill", "none"],
        default="full_360",
        help="Gap & blind-spot completion mode: 'full_360' (default full de-occlusion + 360 surround), 'smart_fill', or 'none'.",
    )
    parser.add_argument(
        "--quality",
        choices=["fast", "balanced", "ultra"],
        default="balanced",
        help="Reconstruction resolution & particle budget (default: balanced).",
    )
    parser.add_argument(
        "--angles",
        default=None,
        help="Optional comma-separated fallback yaw angles in degrees (e.g. '0,90,180,270') if views have zero overlap.",
    )

    args = parser.parse_args()
    img_paths = collect_images(args.inputs)
    if not img_paths:
        parser.error("No valid image files found in the specified inputs.")

    manual_yaws = None
    if args.angles:
        manual_yaws = [float(x.strip()) for x in args.angles.split(",") if x.strip()]

    print(f"=== LiDAR Particle Scanner Pro | Processing {len(img_paths)} image(s) ===")
    res = run_particle_scanner_pipeline(
        image_paths=img_paths,
        out_html_path=args.output,
        out_ply_path=args.export_ply,
        out_scan_2d_dir=args.export_scan,
        style_mode=args.style,
        gap_mode=args.gap_mode,
        quality=args.quality,
        manual_yaw_deg=manual_yaws,
    )

    print("\n=== Scan Summary ===")
    print(f"  Views fused          : {res.num_views}")
    print(f"  Total 3D particles   : {res.total_particles:,}")
    print(f"    - Direct scan      : {res.orig_particles:,}")
    print(f"    - Gap/360° filled  : {res.hallucinated_particles:,}")
    print(f"  Interactive 3D HTML  : {os.path.abspath(res.html_path)}")
    if res.ply_path:
        print(f"  Metric 3D PLY        : {os.path.abspath(res.ply_path)}")
    if res.scan_2d_paths:
        print(f"  2D LiDAR Scan PNGs   : {len(res.scan_2d_paths)} saved in {os.path.abspath(args.export_scan)}")
    print(f"  Elapsed time         : {res.elapsed_sec:.2f}s")


if __name__ == "__main__":
    main()
