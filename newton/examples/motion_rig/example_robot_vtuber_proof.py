# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""10-second Robot <-> VTuber bidirectional motion transfer proof.

Demonstrates:
1. Sparse artist-authored beat cues -> spring-damped biological MotionClip (24 fps, 10 s),
2. Transfer onto a Newton articulated humanoid robot (FK + analytical IKSolver),
3. Export to NPZ + JSON motion cache ready for VRM VTuber playback in Blender.

Run:
    python -m newton.examples.motion_rig.example_robot_vtuber_proof --out /path/to/out
"""

from __future__ import annotations

import argparse
from pathlib import Path

from newton.motion_rig import (
    BeatCue,
    author_motion_clip,
    save_motion_cache,
    transfer_clip_through_newton_robot,
)


def run_proof(out_dir: Path, device: str = "cpu", robot_scale: float = 1.0, use_ik: bool = True) -> dict[str, float]:
    cues = [
        BeatCue(time=0.0, pose="neutral", gaze_yaw=0.0, gaze_pitch=0.0),
        BeatCue(time=1.2, pose="lean_in", gaze_yaw=0.18, gaze_pitch=-0.04, stiffness=12.0, damping_ratio=0.70),
        BeatCue(time=3.0, pose="point_right", gaze_yaw=-0.28, gaze_pitch=0.02, stiffness=14.0, damping_ratio=0.65),
        BeatCue(time=4.8, pose="slam_desk", gaze_yaw=0.0, gaze_pitch=0.08, stiffness=16.0, damping_ratio=0.60, desk_contact=1.0),
        BeatCue(time=6.4, pose="arms_up", gaze_yaw=0.05, gaze_pitch=-0.16, stiffness=13.0, damping_ratio=0.68),
        BeatCue(time=8.0, pose="shrug", gaze_yaw=-0.12, gaze_pitch=0.0, stiffness=10.5, damping_ratio=0.75),
        BeatCue(time=9.2, pose="neutral", gaze_yaw=0.0, gaze_pitch=0.0, stiffness=9.0, damping_ratio=0.85),
    ]
    authored = author_motion_clip(cues, duration=10.0, fps=24.0, seed=42)
    transferred, metrics = transfer_clip_through_newton_robot(
        authored,
        robot_scale=robot_scale,
        use_ik=use_ik,
        device=device,
    )
    npz_path, manifest_path = save_motion_cache(transferred, out_dir)
    print(f"Saved motion cache: {npz_path} ({npz_path.stat().st_size} bytes)")
    print(f"Saved manifest:     {manifest_path}")
    print(f"Transfer metrics:   {metrics}")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 10s Robot <-> VTuber motion proof")
    parser.add_argument("--out", type=Path, default=Path("motion_proof_10s"), help="Output directory for NPZ + JSON")
    parser.add_argument("--device", default="cpu", help="Warp device (cpu or cuda:0)")
    parser.add_argument("--scale", type=float, default=1.0, help="Target humanoid robot morphology scale")
    parser.add_argument("--no-ik", action="store_true", help="Disable Newton IKSolver refinement")
    args = parser.parse_args()
    run_proof(args.out, device=args.device, robot_scale=args.scale, use_ik=not args.no_ik)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
