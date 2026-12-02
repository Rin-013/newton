# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Robot <-> VTuber bidirectional motion rig."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from newton.motion_rig import (
    CANONICAL_JOINT_NAMES,
    JOINT_INDEX,
    VRM_BONE_MAP,
    BeatCue,
    author_motion_clip,
    load_motion_cache,
    save_motion_cache,
    transfer_clip_through_newton_robot,
)


def _sample_cues() -> list[BeatCue]:
    return [
        BeatCue(time=0.0, pose="neutral", gaze_yaw=0.0, gaze_pitch=0.0),
        BeatCue(time=0.5, pose="point_right", gaze_yaw=-0.25, gaze_pitch=0.0),
        BeatCue(time=1.2, pose="slam_desk", gaze_yaw=0.0, gaze_pitch=0.08, desk_contact=1.0),
        BeatCue(time=1.8, pose="arms_up", gaze_yaw=0.15, gaze_pitch=-0.12),
    ]


def test_authoring_and_npz_json_roundtrip(tmp_path: Path) -> None:
    clip = author_motion_clip(_sample_cues(), duration=2.0, fps=24.0, seed=7)
    assert len(clip.times) == 49
    assert clip.joint_local_quat.shape == (49, len(CANONICAL_JOINT_NAMES), 4)
    assert clip.expressions is not None and clip.expressions.shape == (49, 2)
    assert clip.contacts is not None and clip.contacts.shape == (49, 3)

    # Verify vestibulo-ocular coupling: eyes lead head right after gaze cue at t=0.5s
    frame_after_cue = 14  # ~0.58s
    eye_q = clip.joint_local_quat[frame_after_cue, JOINT_INDEX["left_eye"]]
    assert np.linalg.norm(eye_q[:3]) > 1e-3, "Expected non-zero eye lead rotation after gaze cue"

    npz_path, manifest_path = save_motion_cache(clip, tmp_path)
    assert npz_path.exists() and manifest_path.exists()

    reloaded = load_motion_cache(tmp_path)
    assert reloaded.fps == 24.0
    assert np.allclose(reloaded.times, clip.times)
    assert np.allclose(reloaded.root_position, clip.root_position)
    assert np.allclose(reloaded.joint_local_quat, clip.joint_local_quat, atol=1e-5)
    assert set(VRM_BONE_MAP.keys()) == set(reloaded.joint_names)


def test_newton_robot_fk_roundtrip_exact() -> None:
    clip = author_motion_clip(_sample_cues(), duration=1.0, fps=24.0, seed=11)
    transferred, metrics = transfer_clip_through_newton_robot(
        clip,
        robot_scale=1.0,
        use_ik=False,
        device="cpu",
    )
    assert metrics["max_hand_pos_error_mm"] < 0.5, f"FK hand error too high: {metrics}"
    assert metrics["max_joint_angle_delta_deg"] < 0.1, f"FK angle drift too high: {metrics}"
    assert np.allclose(transferred.root_position, clip.root_position, atol=1e-4)


def test_newton_robot_ik_morphological_transfer() -> None:
    clip = author_motion_clip(_sample_cues(), duration=1.0, fps=24.0, seed=13)
    transferred, metrics = transfer_clip_through_newton_robot(
        clip,
        robot_scale=1.15,
        use_ik=True,
        ik_iterations=12,
        device="cpu",
    )
    assert metrics["max_hand_pos_error_mm"] < 5.0, f"IK hand tracking error too high: {metrics}"
    transferred.validate()
