# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional Robot <-> VTuber retargeting using Newton FK and analytical IKSolver.

Builds an articulated humanoid robot directly in ``newton.ModelBuilder`` (Apache-2.0,
zero external assets required) so any canonical artist/VTuber motion clip can be:
1. Mapped onto a Newton articulated robot (joint coordinates + ``newton.eval_fk``),
2. Optionally refined with ``newton.ik.IKSolver`` (end-effector position/rotation +
   joint-limit objectives) for workspace reachability / contact grounding, and
3. Extracted back from Newton's ``state.body_q`` world transforms into a rest-relative
   ``MotionClip`` (``motion_cache.npz`` + ``motion_manifest.json``) ready for VRM
   VTuber rendering in Blender or real-time engines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

import newton
import newton.ik as ik

from .schema import (
    CANONICAL_JOINT_NAMES,
    CANONICAL_PARENT_INDICES,
    CANONICAL_REST_POSITIONS,
    JOINT_INDEX,
    MotionClip,
    forward_kinematics_canonical,
    quat_inv,
    quat_mul,
    quat_normalize,
)


@dataclass
class HumanoidRobotRig:
    """Handle to a finalized Newton humanoid articulation and its joint-to-body mapping."""

    model: newton.Model
    joint_names: tuple[str, ...]
    parent_indices: np.ndarray
    rest_positions: np.ndarray
    body_indices: dict[str, int]  # canonical_joint_name -> Newton body index
    joint_q_offsets: dict[str, int]  # canonical_joint_name -> start index in model.joint_q


def build_humanoid_robot(
    device: str = "cpu",
    scale: float = 1.0,
    floating_root: bool = True,
) -> HumanoidRobotRig:
    """Build a 21-link articulated humanoid robot in Newton (right-handed Z-up, +Y front)."""
    builder = newton.ModelBuilder()
    body_indices: dict[str, int] = {}
    joint_q_offsets: dict[str, int] = {}
    rest_positions = (CANONICAL_REST_POSITIONS * float(scale)).astype(np.float32)

    q_cursor = 0
    joint_ids: list[int] = []
    for idx, name in enumerate(CANONICAL_JOINT_NAMES):
        parent_idx = int(CANONICAL_PARENT_INDICES[idx])
        offset = rest_positions[idx]
        body = builder.add_link(label=name)
        # Lightweight sphere collision/visual proxy per link
        radius = 0.045 * scale if "hand" not in name and "eye" not in name else 0.02 * scale
        builder.add_shape_sphere(body, radius=radius)
        body_indices[name] = body

        if parent_idx < 0:
            if floating_root:
                j_id = builder.add_joint_free(
                    child=body,
                    parent_xform=wp.transform_identity(),
                    child_xform=wp.transform_identity(),
                    label=f"joint_{name}",
                )
                joint_ids.append(j_id)
                joint_q_offsets[name] = q_cursor
                q_cursor += 7
            else:
                j_id = builder.add_joint_fixed(
                    parent=-1,
                    child=body,
                    parent_xform=wp.transform(wp.vec3(*offset.tolist()), wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    label=f"joint_{name}",
                )
                joint_ids.append(j_id)
        else:
            parent_body = body_indices[CANONICAL_JOINT_NAMES[parent_idx]]
            j_id = builder.add_joint_ball(
                parent=parent_body,
                child=body,
                parent_xform=wp.transform(wp.vec3(*offset.tolist()), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                label=f"joint_{name}",
            )
            joint_ids.append(j_id)
            joint_q_offsets[name] = q_cursor
            q_cursor += 4

    builder.add_articulation(joint_ids, label="humanoid_rig")
    model = builder.finalize(device=device)
    return HumanoidRobotRig(
        model=model,
        joint_names=CANONICAL_JOINT_NAMES,
        parent_indices=CANONICAL_PARENT_INDICES.copy(),
        rest_positions=rest_positions,
        body_indices=body_indices,
        joint_q_offsets=joint_q_offsets,
    )


def clip_frame_to_joint_q(rig: HumanoidRobotRig, clip: MotionClip, frame_idx: int) -> np.ndarray:
    """Pack one canonical MotionClip frame into a Newton model.joint_q vector."""
    q = np.zeros(rig.model.joint_coord_count, dtype=np.float32)
    root_pos = clip.root_position[frame_idx]
    for j_idx, name in enumerate(clip.joint_names):
        if name not in rig.joint_q_offsets:
            continue
        off = rig.joint_q_offsets[name]
        quat = quat_normalize(clip.joint_local_quat[frame_idx, j_idx])
        if j_idx == 0 and (off + 7 <= len(q)) and (
            len(rig.joint_q_offsets) == 1 or (off + 7 <= min((v for k, v in rig.joint_q_offsets.items() if k != name), default=len(q)))
        ):
            # Free root joint: [px, py, pz, qx, qy, qz, qw]
            q[off : off + 3] = root_pos
            q[off + 3 : off + 7] = quat
        else:
            # Ball joint: [qx, qy, qz, qw]
            q[off : off + 4] = quat
    return q


def body_q_to_canonical_frame(
    rig: HumanoidRobotRig,
    body_q_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract canonical (root_position[3], joint_local_quat[J, 4]) from Newton state.body_q."""
    n_joints = len(rig.joint_names)
    world_rot = np.zeros((n_joints, 4), dtype=np.float32)
    local_rot = np.zeros((n_joints, 4), dtype=np.float32)

    for j, name in enumerate(rig.joint_names):
        b_idx = rig.body_indices[name]
        world_rot[j] = quat_normalize(body_q_np[b_idx, 3:7])

    root_b = rig.body_indices[rig.joint_names[0]]
    root_pos = body_q_np[root_b, 0:3].astype(np.float32).copy()

    for j in range(n_joints):
        p = int(rig.parent_indices[j])
        if p < 0:
            local_rot[j] = world_rot[j]
        else:
            local_rot[j] = quat_normalize(quat_mul(quat_inv(world_rot[p]), world_rot[j]))

    return root_pos, local_rot


def transfer_clip_through_newton_robot(
    clip: MotionClip,
    *,
    robot_scale: float = 1.0,
    use_ik: bool = True,
    ik_iterations: int = 12,
    device: str = "cpu",
) -> tuple[MotionClip, dict[str, float]]:
    """Transfer a VTuber/artist MotionClip onto a Newton humanoid robot and back to VTuber space.

    When ``use_ik=True``, applies Newton's analytical ``IKSolver`` to track scaled hand
    end-effector targets (demonstrating morphological retargeting across different limb lengths).
    """
    clip.validate()
    rig = build_humanoid_robot(device=device, scale=robot_scale, floating_root=True)
    state = rig.model.state()
    n_frames = len(clip.times)
    n_joints = len(rig.joint_names)

    # Desired world-space hand targets (scaled to target robot morphology)
    src_world_pos, src_world_rot = forward_kinematics_canonical(
        clip.root_position * float(robot_scale),
        clip.joint_local_quat,
        parent_indices=clip.parent_indices,
        rest_positions=(clip.rest_positions * float(robot_scale)).astype(np.float32),
    )

    ee_names = ("left_hand", "right_hand")
    pos_objs: list[ik.IKObjectivePosition] = []
    rot_objs: list[ik.IKObjectiveRotation] = []
    solver: ik.IKSolver | None = None
    joint_q_2d = None

    if use_ik:
        for name in ee_names:
            b_idx = rig.body_indices[name]
            j_idx = JOINT_INDEX[name]
            pos_objs.append(
                ik.IKObjectivePosition(
                    link_index=b_idx,
                    link_offset=wp.vec3(0.0, 0.0, 0.0),
                    target_positions=wp.array([wp.vec3(*src_world_pos[0, j_idx].tolist())], dtype=wp.vec3, device=device),
                )
            )
            rot_objs.append(
                ik.IKObjectiveRotation(
                    link_index=b_idx,
                    link_offset_rotation=wp.quat_identity(),
                    target_rotations=wp.array([wp.vec4(*src_world_rot[0, j_idx].tolist())], dtype=wp.vec4, device=device),
                )
            )
        solver = ik.IKSolver(
            model=rig.model,
            n_problems=1,
            objectives=[*pos_objs, *rot_objs],
            lambda_initial=0.15,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        joint_q_2d = wp.zeros((1, rig.model.joint_coord_count), dtype=wp.float32, device=device)

    out_root = np.zeros((n_frames, 3), dtype=np.float32)
    out_quats = np.zeros((n_frames, n_joints, 4), dtype=np.float32)
    joint_qd_zero = wp.zeros(rig.model.joint_dof_count, dtype=wp.float32, device=device)
    hand_errors_m: list[float] = []

    for f in range(n_frames):
        q_np = clip_frame_to_joint_q(rig, clip, f)
        q_np[0:3] = clip.root_position[f] * float(robot_scale)
        q_wp = wp.array(q_np, dtype=wp.float32, device=device)

        if use_ik and solver is not None and joint_q_2d is not None:
            wp.copy(joint_q_2d, q_wp.reshape((1, rig.model.joint_coord_count)))
            for i, name in enumerate(ee_names):
                j_idx = JOINT_INDEX[name]
                pos_objs[i].set_target_position(0, wp.vec3(*src_world_pos[f, j_idx].tolist()))
                rot_objs[i].set_target_rotation(0, wp.vec4(*src_world_rot[f, j_idx].tolist()))
            solver.step(joint_q_2d, joint_q_2d, iterations=ik_iterations)
            q_wp = joint_q_2d.reshape((rig.model.joint_coord_count,))

        newton.eval_fk(rig.model, q_wp, joint_qd_zero, state)
        body_q_np = state.body_q.numpy()

        for name in ee_names:
            b_idx = rig.body_indices[name]
            j_idx = JOINT_INDEX[name]
            err = float(np.linalg.norm(body_q_np[b_idx, 0:3] - src_world_pos[f, j_idx]))
            hand_errors_m.append(err)

        r_pos, l_quat = body_q_to_canonical_frame(rig, body_q_np)
        out_root[f] = r_pos / float(robot_scale)
        out_quats[f] = l_quat

    # Angular difference between source and round-tripped local quaternions
    dots = np.clip(np.abs(np.sum(clip.joint_local_quat * out_quats, axis=-1)), 0.0, 1.0)
    ang_err_deg = np.degrees(2.0 * np.arccos(dots))

    metrics = {
        "max_hand_pos_error_mm": float(max(hand_errors_m) * 1000.0),
        "mean_hand_pos_error_mm": float(np.mean(hand_errors_m) * 1000.0),
        "max_joint_angle_delta_deg": float(np.max(ang_err_deg)),
        "mean_joint_angle_delta_deg": float(np.mean(ang_err_deg)),
    }

    out_clip = MotionClip(
        fps=clip.fps,
        times=clip.times.copy(),
        root_position=out_root,
        joint_local_quat=out_quats,
        joint_names=clip.joint_names,
        parent_indices=clip.parent_indices.copy(),
        rest_positions=clip.rest_positions.copy(),
        rest_quats=clip.rest_quats.copy(),
        expressions=None if clip.expressions is None else clip.expressions.copy(),
        expression_names=clip.expression_names,
        contacts=None if clip.contacts is None else clip.contacts.copy(),
        contact_names=clip.contact_names,
        source_embodiment=f"newton_humanoid_scale_{robot_scale:.2f}_ik_{int(use_ik)}",
        metadata={**clip.metadata, "transfer_metrics": metrics},
    )
    out_clip.validate()
    return out_clip, metrics
