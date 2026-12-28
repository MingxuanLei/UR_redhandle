"""UR5e 名义运动学与离线校验。只依赖 numpy 和 scipy，长度 m，角度 rad。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# 与 UR_filtergrip/ur_pose_stage.py 的标准 DH 顺序相同。不是出厂校准参数。
A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])
CA = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
SA = np.array([1.0, 0.0, 0.0, 1.0, -1.0, 0.0])
J_SCALE_M = 0.4


def transform(rot, xyz):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rot, xyz
    return out


def pose_matrix(pose):
    return transform(Rotation.from_rotvec(pose[3:]).as_matrix(), pose[:3])


def forward(q, tool=None):
    """返回基座系 TCP、几何雅可比与基座至 TCP 各原点。"""
    joints = np.empty((8, 3))
    axes = np.empty((6, 3))
    t = np.eye(4)
    for j, (c, s) in enumerate(zip(np.cos(q), np.sin(q))):
        joints[j], axes[j] = t[:3, 3], t[:3, 2]
        t = t @ np.array(
            [
                [c, -s * CA[j], s * SA[j], A[j] * c],
                [s, c * CA[j], -c * SA[j], A[j] * s],
                [0, SA[j], CA[j], D[j]],
                [0, 0, 0, 1.0],
            ]
        )
    joints[6] = t[:3, 3]
    if tool is not None:
        t = t @ tool
    joints[7] = t[:3, 3]
    return t, np.vstack((np.cross(axes, joints[7] - joints[:6]).T, axes.T)), joints


def error(goal, actual):
    dr = Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).as_rotvec()
    return np.r_[goal[:3, 3] - actual[:3, 3], dr]


def near_ik(goal, q_seed, tool):
    """阻尼最小二乘，从上一采样点出发。无解时明确中止，不跳到其他支路。"""
    q = q_seed.copy()
    for _ in range(36):
        here, jac, _ = forward(q, tool)
        e = error(goal, here)
        if np.linalg.norm(e[:3]) < 1e-11 and np.linalg.norm(e[3:]) < 1e-10:
            return q
        step = np.linalg.solve(jac.T @ jac + 1e-8 * np.eye(6), jac.T @ e)
        q += step / max(1.0, np.max(np.abs(step)) / 0.12)
        if not np.isfinite(q).all() or np.max(np.abs(q - q_seed)) > np.pi / 2:
            break
    raise ValueError("邻近逆解未收敛或跳支，请核实转轴、工具及可达性。")


def geometry(grasp, teach, warnings):
    """用 A 帧局部对齐名义模型。检查整段示教，控制器未提供的偏置不写成零。"""
    qa = np.asarray(grasp["ur_q_rad"])
    ta = pose_matrix(np.array(grasp["actual_tcp_m_rad"]))
    f = forward(qa)[0]
    effective = np.linalg.inv(f) @ ta
    supplied = grasp["tcp_offset_m_rad"]
    raw = pose_matrix(supplied) if supplied is not None else np.eye(4)
    if supplied is None:
        warnings.append(f"活动 TCP 偏置未记录。用 {grasp['state']} 帧对齐名义 tool0，仍需独立核对工具定义。")
    mismatch = error(ta, f @ raw)
    residual = np.array([np.linalg.norm(mismatch[:3]) * 1000, np.degrees(np.linalg.norm(mismatch[3:]))])
    if supplied is not None and (residual[0] > 5 or residual[1] > 2):
        raise ValueError("已填写的工具偏置与起始帧差异过大，请核对 m、rad 和 TCP 定义。")
    ids = np.flatnonzero(teach["sync_valid"] & np.isfinite(teach["actual_tcp_pose"]).all(axis=1))
    # 将重复的控制器时间戳去重后均匀取样。此项只检验已有示教，不能代替 B 位实测。
    stamps = teach["robot_timestamp_s"][ids]
    ids = ids[np.unique(stamps, return_index=True)[1]]
    ids = ids[np.linspace(0, len(ids) - 1, min(300, len(ids)), dtype=int)]
    err = np.array(
        [
            error(pose_matrix(teach["actual_tcp_pose"][i]), forward(teach["ur_q"][i], effective)[0])
            for i in ids
        ]
    )
    ep = np.linalg.norm(err[:, :3], axis=1) * 1000
    er = np.degrees(np.linalg.norm(err[:, 3:], axis=1))
    if ep.max() > 5 or er.max() > 2:
        warnings.append("局部对齐后示教段偏差仍超过 5 mm 或 2°，应复核 TCP 定义及机器人参数。")
    return (
        qa,
        ta,
        effective,
        dict(
            offset_source="manual" if supplied is not None else "unknown",
            initial_check_reference="tool0_plus_offset" if supplied is not None else "nominal_tool0",
            initial_raw_error_mm=float(residual[0]),
            initial_raw_error_deg=float(residual[1]),
            local_alignment_tool0_tcp_m=effective.tolist(),
            teach_samples=len(ids),
            aligned_teach_max_mm=float(ep.max()),
            aligned_teach_max_deg=float(er.max()),
        ),
    )


def rigid_targets(t0, center, axis, angles):
    delta = Rotation.from_rotvec(np.outer(angles, axis)).as_matrix()
    mats = np.broadcast_to(np.eye(4), (len(delta), 4, 4)).copy()
    mats[:, :3, :3] = delta @ t0[:3, :3]
    mats[:, :3, 3] = center + delta @ (t0[:3, 3] - center)
    return mats


def solve(qa, ta, tool, center, axis, sweep, config, progress):
    count = int(round(config.duration * 1000 / config.interval_ms)) + 1
    t = np.linspace(0, config.duration, count)
    s = t / config.duration
    angle = sweep * s**3 * (10 + s * (-15 + 6 * s))
    targets = rigid_targets(ta, center, axis, angle)
    q = np.empty((count, 6))
    q[0] = qa
    fk = np.empty_like(targets)
    raw_fk = np.empty_like(targets)
    joints = np.empty((count, 8, 3))
    sig = np.empty((count, 6))
    err = np.empty((count, 6))
    for i, goal in enumerate(targets):
        if i % 32 == 0:
            progress(f"连续逆解与正解回代   {i+1} / {count}")
        if i:
            try:
                q[i] = near_ik(goal, q[i - 1], tool)
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise ValueError(
                    f"第 {i} 帧，t={t[i]:.3f} s，角度 {np.degrees(angle[i]):.2f}°。{exc}"
                ) from exc
        fk[i], jac, joints[i] = forward(q[i], tool)
        raw_fk[i] = fk[i] @ np.linalg.inv(tool)
        jac[:3] /= J_SCALE_M
        sig[i] = np.linalg.svd(jac, compute_uv=False)
        err[i] = error(goal, fk[i])

    def derivative(x):
        return np.gradient(x, t, axis=0, edge_order=2)

    vel = derivative(q)
    acc = derivative(vel)
    jerk = derivative(acc)
    pos = fk[:, :3, 3] - center
    rho = np.linalg.norm(np.cross(pos, axis), axis=1)
    arc = np.hypot(rho - rho[0], (pos - pos[0]) @ axis) * 1000
    delta = np.abs(np.diff(q, axis=0))
    poserr = np.linalg.norm(err[:, :3], axis=1) * 1000
    orierr = np.degrees(np.linalg.norm(err[:, 3:], axis=1))
    speed = np.linalg.norm(derivative(targets[:, :3, 3]), axis=1)
    omega = derivative(angle)
    out = dict(
        time_s=t,
        theta_rad=angle,
        q_rad=q,
        qd_rad_s=vel,
        qdd_rad_s2=acc,
        jerk_rad_s3=jerk,
        target_base_tcp_m=targets,
        fk_base_tcp_m=fk,
        nominal_base_tool0_m=raw_fk,
        joint_origins_m=joints,
        position_error_mm=poserr,
        orientation_error_deg=orierr,
        constraint_error_mm=arc,
        sigma_min=sig[:, -1],
        jacobian_condition=sig[:, 0] / np.maximum(sig[:, -1], 1e-14),
        tcp_speed_m_s=speed,
        angular_speed_rad_s=omega,
    )
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("数值计算出现无效值，不生成结果。")
    metrics = dict(
        samples=count,
        ik_solved=count,
        interval_ms=float(t[1] * 1000),
        tcp_radius_mm=float(rho[0] * 1000),
        max_position_error_mm=float(poserr.max()),
        max_orientation_error_deg=float(orierr.max()),
        max_constraint_error_mm=float(arc.max()),
        max_joint_step_rad=float(delta.max()),
        max_abs_q_rad=float(np.abs(q).max()),
        max_speed_rad_s=float(np.abs(vel).max()),
        max_accel_rad_s2=float(np.abs(acc).max()),
        max_jerk_rad_s3=float(np.abs(jerk).max()),
        min_scaled_singular=float(sig[:, -1].min()),
        max_scaled_condition=float(out["jacobian_condition"].max()),
        tcp_peak_mm_s=float(speed.max() * 1000),
        angular_peak_deg_s=float(np.degrees(omega.max())),
        min_q_rad=q.min(axis=0).tolist(),
        max_q_rad=q.max(axis=0).tolist(),
        speed_by_joint_rad_s=np.abs(vel).max(axis=0).tolist(),
        accel_by_joint_rad_s2=np.abs(acc).max(axis=0).tolist(),
        start_q_error_rad=float(np.max(np.abs(q[0] - qa))),
        jacobian_scale_m=J_SCALE_M,
    )
    # 研究筛查阈值，非设备限值、现场碰撞评估或安全控制。
    limits = dict(
        max_position_error_mm=0.05,
        max_orientation_error_deg=0.05,
        max_constraint_error_mm=0.05,
        max_joint_step_rad=0.08,
        max_abs_q_rad=float(2 * np.pi),
        max_speed_rad_s=config.speed_limit,
        max_accel_rad_s2=config.accel_limit,
        max_jerk_rad_s3=config.jerk_limit,
        min_scaled_singular=0.02,
    )
    names = [
        "回代位置",
        "回代姿态",
        "圆约束",
        "相邻关节步长",
        "名义关节范围",
        "关节速度",
        "关节加速度",
        "关节加加速度",
        "归一化雅可比奇异值",
    ]
    failed = [
        name
        for name, (key, value) in zip(names, limits.items())
        if (metrics[key] < value if key.startswith("min_") else metrics[key] > value)
    ]
    return out, metrics, limits, failed
