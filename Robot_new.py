"""紧凑版主端机械臂模型：末端示教器已安装。

在 GUIyemian_URtonggou.py 中使用：from Robot_new import Robot
保留原 Robot.py 的公开接口及 NumPy 静态重力递推，无需 Pinocchio 或运行时 URDF。

参数来源：HG731GZ/DMArm-python，提交 ce3b980602f7152cb5ceb1ae106c4dfecbfeff23：
ur_master_arm_compact/ur_master_arm_compact.urdf（不是 dual_force_handle 版本）。
https://github.com/HG731GZ/DMArm-python/blob/ce3b980602f7152cb5ceb1ae106c4dfecbfeff23/ur_master_arm_compact/ur_master_arm_compact.urdf

公开角度以 URDF 装配姿态为六轴零位，单位 rad；长度和质心单位 m，质量 kg，力矩 N·m。
Angle=[0,0,0,0,0,0] 表示 URDF 六个关节均为零时的装配姿态。
内部递推仍使用原控制 DH 坐标：q_DH = q_URDF + (0,-pi/2,0,-pi/2,0,0)。
Angle、motor2dh 和 dh2motor 的输入/输出都采用新零位；后两者保留旧方法名以兼容 GUI。
旧 DH 预设目标使用 dh_to_urdf() 转换；urdf_to_dh() 可得到原控制 DH 角。
DH2、DH3 的质心已经从 CAD 连杆系转换到本文件的控制 DH 系，勿重复反号。
本模型的基座位于第一关节轴心，未加入 CAD 世界系的 0.0995 m 固定底座高度。
固定底座不参与六轴重力计算，示教器负载已经包含在第六连杆中。

本文件不探测示教器、不修改编码器零位、不内置控制器重力倍率，也不发送电机命令。
沿用 GitHub 的电机 DH 零位；URDF 装配姿态的反馈为 ratio * ASSEMBLY_DH_RAD。
电机角满足 p_motor = ratio * q_URDF + motor_zero，第三轴方向仍相反。
机械限位、力矩限幅和逐轴补偿倍率由调用本模型的控制器负责。
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple, List

import numpy as np


class Robot:
    DOF = 6
    MODEL_VARIANT = "ur_master_arm_compact_pendant"
    MODEL_COMMIT = "ce3b980602f7152cb5ceb1ae106c4dfecbfeff23"
    ANGLE_REFERENCE = "urdf_assembly"
    # URDF 零配置在原控制 DH 坐标中的角度。仅在内部计算时应用一次。
    ASSEMBLY_DH_RAD = (0.0, -math.pi / 2.0, 0.0, -math.pi / 2.0, 0.0, 0.0)

    def __init__(self) -> None:
        # 电机角 / URDF 零位参考关节角；第三轴正方向相反，其他轴一致。
        self.ratio = np.array([1.0, 1.0, -1.0, 1.0, 1.0, 1.0], dtype=float)
        self.motor_zero = self.ratio * np.asarray(self.ASSEMBLY_DH_RAD, dtype=float)
        self.Fh = np.zeros(6, dtype=float)

        # 新版紧凑机械臂的几何尺寸，已按现有变换矩阵的 DH 约定表达，单位 m。
        self.a2 = -0.202
        self.a3 = -0.192
        self.d4 = 0.0634
        self.d5 = 0.0614
        self.d6 = 0.0294

        self._q = np.zeros(6, dtype=float)  # 对外存储 URDF 零位参考角，不存内部 DH 偏置。
        self._pos = np.zeros(3, dtype=float)
        self._rpy = np.zeros(3, dtype=float)
        self._trans = np.zeros((4, 4), dtype=float)
        self._rot = np.zeros((3, 3), dtype=float)
        self._jacob0 = np.zeros((6, 6), dtype=float)
        self._jacob6 = np.zeros((6, 6), dtype=float)

        self._tau_g = np.zeros(6, dtype=float)
        self._tau_fh = np.zeros(6, dtype=float)
        self._tau = np.zeros(6, dtype=float)
        self._safe = False

        # [质量 kg, 质心 x m, 质心 y m, 质心 z m]，依次为 DH1～DH6。
        # URDF 的 DH2、DH3 CAD 系相对控制 DH 系绕 Z 转 pi：x、y 取反，z 不变。
        # DH6 使用带末端示教器的聚合质量/质心，不要另加一次示教器负载。
        mr = np.array(
            [
                [0.43422249534243, 1.2927464087613e-08, -0.0024426986714002, -0.0027864936412786],
                [0.56340738314897, -0.17177313075387, 9.963298125811e-09, 0.040323561530487],
                [0.4847912189269, -0.15942248296444, -8.3377253073541e-09, -0.0027969049132877],
                [0.34796570269585, -1.1616247649873e-08, 0.0022622646898436, -0.0036072602055049],
                [0.34521602269585, 1.1708773713221e-08, -0.0020723947541559, -0.0029555381015386],
                [0.26235801136348, 0.00030667794660108, -0.010471908975349, 0.038730329633782],
            ],
            dtype=float,
        )
        self._m = mr[:, 0].copy()
        self._r = [mr[i, 1:4].copy() for i in range(6)]
        self._g0 = np.array([0.0, 0.0, -9.80665], dtype=float)

        # Keep rotation matrices initialized so G_Tool is always readable.
        self._R06 = np.eye(3, dtype=float)

        self._safe = True
        self.set_robot()

    # ------------------------------------------------------------------
    # Public properties matching the C# API
    # ------------------------------------------------------------------
    @property
    def Angle(self) -> List[float]:
        """六个 URDF 装配零位参考角（rad），不是旧版控制 DH 角。"""
        return self._q.copy().tolist()

    @Angle.setter
    def Angle(self, value: Sequence[float]) -> None:
        try:
            values = np.asarray(value, dtype=float).reshape(-1)
        except Exception:
            self._safe = False
            return
        if values.size != self.DOF:
            self._safe = False
            return
        self._q = np.array([self.angle_clip_pnpi(v) for v in values], dtype=float)
        self._safe = bool(np.all(np.isfinite(self._q)))

    @property
    def DHAngle(self) -> List[float]:
        """当前姿态对应的原控制 DH 角（rad），用于检查及旧轨迹换算。"""
        return self.urdf_to_dh(self._q)

    @classmethod
    def _convert_angle_reference(cls, angles: Sequence[float], direction: float) -> List[float]:
        values = np.asarray(angles, dtype=float).reshape(-1)
        if values.size != cls.DOF or not np.all(np.isfinite(values)):
            raise ValueError("角度转换需要六个有限的关节角（rad）")
        return [
            cls.angle_clip_pnpi(float(q) + direction * offset)
            for q, offset in zip(values, cls.ASSEMBLY_DH_RAD)
        ]

    @classmethod
    def urdf_to_dh(cls, angles: Sequence[float]) -> List[float]:
        """URDF 装配零位参考角 -> 原控制 DH 角；结果归一化到 (-pi, pi]。"""
        return cls._convert_angle_reference(angles, 1.0)

    @classmethod
    def dh_to_urdf(cls, angles: Sequence[float]) -> List[float]:
        """原控制 DH 角 -> URDF 装配零位参考角；旧 PV 预设须经此转换。"""
        return cls._convert_angle_reference(angles, -1.0)

    @property
    def Position(self) -> List[float]:
        return self._pos.copy().tolist()

    @property
    def RPY(self) -> List[float]:
        return self._rpy.copy().tolist()

    @property
    def TransMatrix(self) -> np.ndarray:
        return self._trans.copy()

    @property
    def RotMatrix(self) -> np.ndarray:
        return self._rot.copy()

    @property
    def Jacob0(self) -> np.ndarray:
        return self._jacob0.copy()

    @property
    def Jacob6(self) -> np.ndarray:
        return self._jacob6.copy()

    @property
    def Tau_G(self) -> List[float]:
        return self._tau_g.copy().tolist()

    @property
    def Tau_Fh(self) -> List[float]:
        return self._tau_fh.copy().tolist()

    @property
    def Tau(self) -> List[float]:
        return self._tau.copy().tolist()

    @property
    def Tau_G_Motor(self) -> List[float]:
        return (self._tau_g / self.ratio).tolist()

    @property
    def Tau_Fh_Motor(self) -> List[float]:
        return (self._tau_fh / self.ratio).tolist()

    @property
    def G_Tool(self) -> List[float]:
        return (self._R06 @ self._g0).tolist()

    # ------------------------------------------------------------------
    # Motor <-> DH angle conversion
    # ------------------------------------------------------------------
    def motor2dh(self, motors: Sequence[object]) -> List[float]:
        """将六轴电机反馈转换为 URDF 装配零位参考角，保留旧方法名兼容 GUI。

        反馈沿用 GitHub DH 零位；先减去 URDF 装配姿态的电机读数。
        """
        if len(motors) < self.DOF:
            raise ValueError("motor2dh requires at least 6 motors")
        dh = []
        for i in range(self.DOF):
            pos = float(motors[i].Position)
            dh.append(self.angle_clip_pnpi((pos - self.motor_zero[i]) / float(self.ratio[i])))
        return dh

    def dh2motor(
        self,
        motors: Sequence[object],
        target_dh_q: Sequence[float],
    ) -> Tuple[bool, List[float], List[bool]]:
        """将 URDF 装配零位参考目标换算为电机角，保留旧参数名兼容 GUI。

        target_dh_q 在本版本表示新零位参考角。若输入的是旧控制 DH 角，
        调用前先执行 dh_to_urdf(target_dh_q)。目标六轴全零对应 URDF 装配姿态的 motor_zero。

        IMPORTANT
        ---------
        This function performs *coordinate conversion only*.  It deliberately
        does NOT enforce mechanical/software safety limits.

        motor2dh() 和本方法都采用同一套 URDF 零位参考角，因此互为逆换算：

            motor_position = urdf_reference_angle * ratio + motor_zero

        Safety checks belong to the controller/UI layer, where their meaning
        is explicit (DH soft limit, maximum step, velocity limit, feedback
        validity, protocol encoding range, etc.).

        Returns
        -------
        ok:
            True when six finite DH values were supplied.
        motor_targets:
            Six raw motor-position targets in radians.
        valid:
            Per-joint input-valid flags.  These are NOT mechanical-limit flags.
        """
        if len(motors) < self.DOF or len(target_dh_q) != self.DOF:
            return False, [], [False] * self.DOF

        targets: List[float] = []
        valid: List[bool] = []

        for i in range(self.DOF):
            try:
                q_reference = float(target_dh_q[i])
            except Exception:
                targets.append(float("nan"))
                valid.append(False)
                continue

            if not math.isfinite(q_reference):
                targets.append(float("nan"))
                valid.append(False)
                continue

            targets.append(q_reference * float(self.ratio[i]) + float(self.motor_zero[i]))
            valid.append(True)

        return all(valid), targets, valid

    # ------------------------------------------------------------------
    # Kinematics, Jacobian, gravity and external-force mapping
    # ------------------------------------------------------------------
    def set_robot(self) -> bool:
        """按当前 URDF 零位角更新运动学、雅可比和静态力矩。"""
        if not self._safe:
            print("无解！")
            return False

        # 公式及质心采用原控制 DH 系，URDF 零位参考角只在这里转换一次。
        # 固定角偏置不改变角速度及广义力矩的正方向，无需再次变换力矩或雅可比。
        q = self._q + np.asarray(self.ASSEMBLY_DH_RAD, dtype=float)
        s = np.sin(q)
        c = np.cos(q)

        T10 = np.array(
            [[c[0], -s[0], 0, 0], [s[0], c[0], 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        T21 = np.array(
            [[c[1], -s[1], 0, 0], [0, 0, -1, 0], [s[1], c[1], 0, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        T32 = np.array(
            [[c[2], -s[2], 0, self.a2], [s[2], c[2], 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        T43 = np.array(
            [[c[3], -s[3], 0, self.a3], [s[3], c[3], 0, 0], [0, 0, 1, self.d4], [0, 0, 0, 1]],
            dtype=float,
        )
        T54 = np.array(
            [[c[4], -s[4], 0, 0], [0, 0, -1, -self.d5], [s[4], c[4], 0, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        T65 = np.array(
            [[c[5], -s[5], 0, 0], [0, 0, 1, self.d6], [-s[5], -c[5], 0, 0], [0, 0, 0, 1]],
            dtype=float,
        )

        T20 = T10 @ T21
        T30 = T20 @ T32
        T40 = T30 @ T43
        T50 = T40 @ T54
        T60 = T50 @ T65

        T61 = T21 @ T32 @ T43 @ T54 @ T65
        T62 = T32 @ T43 @ T54 @ T65
        T63 = T43 @ T54 @ T65
        T64 = T54 @ T65

        self._trans = T60.copy()
        self._pos = self.trans2pos(T60)
        self._rot = self.trans2rot(T60)
        # The C# code calls rot2rpy(trans); rot2rpy reads only the top-left 3x3.
        self._rpy = self.rot2rpy(T60)

        R10, R21, R32 = T10[:3, :3], T21[:3, :3], T32[:3, :3]
        R43, R54, R65 = T43[:3, :3], T54[:3, :3], T65[:3, :3]
        R20, R30, R40 = T20[:3, :3], T30[:3, :3], T40[:3, :3]
        R50, R60 = T50[:3, :3], T60[:3, :3]

        R01, R02, R03 = R10.T, R20.T, R30.T
        R04, R05, R06 = R40.T, R50.T, R60.T
        self._R06 = R06.copy()

        P10, P21, P32 = T10[:3, 3], T21[:3, 3], T32[:3, 3]
        P43, P54, P65 = T43[:3, 3], T54[:3, 3], T65[:3, 3]
        _ = (P10, P21, P32, P43, P54)  # retained conceptually from C# source

        Z1, Z2, Z3 = T10[:3, 2], T20[:3, 2], T30[:3, 2]
        Z4, Z5, Z6 = T40[:3, 2], T50[:3, 2], T60[:3, 2]

        P61, P62 = T61[:3, 3], T62[:3, 3]
        P63, P64 = T63[:3, 3], T64[:3, 3]
        P66 = np.zeros(3, dtype=float)

        J1 = np.concatenate((np.cross(Z1, R10 @ P61), Z1))
        J2 = np.concatenate((np.cross(Z2, R20 @ P62), Z2))
        J3 = np.concatenate((np.cross(Z3, R30 @ P63), Z3))
        J4 = np.concatenate((np.cross(Z4, R40 @ P64), Z4))
        J5 = np.concatenate((np.cross(Z5, R50 @ P65), Z5))
        J6 = np.concatenate((np.cross(Z6, R60 @ P66), Z6))

        Ja0 = np.column_stack((J1, J2, J3, J4, J5, J6))
        zero3 = np.zeros((3, 3), dtype=float)
        block_R06 = np.block([[R06, zero3], [zero3, R06]])
        Ja6 = block_R06 @ Ja0

        self._jacob0 = Ja0.copy()
        self._jacob6 = Ja6.copy()

        G1 = R01 @ self._g0 * self._m[0]
        G2 = R02 @ self._g0 * self._m[1]
        G3 = R03 @ self._g0 * self._m[2]
        G4 = R04 @ self._g0 * self._m[3]
        G5 = R05 @ self._g0 * self._m[4]
        G6 = R06 @ self._g0 * self._m[5]

        F6 = -G6
        F5 = R65 @ F6 - G5
        F4 = R54 @ F5 - G4
        F3 = R43 @ F4 - G3
        F2 = R32 @ F3 - G2
        F1 = R21 @ F2 - G1
        _ = F1  # computed in the original recursive Newton-Euler chain

        r1, r2, r3, r4, r5, r6 = self._r
        M6 = -np.cross(r6, G6)
        M5 = R65 @ M6 + np.cross(P65, R65 @ F6) - np.cross(r5, G5)
        M4 = R54 @ M5 + np.cross(P54, R54 @ F5) - np.cross(r4, G4)
        M3 = R43 @ M4 + np.cross(P43, R43 @ F4) - np.cross(r3, G3)
        M2 = R32 @ M3 + np.cross(P32, R32 @ F3) - np.cross(r2, G2)
        M1 = R21 @ M2 + np.cross(P21, R21 @ F2) - np.cross(r1, G1)

        self._tau_g = np.array([M1[2], M2[2], M3[2], M4[2], M5[2], M6[2]], dtype=float)
        fh = np.asarray(self.Fh, dtype=float).reshape(-1)
        if fh.size != 6 or not np.all(np.isfinite(fh)):
            self._safe = False
            print("无解！")
            return False
        self._tau_fh = Ja0.T @ fh
        self._tau = self._tau_g + self._tau_fh
        return True

    # ------------------------------------------------------------------
    # Angle and transform helpers ported from Robot_UR.cs
    # ------------------------------------------------------------------
    @staticmethod
    def _islegal(a: float) -> bool:
        return math.isfinite(float(a))

    @staticmethod
    def angle_clip_pnpi(q: float) -> float:
        q = float(q)
        if not Robot._islegal(q):
            return float("nan")
        # Matches C#: output interval (-pi, pi].
        while q > math.pi or q <= -math.pi:
            if q > math.pi:
                q -= 2.0 * math.pi
                continue
            if q <= -math.pi:
                q += 2.0 * math.pi
        return q

    @staticmethod
    def angle_clip_02pi(q: float) -> float:
        q = float(q)
        while q >= 2.0 * math.pi or q < 0.0:
            if q >= 2.0 * math.pi:
                q -= 2.0 * math.pi
                continue
            if q < 0.0:
                q += 2.0 * math.pi
        return q

    @staticmethod
    def minor_arc(angle1: float, angle2: float) -> float:
        return abs(Robot.minor_arc_dir(angle1, angle2))

    @staticmethod
    def minor_arc_dir(start, target):
        if np.isscalar(start) and np.isscalar(target):
            return Robot.angle_clip_pnpi(2.0 * math.pi - (float(start) - float(target)))
        s = np.asarray(start, dtype=float).reshape(-1)
        t = np.asarray(target, dtype=float).reshape(-1)
        if s.size != t.size:
            raise ValueError("start and target must have the same length")
        return [Robot.minor_arc_dir(a, b) for a, b in zip(s, t)]

    @staticmethod
    def rotpos2trans(Rot: Sequence[Sequence[float]], Pos: Sequence[float]) -> np.ndarray:
        R = np.asarray(Rot, dtype=float)
        p = np.asarray(Pos, dtype=float).reshape(-1)
        if R.shape != (3, 3) or p.size != 3:
            raise ValueError("Rot must be 3x3 and Pos must contain 3 values")
        T = np.eye(4, dtype=float)
        T[:3, :3] = R
        T[:3, 3] = p
        return T

    @staticmethod
    def trans2rot(T: Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(T, dtype=float)
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            raise ValueError("T must be at least 3x3")
        return arr[:3, :3].copy()

    @staticmethod
    def trans2pos(T: Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(T, dtype=float)
        if arr.shape[0] < 3 or arr.shape[1] < 4:
            raise ValueError("T must be at least 3x4")
        return arr[:3, 3].copy()

    @staticmethod
    def rpy2rot(RPY: Sequence[float]) -> np.ndarray:
        a, b, c = [float(x) for x in RPY]
        sinA, cosA = math.sin(a), math.cos(a)
        sinB, cosB = math.sin(b), math.cos(b)
        sinC, cosC = math.sin(c), math.cos(c)
        return np.array(
            [
                [cosB * cosC, cosC * sinA * sinB - cosA * sinC, sinA * sinC + cosA * cosC * sinB],
                [cosB * sinC, cosA * cosC + sinA * sinB * sinC, cosA * sinB * sinC - cosC * sinA],
                [-sinB, cosB * sinA, cosA * cosB],
            ],
            dtype=float,
        )

    @staticmethod
    def rot_x(a: float) -> np.ndarray:
        ca, sa = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], dtype=float)

    @staticmethod
    def rot_y(b: float) -> np.ndarray:
        cb, sb = math.cos(b), math.sin(b)
        return np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]], dtype=float)

    @staticmethod
    def rot_z(c: float) -> np.ndarray:
        cc, sc = math.cos(c), math.sin(c)
        return np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]], dtype=float)

    @staticmethod
    def rot2rpy(R: Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(R, dtype=float)
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            raise ValueError("R must be at least 3x3")

        if abs(arr[2, 0] - 1.0) < 1.0e-15:
            a = 0.0
            b = -math.pi / 2.0
            c = math.atan2(-arr[0, 1], -arr[0, 2])
        elif abs(arr[2, 0] + 1.0) < 1.0e-15:
            a = 0.0
            b = math.pi / 2.0
            c = -math.atan2(arr[0, 1], arr[0, 2])
        else:
            a = math.atan2(arr[2, 1], arr[2, 2])
            c = math.atan2(arr[1, 0], arr[0, 0])
            cosC = math.cos(c)
            sinC = math.sin(c)
            if abs(cosC) > abs(sinC):
                b = math.atan2(-arr[2, 0], arr[0, 0] / cosC)
            else:
                b = math.atan2(-arr[2, 0], arr[1, 0] / sinC)

        return np.array([a, b, c], dtype=float)


