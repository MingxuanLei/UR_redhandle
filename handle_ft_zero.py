"""第五栏已有控制会话的六维力清零。只在操作者确认空载后调用一次。"""
from datetime import datetime
import time
import numpy as np

from redhandle_coordinator import feedback


def zero_before_recording(c, stop, report):
    ctl, rx = c.ur.rtde_c, c.ur.rtde_r

    def check():
        if stop.is_set() or c.halt.is_set():
            raise InterruptedError("已取消清零或采集。")
        if (c.demo or c.active or c.saving or not c.ur.connected or c.ur.rtde_c is not ctl
                or c.ur.rtde_r is not rx or not c.ready(c.dashboard.fresh())
                or not rx.isConnected() or rx.getSafetyMode() != 1 or rx.getRobotMode() != 7):
            raise RuntimeError("清零需要第一栏有效的 UR5e 控制连接、NORMAL 和 RUNNING。")

    last = anchor = None

    def window():
        nonlocal last, anchor
        values = []
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            check()
            stamp, q, qd, tcp, speed, force = feedback(rx)
            if np.isfinite(stamp) and stamp != last:
                if last is not None and not 0 < stamp-last <= .15:
                    raise RuntimeError("清零期间 RTDE 反馈不连续。")
                if not np.isfinite([q, qd, tcp, speed, force]).all():
                    raise RuntimeError("清零期间反馈无效。")
                if anchor is None:
                    anchor = np.array(q)
                if (np.max(np.abs(qd)) > .005 or np.max(np.abs(anchor-q)) > .002
                        or np.linalg.norm(speed[:3]) > .001 or np.linalg.norm(speed[3:]) > .01):
                    raise RuntimeError("清零期间检测到运动，请停稳后重试。")
                last = stamp
                if not values:
                    first = stamp
                values.append(force)
                if len(values) >= 16 and stamp-first >= .32:
                    median = np.median(values, axis=0)
                    # 避免在已观测到的孤立尖峰上发起清零。
                    if np.linalg.norm(np.array(force[:3])-median[:3]) < 1.:
                        return dict(robot_s=stamp, tcp=list(tcp), median=median.tolist())
            stop.wait(.003)
        raise RuntimeError("清零等待稳定反馈超时。")

    report("正在检查静止反馈，准备清零…")
    check()
    c.check_motion()
    before = window()
    check()
    if ctl.getAsyncOperationProgress() >= 0:
        raise RuntimeError("控制器有未完成的异步运动，未清零。")
    check()
    if not ctl.zeroFtSensor():
        raise RuntimeError("控制器未确认 zeroFtSensor() 成功，本次任务已取消。")
    at = datetime.now().astimezone().isoformat()
    report("控制器已执行清零，正在复核反馈…")
    # 持续读取新帧，舍弃指令生效过渡段。
    window()
    after = window()
    check()
    f = float(np.linalg.norm(after["median"][:3]))
    report(f"清零完成，静止合力（分量中位数的模）{f:.3f} N。")
    return dict(method="zeroFtSensor", success=True, time=at, before=before, after=after)
