"""V2.7.3. Passive RTDE channels and an exclusively static torque sampler."""
import threading
import time

import numpy as np


SOURCES = {
    "wrench_raw": ("getFtRawWrench", "N, Nm"),
    "joint_current": ("getActualCurrent", "A"),
    "joint_target_moment": ("getTargetMoment", "Nm"),
}
TORQUE = "joint_torque"
TIMING = ("torque_host_s", "torque_robot_s", "torque_latency_ms", "torque_delta_ms")


def optional(obj, name, size=6):
    try:
        value = np.asarray(getattr(obj, name)(), float)
        if value.shape == ((size,) if size else ()) and np.isfinite(value).all():
            return value.tolist()
    except Exception:
        pass
    return None


def compare_value(target, actual):
    if target is None or actual is None:
        return "未知"
    a,b = np.asarray(target,float),np.asarray(actual,float)
    return "一致" if a.shape == b.shape and np.allclose(a,b,rtol=0,atol=1e-6) else "不同"


def tool_info(meta, rx, control=None):
    """One snapshot before recording, never call from a servo loop."""
    offset = optional(control, "getTCPOffset")
    meta.update(force_schema="2.7.3", tcp_offset_m_rad=offset,
                tcp_offset_source="getTCPOffset" if offset is not None else None,
                payload=dict(mass_kg=optional(rx, "getPayload", 0),
                             cog_m=optional(rx, "getPayloadCog", 3),
                             inertia_kg_m2=optional(rx, "getPayloadInertia")),
                force_sources={k: dict(method=m, units=u) for k, (m, u) in SOURCES.items()})
    meta["force_sources"]["wrench"] = dict(method="getActualTCPForce", units="N, Nm")


def supplement(rx, stamp):
    # Do not reread the primary channels or issue control commands on this path.
    values = {k: optional(rx, method) for k, (method, _) in SOURCES.items()}
    same = False
    if any(v is not None for v in values.values()):
        try:
            same = float(rx.getTimestamp()) == stamp
        except Exception:
            pass
    return {k: v if same and v is not None else [np.nan]*6 for k, v in values.items()}


def receipt(meta):
    counts = meta.get("valid_frames", {})
    labels = ("TCP", "法兰", "电流", "目标力矩", "补偿力矩")
    keys = ("wrench", *SOURCES, TORQUE)
    return "有效帧  " + "  ".join(f"{label} {counts[k]}" for k,label in zip(keys,labels) if k in counts)


def summarize(meta, data):
    meta["valid_frames"] = {k: int(np.isfinite(data[k]).all(axis=1).sum())
                            for k in ("wrench", *SOURCES, TORQUE) if k in data}
    dt = np.diff(data["robot_s"])
    if len(dt) and min(dt) > 0:
        meta["timing"] = dict(median_Hz=float(1/np.median(dt)),
                              effective_Hz=float(len(dt)/dt.sum()),
                              max_interval_ms=float(dt.max()*1000))


class StaticTorque:
    """Single outstanding query at most. The static job keeps exclusive ownership until join."""
    def __init__(self, control, receiver, meta, start, stop, abort, allowed):
        self.rx, self.control = receiver, control
        self.start, self.stop, self.abort, self.allowed = start, stop, abort, allowed
        self.finish = threading.Event()
        self.latest = None
        self.samples = []
        self.thread = None
        self.info = meta["torque_query"] = dict(attempts=0, matched=0, max_latency_ms=40,
                                                max_delta_ms=11, nominal_Hz=10, latency_clock="perf_counter_ns")
        if callable(getattr(control, "getJointTorques", None)):
            meta["force_sources"][TORQUE] = dict(method="getJointTorques", units="Nm",
                                                  sync="nearest robot timestamp to query bracket midpoint")
            self.thread = threading.Thread(target=self.run, name="static-torque")
            self.thread.start()
        else:
            self.info["unavailable"] = "无已有控制连接或接口不支持"

    def run(self):
        try:
            while not self.finish.wait(.1):
                if self.stop.is_set() or self.abort.is_set():
                    break
                if not self.allowed():
                    self.info["session_skips"] = self.info.get("session_skips", 0)+1
                    continue
                last = self.latest
                if last is None or time.monotonic()-last > .05:
                    continue
                a = float(self.rx.getTimestamp())
                qd = optional(self.rx, "getActualQd")
                if (qd is None or max(map(abs, qd)) > .005 or self.rx.getSafetyMode() != 1
                        or self.rx.getRobotMode() != 7 or self.finish.is_set()
                        or self.stop.is_set() or self.abort.is_set() or not self.allowed()):
                    continue
                self.info["attempts"] += 1
                begin = time.monotonic()
                tick_ns = time.perf_counter_ns()
                torque = optional(self.control, "getJointTorques")
                latency_ms = (time.perf_counter_ns()-tick_ns)/1e6
                b = float(self.rx.getTimestamp())
                if torque is None:
                    self.info["unavailable"] = "关节力矩查询失败或返回值无效，已停止查询"
                    break
                if 0 <= b-a <= .040001 and latency_ms <= 40:
                    self.samples.append(((a+b)/2, begin-self.start+latency_ms/2000, latency_ms, torque))
        except Exception as exc:
            self.info["unavailable"] = str(exc)

    def close(self, rows):
        self.finish.set()
        if self.thread:
            self.thread.join()
        stamps = np.array([r["robot_s"] for r in rows])
        for row in rows:
            row[TORQUE] = [np.nan]*6
            row.update(dict.fromkeys(TIMING, np.nan))
        if not rows:
            return
        for stamp, host, latency, torque in self.samples:
            right = int(stamps.searchsorted(stamp))
            i = right if right == 0 or (right < len(stamps) and stamps[right]-stamp < stamp-stamps[right-1]) else right-1
            delta = 1000*(stamp-stamps[i])
            row = rows[i]
            if abs(delta) > 11 or np.isfinite(row["torque_robot_s"]) or max(abs(np.asarray(row["qd_rad_s"]))) > .005:
                continue
            row[TORQUE] = torque
            row.update(zip(TIMING, (host, stamp, latency, delta)))
            self.info["matched"] += 1
        self.info["rejected"] = self.info["attempts"]-self.info["matched"]
