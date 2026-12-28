"""V2.5 固定支架双向任务。离线融合，读取时从来源重建并核对。"""
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from handle_plan import LEGACY_RETREAT_NOTE
from handle_fusion import BASE, DT, Task, load_task, playback_data, timing
from handle_kinematics import forward, pose_matrix
from handle_trial import digest, require, deviation, validate_joint_path

AUTO_KIND = "redhandle_autonomous_v2_5"
OUTPUT = BASE / "autonomous_tasks"
RETREATS = BASE / "retreat_records"
DEFAULT_RETREAT = 25
SETTLE = round(.5 / DT)
OPEN_MIN = .98


@dataclass
class AutonomousTask(Task):
    original: Task
    retreat: Path

    def verify(self):
        super().verify()
        self.original.verify()
        require(digest(self.retreat) == self.info["retreat_sha256"], "撤离示教有变化，请重新融合。")


def local_source(path, folder):
    p = Path(path).resolve()
    require(p.is_relative_to(folder.resolve()) and p.is_file() and p.suffix == ".npz",
            f"来源文件应位于 {folder.name} 目录下。")
    return p


def matching_task(retreat):
    """Use the stored digest, not the directory timestamp or fixture label."""
    with np.load(local_source(retreat, RETREATS), allow_pickle=False) as f:
        require(str(f.get("record_type")) == "retreat" and not bool(f["interrupted"]),
                "请选择未中断的撤离轨迹（不能使用单独的六维力记录）。")
        sha = str(f["source_task_sha256"])
    paths = [p for p in sorted((BASE/"handle_tasks").glob("*/full_task.npz")) if digest(p) == sha]
    require(paths, "找不到与撤离示教摘要一致的 full_task.npz。")
    return local_source(paths[0], BASE/"handle_tasks")


def read_retreat(path, task):
    with np.load(path, allow_pickle=False) as f:
        require(str(f["record_type"]) == "retreat" and not bool(f["interrupted"])
                and str(f["direction"]) == task.info["direction"]
                and str(f["source_task_sha256"]) == task.sha
                and str(f["robot_ip"]) == task.rotation.report["grasp"]["robot_ip"],
                "撤离记录的方向、来源、机器人或完成状态不符。")
        fixture = str(f.get("fixture_id", ""))
        t, u, a, g, q, v, p = [np.asarray(f[k], float) for k in (
            "timestamp", "robot_timestamp_s", "gripper_target_open", "gripper_open",
            "ur_q", "actual_qd", "actual_tcp_pose")]
        n = len(t)
        require(n >= 60 and all(x.shape == (n,) for x in (t,u,a,g))
                and all(x.shape == (n,6) for x in (q,v,p))
                and all(np.isfinite(x).all() for x in (t,u,a,g,q,v,p))
                and f["sync_valid"].shape == (n,) and f["sync_valid"].all(),
                "撤离轨迹不完整或含无效值。")
        require(np.array_equal(q[0], f["handover_q"]) and np.array_equal(p[0], f["handover_tcp"])
                and g[0] == f["handover_opening"], "接管记录不一致。")
    t = t - t[0]
    u = u - u[0]
    require(1 < t[-1] < 180 and np.all(np.diff(t)>=0) and np.max(np.diff(t)) < .12
            and np.all(np.diff(u)>=0) and np.max(np.diff(u)) <= .061 and np.max(abs(t-u)) < .12,
            "撤离时间戳倒退、丢帧或时钟偏差过大。")
    validate_joint_path(q)
    require(np.max(abs(np.diff(q,axis=0))) < .08 and min(a.min(),g.min()) >= 0
            and max(a.max(),g.max()) <= 1, "撤离关节跳变或夹爪开度异常。")
    return fixture, t, u, a, g, q, v, p


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x**3 * (10 - 15*x + 6*x*x)


def tcp_series(q, tool):
    poses = np.stack([forward(row, tool)[0] for row in q])
    return np.column_stack((poses[:,:3,3], Rotation.from_matrix(poses[:,:3,:3]).as_rotvec()))


def make_tail(path, task, prefix):
    fixture,t,u,a,g,q,v,p = read_retreat(path,task)
    end, pose, held = (prefix[k][-1] for k in ("q_rad","tcp_m_rad","opening_reference"))
    mm, deg = deviation(p[0], pose_matrix(pose))
    require(mm <= 2 and deg <= 1 and max(abs(q[0]-end)) <= .01
            and abs(g[0]-held) <= .02 and abs(a[0]-held) < .002,
            "撤离接管首帧与旋转终点不连续。")
    # Command events use the host clock. Do not discard them with duplicate RTDE samples.
    changes = np.flatnonzero(np.diff(a) != 0)+1
    require(len(changes) >= 2 and np.all(np.diff(a)>=0) and a[-1] >= .99
            and a[-1]-held > .1 and np.max(np.diff(a)) <= .15, "缺少完整、单调的松爪示教。")
    first, last = changes[[0,-1]]
    ticks = np.rint((t[changes]-t[first])/DT).astype(int)
    require(np.all(np.diff(ticks)>=5) and ticks[-1]*DT <= 15, "松爪指令间隔异常。")
    release = np.repeat(a[changes], np.diff(np.r_[ticks,ticks[-1]+1]))
    opened = np.flatnonzero((np.arange(len(t)) >= last) & (g >= .99))
    require(len(opened), "未记录到夹爪实际张开。")
    opened = int(opened[0])
    require(np.min(g[opened:]) >= OPEN_MIN, "示教夹爪张开后又闭合。")
    before = np.linalg.norm(p[:opened+1,:3]-p[0,:3], axis=1)*1000
    before_deg = np.rad2deg((Rotation.from_rotvec(p[0,3:]).inv() *
                            Rotation.from_rotvec(p[:opened+1,3:])).magnitude())
    require(before.max() <= 12 and before_deg.max() <= 4, "松爪前位移超出可校正范围，请重新示教。")
    # Anchor in a measured stationary interval AFTER open feedback, before departure.
    anchor = np.flatnonzero(t >= t[opened]+.25)
    require(len(anchor), "松爪后缺少停留。")
    anchor = int(anchor[0])
    stable = (t >= t[opened]+.10) & (t <= t[anchor]+.10)
    require(np.max(abs(v[stable])) < .03 and np.max(abs(q[stable]-q[anchor])) < .003,
            "松爪后没有独立的静止段，请先停稳再撤离。")
    require(t[-1]-t[anchor] > .6 and np.max(abs(v[t>=t[-1]-.25])) < .01,
            "撤离末端未停稳。")
    keep = np.r_[True,np.diff(u)>0] & (u>=u[anchor])
    axis = u[keep]-u[anchor]
    raw = q[keep]
    xyz = p[keep,:3]
    require(len(axis)>20 and axis[0]==0, "独立撤离反馈帧不足。")
    dist = np.linalg.norm(xyz-xyz[0],axis=1)
    # Keep the demonstrated relative movement near the handle. Only recover the
    # absolute taught joint path after the last point within 50 mm of the anchor.
    far = np.flatnonzero(dist < .05)[-1]+1
    require(far < len(axis) and axis[-1]-axis[far] >= 1.2, "撤离距离或远端过渡时间不足。")
    grid = np.linspace(0,axis[-1],round(axis[-1]/DT)+1)
    curve = CubicSpline(axis, raw, bc_type="clamped")(grid)
    filtered = gaussian_filter1d(curve, .045/DT, axis=0, mode="nearest")
    # Smooth the stationary ends and keep the exact final sample.
    filtered = raw[0] + (filtered-raw[0])*smoothstep(grid/.20)[:,None]
    filtered = raw[-1] + (filtered-raw[-1])*smoothstep((grid[-1]-grid)/.20)[:,None]
    correction = end - raw[0]
    require(max(abs(correction)) < .06, "松爪后关节修正过大。")
    weight = 1-smoothstep((grid-axis[far])/1.)
    tail = filtered + weight[:,None]*correction
    tail[0],tail[-1] = end,raw[-1]
    validate_joint_path(tail)
    tool = np.linalg.inv(forward(end)[0]) @ pose_matrix(pose)
    tcp = tcp_series(tail,tool)
    tcp[0] = pose
    raw_tcp = tcp_series(raw,tool)
    model_error = np.linalg.norm(raw_tcp[:,:3]-xyz,axis=1)*1000
    model_deg = np.rad2deg((Rotation.from_rotvec(raw_tcp[:,3:]).inv() *
                            Rotation.from_rotvec(p[keep,3:])).magnitude())
    require(model_error.max() < 3 and model_deg.max() < 1, "撤离反馈与局部运动学不一致，请核对 TCP。")
    peaks = [float(np.max(abs(np.diff(tail,n=k,axis=0)))/DT**k) for k in (1,2,3)]
    require(peaks[0] < 1.5 and peaks[1] < 15 and peaks[2] < 500, f"撤离动态筛查失败 {peaks}")
    require(np.max(np.linalg.norm(np.diff(tcp[:,:3],axis=0),axis=1)) < .005,
            "撤离 TCP 相邻位置变化过大。")
    report = dict(fixture_retreat=fixture, join_mm=float(mm),join_deg=float(deg),
                  pre_open_peak_mm=float(before.max()),pre_open_peak_deg=float(before_deg.max()),
                  open_start_s=float(t[first]),open_target_s=float(t[last]),open_actual_s=float(t[opened]),
                  anchor_s=float(t[anchor]),correction_rad=correction.tolist(),
                  fade_start_s=float(axis[far]),peak_qd_qdd_jerk=peaks,
                  fk_max_mm=float(model_error.max()),fk_max_deg=float(model_deg.max()),
                  recorded_frames=len(t),unique_frames=int((np.diff(u)>0).sum()+1),
                  opening_commands=len(changes),final_opening=float(release[-1]))
    return release,tail,tcp,report


def assemble(prefix, timing_info, release, tail, poses):
    n = len(prefix["q_rad"])
    start = n + SETTLE
    depart = start + len(release)
    end = depart + len(tail)
    phase = np.zeros(end, dtype=np.uint8)
    phase[timing_info["grasp_index"]+1:timing_info["rotation_start"]] = 1
    phase[timing_info["rotation_start"]:n] = 2
    phase[n:start] = 3
    phase[start:depart] = 4
    phase[depart:] = 5
    def extend(key, extra):
        a = prefix[key]
        return np.concatenate((a,np.repeat(a[-1:],depart-n,axis=0),extra))
    held = prefix["opening_reference"]
    data = dict(time_s=np.arange(end)*DT, phase=phase,
                q_rad=extend("q_rad",tail),tcp_m_rad=extend("tcp_m_rad",poses),
                opening_reference=np.r_[held,np.full(SETTLE,held[-1]),release,np.full(len(tail),release[-1])],
                theta_rad=extend("theta_rad",np.full(len(tail),prefix["theta_rad"][-1])))
    validate_joint_path(data["q_rad"])
    return data, dict(timing_info,rotation_end=n-1,release_start=start,retreat_start=depart,
                      hold_after_rotation_s=SETTLE*DT,release_s=len(release)*DT,
                      retreat_s=len(tail)*DT,duration_s=(end-1)*DT)


def build(task, path):
    sha = digest(path)
    prefix, spec = playback_data(task,100)
    release,tail,tcp,report = make_tail(path,task,prefix)
    data, stages = assemble(prefix,spec,release,tail,tcp)
    warnings = list(task.info["warnings"])
    warnings.append(f"已排除接管至开爪期间最大 {report['pre_open_peak_mm']:.2f} mm 位移。"
                    "须核实无需夹持卸载、原位张开空间与修正后的撤离路径。")
    ids = [task.info["fixture_model"],task.info["fixture_teach"],report["fixture_retreat"]]
    if all(ids) and len(set(ids)) != 1:
        warnings.append(LEGACY_RETREAT_NOTE)
    info = dict(schema=AUTO_KIND,direction=task.info["direction"],teach=task.info["teach"],
                full=task.path.relative_to(BASE).as_posix(), full_sha256=task.sha,
                retreat=path.relative_to(BASE).as_posix(),retreat_sha256=sha,
                fixture_ids=ids, warnings=warnings,reference=stages,validation=report,
                phases=["grasp","hold","rotate","settle","release","retreat"],
                interval_s=DT,reference_percent=100,collision_checked=False)
    task.verify()
    require(digest(path)==sha,"读取期间撤离记录发生变化。")
    return data,info


def load_auto(path):
    path = Path(path).resolve()
    sha = digest(path)
    with np.load(path,allow_pickle=False) as z:
        require(str(z["record_type"])==AUTO_KIND and z["executable"].item() is False,
                "自主任务格式错误。")
        meta = json.loads(str(z["metadata_json"]))
        task = load_task(local_source(BASE/meta["full"], BASE/"handle_tasks"))
        retreat = local_source(BASE/meta["retreat"], RETREATS)
        expected,info = build(task,retreat)
        require(meta==info,"自主任务来源或验证数据已改变，请重新生成。")
        for k,v in expected.items():
            x = z[k]
            require(x.shape==v.shape and x.dtype==v.dtype and np.allclose(x,v,atol=1e-9,rtol=0),
                    f"自主任务内容不符：{k}")
            v.flags.writeable=False
    auto = AutonomousTask(path,sha,task.rotation,expected,info,task,retreat)
    auto.verify()
    return auto


def retreat_steps(task,percent):
    require(10 <= percent <= 100,"撤离速度须在 10%–100% 之间。")
    steps = len(task.data["q_rad"])-1-task.info["reference"]["retreat_start"]
    return int(np.ceil(steps*100/percent))


def auto_duration(task,rotation_percent,retreat_percent):
    d = timing(task.original,rotation_percent)
    ref = task.info["reference"]
    return (d["duration_s"] + ref["hold_after_rotation_s"] + ref["release_s"]
            + (retreat_steps(task,retreat_percent)+1)*DT)


def auto_playback(task, rotation_percent, retreat_percent):
    """Regenerate the original prefix, scaling only rotation and free withdrawal."""
    prefix, spec = playback_data(task.original,rotation_percent)
    ref = task.info["reference"]
    k = ref["retreat_start"]
    release = task.data["opening_reference"][ref["release_start"]:k]
    q = task.data["q_rad"][k:]
    p = task.data["tcp_m_rad"][k:]
    axis = np.arange(len(q))*DT
    grid = np.linspace(0,axis[-1],retreat_steps(task,retreat_percent)+1)
    if retreat_percent != 100:
        q = CubicSpline(axis,q,bc_type="clamped")(grid)
        xyz = CubicSpline(axis,p[:,:3],bc_type="clamped")(grid)
        rot = Slerp(axis,Rotation.from_rotvec(p[:,3:].copy()))(grid)
        p = np.column_stack((xyz,rot.as_rotvec()))
    require(np.max(abs(q[0]-prefix["q_rad"][-1])) < 1e-9,"撤离衔接不连续。")
    data, spec = assemble(prefix,spec,release,q,p)
    spec["retreat_percent"] = retreat_percent
    return data,spec


def plot_task(task):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib as mpl
    a = task.data
    ref = task.info["reference"]
    i,j,k = (ref[key] for key in ("rotation_end","release_start","retreat_start"))
    t = a["time_s"]
    with np.load(task.retreat, allow_pickle=False) as f:
        raw = f["actual_tcp_pose"][:,:3]*1000
        ts = f["timestamp"]
    with mpl.rc_context({"font.size":10,"font.family":"Microsoft YaHei","axes.unicode_minus":False}):
        fig = Figure(figsize=(11,8),dpi=130,layout="constrained")
        FigureCanvasAgg(fig)
        fig.suptitle(task.info["direction"].replace("_to_"," → ")+"   |   V2.6 自主任务   |   旋转和撤离均为 100% 的参考时间")
        grid = fig.add_gridspec(3,2)
        ax = fig.add_subplot(grid[0,:])
        ax.plot(t,a["opening_reference"],color="#147b77")
        for idx, name in [(ref["grasp_index"],"夹持"), (i,"旋转结束"), (k,"撤离")]:
            ax.axvline(t[idx],ls=":",color="#456")
            ax.text(t[idx]+(.16 if idx==k else -.16),.55,name,va="center",ha="left" if idx==k else "right")
        ax.set(xlabel="参考时间 (s)",ylabel="夹爪目标开度",ylim=(0,1.08))
        ax.grid(alpha=.2)
        ax = fig.add_subplot(grid[1,:])
        mask = ts <= task.info["validation"]["anchor_s"]
        ax.plot(ts[mask],np.linalg.norm(raw[mask]-raw[0],axis=1),color="#bc572a",label="原示教 TCP 位移")
        ax.plot(ts[mask],np.zeros(mask.sum()),color="#147b77",label="原位松爪指令位移")
        ax.axvline(task.info["validation"]["open_actual_s"],ls=":",color="#456",label="实测开度首次达到 0.99")
        ax.set(xlabel="原示教接管后的时间 (s)",ylabel="相对起点位移 (mm)")
        ax.grid(alpha=.2)
        ax.legend(loc="best")
        anchor = np.searchsorted(ts,task.info["validation"]["anchor_s"])
        planned = a["tcp_m_rad"][k:,:3]*1000
        for col,axis in enumerate((0,1)):
            ax = fig.add_subplot(grid[2,col])
            for pts,label,color in [(raw[anchor:],"示教撤离","#bc572a"),(planned,"修正路径","#147b77")]:
                ax.plot(pts[:,axis],pts[:,2],label=label,color=color)
                ax.scatter(*pts[0,[axis,2]],color=color,s=20)
            ax.set(xlabel="XY"[axis]+" (mm)",ylabel="Z (mm)",title="撤离路径投影（圆点为起点）")
            ax.grid(alpha=.2)
            ax.legend()
        fig.savefig(task.path.with_name("trajectory.png"))


def generate_auto(retreat, output=OUTPUT):
    path = local_source(retreat, RETREATS)
    task = load_task(matching_task(path))
    data,info = build(task,path)
    folder = Path(output)/datetime.now().strftime("auto_"+info["direction"]+"_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    dest = folder/"autonomous_task.npz"
    content = json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)
    with dest.open("xb") as out:
        np.savez_compressed(out,record_type=AUTO_KIND,executable=False,metadata_json=content,**data)
    result = load_auto(dest)
    (folder/"validation.json").write_text(content,encoding="utf8")
    plot_task(result)
    return result

