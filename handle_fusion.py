"""固定支架 V2.3。构建可追溯的双向抓取与切换任务，生成过程不连接设备。"""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import argparse
import json
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from handle_trial import (load_candidate, digest, require, command_path, deviation, rotation_path, rotation_steps,
                          pose_matrix, TELEOP_PERIOD_S as DT)

BASE = Path(__file__).resolve().parent
DEFAULT = BASE/"handle_plans"/"A_to_B_20261225_171927_210973"/"offline_plan.npz"
KIND = "redhandle_fused_v2_2"
HOLD = 75
RATE = .1


@dataclass
class Task:
    path: Path
    sha: str
    rotation: object
    data: dict
    info: dict

    def verify(self):
        require(digest(self.path) == self.sha, "任务文件已改变，请重新加载。")
        self.rotation.verify()


def build(plan):
    direction = plan.report["direction"]
    start = direction[0]
    g = plan.report["grasp"]
    path = Path(g["path"])
    end = int(g["reference_index"])+1
    require(digest(path) == g["sha256"], "原始示教数据有变化。")
    with np.load(path,allow_pickle=False) as src:
        require(str(src["record_type"]) == "ordinary" and not bool(src["interrupted"])
                and str(src["robot_ip"]) == g["robot_ip"], "需要规划对应的完整普通示教。")
        require(src["sync_valid"][:end].all(), "接近段有缺失的同步反馈。")
        ts,q,tcp,opening = [np.asarray(src[k][:end],dtype=float) for k in
                            ("robot_timestamp_s","ur_q","actual_tcp_pose","gripper_open")]
    require(1 < end == len(ts) and q.shape == tcp.shape == (end,6) and opening.shape==(end,)
            and all(np.isfinite(x).all() for x in (ts,q,tcp,opening)), "示教维度或反馈异常。")
    require(np.all(np.diff(ts)>=0) and np.max(np.diff(ts))<=.06, "控制器时间倒退或缺帧。")
    require(opening[0]>.95 and opening.min()>=0 and opening.max()<=1, "示教必须以张开的夹爪起步。")
    # 一个 RTDE 帧可能被示教循环重复读取。保留该帧最后一个夹爪读数。
    keep = np.r_[np.diff(ts)>0,True]
    ts,q,tcp,opening = (x[keep] for x in (ts,q,tcp,opening))
    ts = ts-ts[0]
    require(1 <= ts[-1] <= 120 and np.max(abs(np.diff(q,axis=0)))<.08, "示教过长或关节跳变。")
    a = plan.arrays
    require(np.max(abs(q[-1]-a["q_rad"][0])) < 1e-6 and
            abs(opening[-1]-a["opening_reference"][0])<.002, f"{start} 位关节或开度不连续。")
    mm,deg = deviation(tcp[-1],a["target_base_tcp_m"][0])
    require(mm<.1 and deg<.1,f"{start} 位 TCP 不连续。")
    n = int(np.ceil(round(ts[-1]/(RATE*DT),6)))
    u = np.linspace(0, ts[-1], n+1)
    pre = CubicSpline(ts,q,bc_type="clamped")(u)
    pre[[0,-1]] = q[[0,-1]]
    orient = Slerp(ts,Rotation.from_rotvec(tcp[:,3:]))(u).as_rotvec()
    xyz = np.column_stack([np.interp(u,ts,col) for col in tcp[:,:3].T])
    grasp = np.interp(u,ts,opening)
    rq, angle, pose = command_path(plan,1.,RATE,q[-1])

    def join(first, second):
        return np.concatenate([first,np.repeat(first[-1:],HOLD,axis=0),second[1:]])
    joints = join(pre,rq)
    poses = join(np.column_stack([xyz,orient]),pose)
    gv = join(grasp,np.full(len(rq),grasp[-1]))
    phase = np.r_[np.zeros(n+1),np.ones(HOLD),np.full(len(rq)-1,2)].astype("uint8")
    data = dict(time_s=np.arange(len(joints))*DT, phase=phase, q_rad=joints, tcp_m_rad=poses,
                opening_reference=gv, theta_rad=join(np.zeros(n+1),angle))
    require(np.max(abs(joints))<=2*np.pi,"关节范围异常。")
    peaks = [float(np.max(abs(np.diff(joints,n=i,axis=0)))/DT**i) for i in (1,2,3)]
    require(peaks[0]<.15 and peaks[1]<3 and peaks[2]<20, f"融合轨迹差分筛查失败 {peaks}")
    rotations = Rotation.from_rotvec(poses[:,3:])
    require(np.max((rotations[:-1].inv()*rotations[1:]).magnitude())<.01,"TCP 姿态跳变。")
    info = dict(schema=KIND, direction=direction,teach=path.name,teach_sha256=g["sha256"],
                plan=plan.path.relative_to(BASE).as_posix(),plan_sha256=plan.hashes[0],
                report_sha256=plan.hashes[1],reference_index=end-1,source_frames=end,
                unique_frames=len(ts),**{start + "_index": n},rotation_start=n+HOLD,rate=RATE,
                interval_s=DT, duration_s=float(data["time_s"][-1]),points=len(joints),
                stages=["approach_and_grasp","hold_" + start,"rotate_" + direction],
                peak_qd_qdd_jerk=peaks,join_mm=float(mm),join_deg=float(deg),
                fixture_model=plan.report["identity"]["model_id"],fixture_teach=g["fixture_id"],
                warnings=plan.report["warnings"])
    plan.verify()
    return data,info


def grasp_index(task):
    # 沿用旧文件中的 A_index，反向文件保存 B_index。
    return task.info[task.info["direction"][0] + "_index"]


def timing(task, percent):
    # V2.2 文件仍按旧时间网格核对。只对执行副本还原示教的控制器时间。
    n = int(np.ceil(round(grasp_index(task)*task.info["rate"], 6)))
    steps = rotation_steps(task.rotation, percent)
    return dict(grasp_index=n, **{task.info["direction"][0]+"_index": n}, rotation_start=n+HOLD, grasp_s=n*DT, hold_s=HOLD*DT,
                rotation_s=steps*DT, duration_s=(n+HOLD+steps)*DT,
                rotation_percent=percent, grasp_percent=100)


def playback_data(task, percent):
    info = timing(task,percent)
    end = grasp_index(task)
    src = task.data
    axis = src["time_s"][:end+1]
    t = np.linspace(0.,axis[-1],info["grasp_index"]+1)
    pre = CubicSpline(axis,src["q_rad"][:end+1],bc_type="clamped")(t)
    pre[[0,-1]] = src["q_rad"][[0,end]]
    require(np.max(abs(np.diff(pre,axis=0)))/DT <= .15/task.info["rate"],
            "原速示教关节速度超出已核对的轨迹范围。")
    tcp = src["tcp_m_rad"][:end+1]
    xyz = np.column_stack([np.interp(t,axis,col) for col in tcp[:,:3].T])
    rot = Slerp(axis,Rotation.from_rotvec(tcp[:,3:].copy()))(t)
    opening = np.interp(t,axis,src["opening_reference"][:end+1])
    rq,angle,pose = rotation_path(task.rotation,percent,pre[-1])

    def join(first,second):
        return np.concatenate((first,np.repeat(first[-1:],HOLD,axis=0),second[1:]))
    joints = join(pre,rq)
    data = dict(time_s=np.arange(len(joints))*DT, q_rad=joints,
                tcp_m_rad=join(np.column_stack((xyz,rot.as_rotvec())),pose),
                opening_reference=join(opening,np.full(len(rq),opening[-1])),
                theta_rad=join(np.zeros(len(t)),angle))
    return data,info


def load_task(path):
    path=Path(path).resolve()
    sha=digest(path)
    with np.load(path,allow_pickle=False) as src:
        require(str(src["record_type"])==KIND and src["executable"].item() is False,"任务类型错误。")
        meta=json.loads(str(src["metadata_json"]))
        source=(BASE/meta["plan"]).resolve()
        require(source.is_relative_to((BASE/"handle_plans").resolve())
                and source.name=="offline_plan.npz","规划来源无效。")
        plan=load_candidate(source)
        expected,info=build(plan)
        require(info==meta,"任务元数据与来源不一致。")
        data={}
        for k,v in expected.items():
            x=src[k]
            require(x.shape==v.shape and np.isfinite(x).all()
                    and np.allclose(x,v,atol=1e-9,rtol=0),f"任务内容不符：{k}")
            x.flags.writeable=False
            data[k]=x
    task=Task(path,sha,plan,data,info)
    task.verify()
    return task


def generate(source=DEFAULT):
    plan=load_candidate(source)
    data,info=build(plan)
    folder=BASE/"handle_tasks"/datetime.now().strftime("grasp_"+info["direction"]+"_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    path=folder/"full_task.npz"
    content=json.dumps(info,ensure_ascii=False,indent=2)
    with path.open("xb") as f:
        np.savez_compressed(f,record_type=KIND,executable=False,metadata_json=content,**data)
    (folder/"task_report.json").write_text(content, encoding="utf-8")
    return load_task(path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="只生成 V2.3 任务文件，不连接设备")
    parser.add_argument("--plan",type=Path,default=DEFAULT)
    task=generate(parser.parse_args().plan)
    print(task.path)
    print(task.info)
