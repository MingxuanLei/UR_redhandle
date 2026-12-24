#!/usr/bin/env python3
"""UR5e / PolyScope 5.6+ Dashboard 电源 GUI，仅使用 Python 标准库。

运行: python ur5e_power_gui.py
演示: python ur5e_power_gui.py --demo
本脚本只控制机械臂电源及制动器，不执行运动程序，不关闭控制柜。
"""

from __future__ import annotations

import argparse
import ipaddress
import queue
import socket
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Callable


DEFAULT_IP = "192.168.3.15"
DEFAULT_PORT = 29999
SAFE_TO_START = {"NORMAL", "REDUCED"}
MODE_LABELS = {
    "POWER_OFF": "已下电", "POWER_ON": "正在上电", "IDLE": "已上电，未松闸",
    "RUNNING": "已松闸 / 就绪", "BOOTING": "正在启动", "BACKDRIVE": "反驱模式",
    "CONFIRM_SAFETY": "需现场确认安全配置", "DISCONNECTED": "机械臂未连接",
    "NO_CONTROLLER": "控制器不可用",
}


class DashboardError(RuntimeError):
    """Dashboard 命令、状态或操作失败。"""


class TransportError(DashboardError):
    """连接失效；命令可能已被接收，禁止自动重发。"""


class ActionCancelled(DashboardError):
    """取消尚未发送的后续步骤。"""


class DashboardClient:
    """一个工作线程独占一个 TCP 连接；按换行分帧，一问一答。"""

    def __init__(self, host: str, port: int = DEFAULT_PORT, timeout: float = 3.0,
                 log: Callable[[str], None] = lambda _: None):
        self.host, self.port, self.timeout, self.log = host, port, timeout, log
        self.sock: socket.socket | None = None
        self.buffer = b""

    @property
    def connected(self) -> bool:
        return self.sock is not None

    def connect(self) -> str:
        self.close()
        try:
            self.sock = socket.create_connection((self.host, self.port), self.timeout)
            greeting = self._readline(time.monotonic() + self.timeout)
            if "dashboard server" not in greeting.lower():
                raise TransportError(f"目标不是预期的 Dashboard Server：{greeting}")
        except (OSError, TransportError) as exc:
            self.close()
            raise TransportError(f"连接失败 {self.host}:{self.port}：{exc}") from exc
        self.log(f"连接 {self.host}:{self.port}；{greeting}")
        return greeting

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
        self.buffer = b""

    def _readline(self, deadline: float) -> str:
        assert self.sock is not None
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TransportError("等待完整响应超时")
            self.sock.settimeout(remaining)
            chunk = self.sock.recv(4096)
            if not chunk:
                raise TransportError("对端已关闭连接")
            self.buffer += chunk
            if len(self.buffer) > 65536:
                raise TransportError("响应超过长度限制")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.rstrip(b"\r").decode("utf-8", errors="replace")

    def query(self, command: str) -> str:
        if self.sock is None:
            raise TransportError("尚未连接机器人")
        if "\n" in command or "\r" in command:
            raise ValueError("一条请求只能包含一条命令")
        # 状态轮询不刷屏；实际控制命令保留完整往返日志。
        control = command in {"power on", "power off", "brake release", "stop"}
        if control:
            self.log(f">> {command}")
        try:
            deadline = time.monotonic() + self.timeout
            self.sock.settimeout(self.timeout)
            self.sock.sendall((command + "\n").encode("ascii"))
            response = self._readline(deadline)
        except (OSError, TransportError) as exc:
            self.close()
            raise TransportError(
                f"通信失败（{command}）：{exc}。命令结果可能未知，"
                "已断开且不会自动重发；请核实示教器状态后手动重连。"
            ) from exc
        if control:
            self.log(f"<< {response}")
        return response


class DemoDashboardClient:
    """内存模拟器，不创建 socket，不连接任何真实设备。"""

    def __init__(self, log: Callable[[str], None] = lambda _: None):
        self.log = log
        self.connected = False
        self.mode = "POWER_OFF"
        self.remote = True
        self.safety = "NORMAL"
        self.program_running = False
        self.pending: tuple[float, str] | None = None

    def connect(self) -> str:
        self.connected = True
        self.log("[演示] 已连接内存模拟器；没有网络通信。")
        return "Connected: Universal Robots Dashboard Server (DEMO)"

    def close(self) -> None:
        self.connected = False

    def query(self, command: str) -> str:
        if not self.connected:
            raise TransportError("模拟连接已断开")
        if self.pending and time.monotonic() >= self.pending[0]:
            self.mode, self.pending = self.pending[1], None
        replies = {
            "PolyscopeVersion": "URSoftware 5.25.1 (DEMO)",
            "robotmode": f"Robotmode: {self.mode}",
            "safetystatus": f"Safetystatus: {self.safety}",
            "is in remote control": str(self.remote).lower(),
            "running": f"Program running: {str(self.program_running).lower()}",
        }
        if command in replies:
            return replies[command]
        self.log(f"[演示] >> {command}")
        if command == "stop":
            self.program_running = False
            response = "Stopped"
        elif command == "power on":
            self.mode = "POWER_ON"
            self.pending = (time.monotonic() + 0.8, "IDLE")
            response = "Powering on"
        elif command == "brake release":
            self.pending = (time.monotonic() + 0.8, "RUNNING")
            response = "Brake releasing"
        elif command == "power off":
            self.pending = (time.monotonic() + 0.8, "POWER_OFF")
            response = "Powering off"
        else:
            response = f"Unknown command: {command}"
        self.log(f"[演示] << {response}")
        return response


@dataclass(frozen=True)
class RobotStatus:
    mode: str
    safety: str
    remote: bool
    program_running: bool


class PowerController:
    """上/下电状态机。接收确认不等于完成，必须查询最终 robotmode。"""

    def __init__(self, client: DashboardClient | DemoDashboardClient,
                 log: Callable[[str], None] = lambda _: None,
                 on_status: Callable[[RobotStatus], None] = lambda _: None,
                 cancel: threading.Event | None = None,
                 transition_timeout: float = 40.0, poll_interval: float = 0.4):
        self.client, self.log, self.on_status = client, log, on_status
        self.cancel = cancel if cancel is not None else threading.Event()
        self.transition_timeout, self.poll_interval = transition_timeout, poll_interval

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise ActionCancelled("已取消后续步骤；已发送的命令无法撤回，断开不会使机械臂下电。")

    @staticmethod
    def _field(response: str, prefix: str) -> str:
        if not response.lower().startswith(prefix.lower() + ":"):
            raise DashboardError(f"无法识别状态响应：{response}；要求 PolyScope 5.6+ Dashboard。")
        result = response.split(":", 1)[1].strip().upper()
        if not result:
            raise DashboardError(f"状态响应为空：{response}")
        return result

    def status(self) -> RobotStatus:
        mode = self._field(self.client.query("robotmode"), "Robotmode")
        safety = self._field(self.client.query("safetystatus"), "Safetystatus")
        remote = self.client.query("is in remote control").strip().lower()
        running = self._field(self.client.query("running"), "Program running")
        if remote not in {"true", "false"} or running not in {"TRUE", "FALSE"}:
            raise DashboardError(f"无法识别远程/程序状态：{remote} / {running}")
        result = RobotStatus(mode, safety, remote == "true", running == "TRUE")
        self.on_status(result)
        return result

    @staticmethod
    def _require_remote(status: RobotStatus) -> None:
        if not status.remote:
            raise DashboardError("机器人处于本地模式。请在示教器选择 Remote Control 后断开并重新连接。")

    def _require_start(self, status: RobotStatus) -> None:
        self._check_cancel()
        self._require_remote(status)
        if status.safety not in SAFE_TO_START:
            raise DashboardError(f"当前安全状态为 {status.safety}，禁止上电/松闸；请在现场查明并处理原因。")
        if status.program_running:
            raise DashboardError("机器人已有程序运行；请先在现场处理，避免与其他控制来源冲突。")

    def _expect(self, command: str, expected: str) -> None:
        self._check_cancel()
        response = self.client.query(command)
        if response.strip().lower() != expected.lower():
            raise DashboardError(f"{command} 未获预期确认：{response}。后续步骤已停止。")

    def _wait(self, predicate: Callable[[RobotStatus], bool], description: str,
              starting: bool = False) -> RobotStatus:
        deadline = time.monotonic() + self.transition_timeout
        while True:
            self._check_cancel()
            status = self.status()
            if starting:
                self._require_start(status)
            if predicate(status):
                return status
            if time.monotonic() >= deadline:
                raise DashboardError(
                    f"等待{description}超时（{self.transition_timeout:g} 秒），"
                    f"最后状态 {status.mode} / {status.safety}。不会重发或继续松闸，请查看示教器。"
                )
            self.cancel.wait(self.poll_interval)

    def power_on(self) -> RobotStatus:
        status = self.status()
        self._require_start(status)
        if status.mode in {"IDLE", "RUNNING"}:
            self.log(f"机械臂已经上电（{status.mode}），不重复发送 power on。")
            return status
        if status.mode != "POWER_OFF":
            raise DashboardError(f"当前模式 {status.mode}，请等待稳定为 POWER_OFF 后再上电。")
        self._expect("power on", "Powering on")
        self.log("上电请求已接收，等待 IDLE（尚未松闸）……")
        return self._wait(lambda s: s.mode == "IDLE", "上电完成 IDLE", starting=True)

    def startup(self) -> RobotStatus:
        status = self.power_on()
        if status.mode == "RUNNING":
            self.log("机械臂已经处于 RUNNING / 就绪状态。")
            return status
        # 上电完成后重新检查，防止过渡期间模式、安全状态发生变化。
        status = self.status()
        self._require_start(status)
        if status.mode != "IDLE":
            raise DashboardError(f"松闸前模式变为 {status.mode}，已停止后续步骤。")
        self._expect("brake release", "Brake releasing")
        self.log("松闸请求已接收，等待 RUNNING / 就绪……")
        return self._wait(lambda s: s.mode == "RUNNING", "松闸完成 RUNNING", starting=True)

    def power_off(self) -> RobotStatus:
        status = self.status()
        self._check_cancel()
        self._require_remote(status)
        # 下电不要求 NORMAL，保护停止等状态下仍可尝试正常下电。
        if status.mode == "POWER_OFF":
            self.log("机械臂已经下电，不重复发送 power off。")
            return status
        if status.program_running:
            self._expect("stop", "Stopped")
            self.log("已请求停止程序，等待程序停止后下电……")
            self._wait(lambda s: not s.program_running, "程序停止")
        self._expect("power off", "Powering off")
        self.log("下电请求已接收，等待 POWER_OFF……")
        return self._wait(lambda s: s.mode == "POWER_OFF", "下电完成 POWER_OFF")


class DashboardWorker(threading.Thread):
    """所有网络通信都在同一后台线程；通过事件队列通知 Tk 主线程。"""

    def __init__(self, events: queue.Queue, timeout: float, transition_timeout: float):
        super().__init__(name="ur-dashboard", daemon=True)
        self.events = events
        self.jobs: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.stopping = threading.Event()
        self.timeout, self.transition_timeout = timeout, transition_timeout
        self.client: DashboardClient | DemoDashboardClient | None = None
        self.controller: PowerController | None = None

    def emit(self, kind: str, value=None) -> None:
        self.events.put((kind, value))

    def log(self, text: str) -> None:
        self.emit("log", text)

    def disconnect(self) -> None:
        if self.client is not None:
            self.client.close()
        self.client = self.controller = None
        self.emit("connection", False)

    def run(self) -> None:
        next_poll = 0.0
        while not self.stopping.is_set():
            if self.cancel.is_set():
                self.disconnect()
                # 用户可能在后台取到任务之前取消；丢弃排队任务，不能清除
                # cancel 后又执行原先的连接/电源操作。
                while True:
                    try:
                        self.jobs.get_nowait()
                    except queue.Empty:
                        break
                self.cancel.clear()
                self.log("连接已断开；此操作不改变机械臂电源状态。")
                self.emit("done")
            try:
                action, options = self.jobs.get(timeout=0.2)
            except queue.Empty:
                if self.controller is not None and time.monotonic() >= next_poll:
                    try:
                        self.controller.status()
                    except DashboardError as exc:
                        self.log(f"状态查询失败：{exc}")
                        self.disconnect()
                    next_poll = time.monotonic() + 1.0
                continue
            try:
                if self.cancel.is_set() or self.stopping.is_set():
                    raise ActionCancelled("操作已取消。")
                if action == "connect":
                    self.client = (DemoDashboardClient(self.log) if options["demo"] else
                                   DashboardClient(options["host"], options["port"], self.timeout, self.log))
                    self.client.connect()
                    version = self.client.query("PolyscopeVersion")
                    self.log(f"控制器版本：{version}")
                    self.controller = PowerController(
                        self.client, self.log, lambda s: self.emit("status", s),
                        self.cancel, self.transition_timeout,
                    )
                    self.controller.status()
                    self.emit("connection", True)
                    self.emit("version", version)
                    self.log("连接和状态检查完成；连接本身不会上电。")
                elif self.controller is not None:
                    getattr(self.controller, action)()
                    self.log({"startup": "启动完成：机械臂就绪，未播放运动程序。",
                              "power_on": "上电操作完成，请查看当前模式。",
                              "power_off": "下电完成：已确认 POWER_OFF，控制柜保持运行。",
                              "status": "状态已刷新。"}[action])
                else:
                    raise DashboardError("请先连接机器人。")
            except ActionCancelled as exc:
                self.log(str(exc))
            except (DashboardError, OSError) as exc:
                self.log(f"操作未完成：{exc}")
                self.emit("error", str(exc))
                if action == "connect" or isinstance(exc, TransportError):
                    self.disconnect()
            except Exception as exc:
                # 未预期错误同样关闭连接，不保留可执行控制命令的未知状态。
                self.log(f"未预期错误：{type(exc).__name__}: {exc}")
                self.emit("error", f"{type(exc).__name__}: {exc}")
                self.disconnect()
            finally:
                self.emit("done")
                next_poll = time.monotonic() + 1.0
        self.disconnect()


class PowerGUI:
    def __init__(self, root: tk.Tk, args: argparse.Namespace):
        self.root = root
        self.connected = self.busy = self.closing = False
        self.last_status: RobotStatus | None = None
        self.events: queue.Queue = queue.Queue()
        self.worker = DashboardWorker(self.events, args.timeout, args.wait_timeout)
        self.host = tk.StringVar(value=args.host)
        self.port = tk.StringVar(value=str(args.port))
        self.demo = tk.BooleanVar(value=args.demo)
        self.confirmed = tk.BooleanVar(value=False)
        self.connection_text = tk.StringVar(value="未连接")
        self.mode_text = tk.StringVar(value="—")
        self.safety_text = tk.StringVar(value="—")
        self.remote_text = tk.StringVar(value="—")
        self.program_text = tk.StringVar(value="—")
        self.version_text = tk.StringVar(value="要求：UR5e / PolyScope 5.6+ / Dashboard Server")
        self.operation_text = tk.StringVar(value="填写机器人 IP，然后点击连接。可勾选演示模式离线体验。")
        self._build()
        self.worker.start()
        self.root.after(80, self._drain)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._log("程序已启动，尚未建立连接，也未发送任何机器人控制命令。")

    def _build(self) -> None:
        self.root.title("UR5e 机械臂电源控制")
        self.root.geometry("940x780")
        self.root.minsize(820, 700)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TButton", padding=(12, 8), font=("Microsoft YaHei UI", 10))
        style.configure("TLabel", font=("Microsoft YaHei UI", 10))
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Hint.TLabel", foreground="#586678")
        style.configure("Status.TLabel", foreground="#174d80", font=("Microsoft YaHei UI", 11, "bold"))
        outer = ttk.Frame(self.root, padding=20)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="UR5e 机械臂电源控制", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Dashboard Server  ·  上电 / 松闸 / 下电", style="Hint.TLabel").pack(anchor="w", pady=(4, 12))

        connection = ttk.LabelFrame(outer, text="连接设置", padding=12)
        connection.pack(fill="x")
        ttk.Label(connection, text="机器人 IP").grid(row=0, column=0, padx=(0, 8))
        self.host_entry = ttk.Entry(connection, textvariable=self.host, width=19)
        self.host_entry.grid(row=0, column=1, sticky="ew")
        ttk.Label(connection, text="端口").grid(row=0, column=2, padx=(12, 8))
        self.port_entry = ttk.Entry(connection, textvariable=self.port, width=7)
        self.port_entry.grid(row=0, column=3)
        self.connect_button = ttk.Button(connection, text="连接", command=self._connect)
        self.connect_button.grid(row=0, column=4, padx=(16, 8))
        self.disconnect_button = ttk.Button(connection, text="取消 / 断开", command=self._disconnect, state="disabled")
        self.disconnect_button.grid(row=0, column=5)
        connection.columnconfigure(1, weight=1)
        self.demo_check = ttk.Checkbutton(connection, text="演示模式（不连接真实机器人）", variable=self.demo)
        self.demo_check.grid(row=1, column=0, columnspan=4, sticky="w", pady=(10, 0))
        ttk.Label(connection, textvariable=self.connection_text, style="Status.TLabel").grid(row=1, column=4, columnspan=2, pady=(10, 0))

        status_frame = ttk.LabelFrame(outer, text="实时状态（空闲时约每秒刷新）", padding=12)
        status_frame.pack(fill="x", pady=12)
        for row, (label, variable) in enumerate([
            ("机械臂模式", self.mode_text), ("安全状态", self.safety_text),
            ("远程控制", self.remote_text), ("程序运行", self.program_text),
        ]):
            ttk.Label(status_frame, text=label, width=12).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Label(status_frame, textvariable=variable, style="Status.TLabel").grid(row=row, column=1, sticky="w")
        ttk.Label(status_frame, textvariable=self.version_text, style="Hint.TLabel").grid(row=4, column=0, columnspan=2, sticky="w", pady=(6, 0))

        actions = ttk.LabelFrame(outer, text="电源操作", padding=12)
        actions.pack(fill="x")
        self.confirm_check = ttk.Checkbutton(
            actions, text="我已确认现场可上电 / 松闸，机器人及负载安装可靠，作业区域安全。",
            variable=self.confirmed, command=self._buttons,
        )
        self.confirm_check.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))
        self.start_button = ttk.Button(actions, text="一键启动（上电 + 松闸）", command=lambda: self._action("startup"))
        self.on_button = ttk.Button(actions, text="仅上电（不松闸）", command=lambda: self._action("power_on"))
        self.off_button = ttk.Button(actions, text="机械臂下电", command=lambda: self._action("power_off"))
        self.refresh_button = ttk.Button(actions, text="刷新状态", command=lambda: self._submit("status"))
        for column, button in enumerate([self.start_button, self.on_button, self.off_button, self.refresh_button]):
            button.grid(row=1, column=column, sticky="ew", padx=(0, 8) if column < 3 else 0)
            actions.columnconfigure(column, weight=1)
        ttk.Label(actions, text="下电保留控制柜运行。关闭窗口或断开连接不会下电。此界面不能替代实体急停。",
                  style="Hint.TLabel").grid(row=2, column=0, columnspan=4, sticky="w", pady=(10, 0))
        ttk.Label(outer, textvariable=self.operation_text, wraplength=850).pack(anchor="w", pady=(10, 6))
        # 先给底栏分配空间，让高 DPI / 较小窗口中的日志区域收缩，
        # 而不是把“保存日志”按钮挤到窗口之外。
        ttk.Button(outer, text="保存当前日志…", command=self._save_log).pack(side="bottom", anchor="e", pady=(8, 0))
        logs = ttk.Frame(outer)
        logs.pack(fill="both", expand=True)
        self.log_widget = scrolledtext.ScrolledText(logs, height=6, state="disabled", wrap="word",
                                                   font=("Microsoft YaHei UI", 9), background="#f6f8fb")
        self.log_widget.pack(fill="both", expand=True)
        self._buttons()

    def _buttons(self) -> None:
        idle = self.connected and not self.busy and not self.closing
        editable = not self.connected and not self.busy and not self.closing
        for widget in [self.host_entry, self.port_entry, self.demo_check, self.connect_button]:
            widget.configure(state="normal" if editable else "disabled")
        self.disconnect_button.configure(state="normal" if (self.connected or self.busy) and not self.closing else "disabled")
        status = self.last_status
        remote = bool(status and status.remote)
        start_allowed = bool(idle and remote and status.safety in SAFE_TO_START
                             and not status.program_running and self.confirmed.get()
                             and status.mode in {"POWER_OFF", "IDLE", "RUNNING"})
        for widget in [self.start_button, self.on_button]:
            widget.configure(state="normal" if start_allowed else "disabled")
        self.off_button.configure(state="normal" if idle and remote else "disabled")
        self.refresh_button.configure(state="normal" if idle else "disabled")
        self.confirm_check.configure(state="normal" if idle else "disabled")

    def _connect(self) -> None:
        try:
            host = self.host.get().strip()
            if not self.demo.get():
                ipaddress.ip_address(host)
            port = int(self.port.get())
            if not 1 <= port <= 65535:
                raise ValueError("端口必须在 1～65535 之间")
        except ValueError as exc:
            messagebox.showerror("连接设置有误", f"请输入有效的机器人 IP 和端口。\n{exc}", parent=self.root)
            return
        self.confirmed.set(False)
        self._submit("connect", {"host": host, "port": port, "demo": self.demo.get()})

    def _submit(self, action: str, options: dict | None = None) -> None:
        if self.busy or self.closing:
            return
        if action != "connect" and not self.connected:
            return
        self.busy = True
        self.operation_text.set({"connect": "正在连接……", "startup": "正在上电并松闸，请等待最终状态确认……",
                                 "power_on": "正在上电……", "power_off": "正在停止程序并下电……",
                                 "status": "正在刷新状态……"}[action])
        self._buttons()
        self.worker.jobs.put((action, options or {}))

    def _action(self, action: str) -> None:
        if action in {"startup", "power_on"} and not self.confirmed.get():
            return
        target = "演示模拟器" if self.demo.get() else f"{self.host.get()}:{self.port.get()}"
        description = {
            "startup": "将给机械臂上电并释放制动器。松闸时机械臂可能轻微移动。\n不会播放运动程序。",
            "power_on": "将给机械臂上电，不主动发送松闸命令。",
            "power_off": "将先停止正在运行的程序（如有），再给机械臂下电。\n请确认工件、负载和外围设备允许停止及下电。控制柜保持运行。",
        }[action]
        if messagebox.askyesno("确认电源操作", f"目标：{target}\n\n{description}\n\n确认执行？", parent=self.root):
            self._submit(action)

    def _disconnect(self) -> None:
        self.worker.cancel.set()
        self.operation_text.set("正在取消尚未发送的步骤并断开连接；已经发送的命令无法撤回。")
        self.busy = True
        self._buttons()
        self.disconnect_button.configure(state="disabled")

    def _log(self, message: str) -> None:
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", f"[{datetime.now():%H:%M:%S}] {message}\n")
        # 限制显示缓存，避免长期运行时无限占用内存。
        if int(self.log_widget.index("end-1c").split(".")[0]) > 2500:
            self.log_widget.delete("1.0", "501.0")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def _drain(self) -> None:
        for _ in range(200):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._log(value)
            elif kind == "connection":
                self.connected = value
                self.connection_text.set(("演示已连接" if self.demo.get() else "真实设备已连接") if value else "未连接")
                if not value:
                    self.last_status = None
                    self.confirmed.set(False)
                    for variable in [self.mode_text, self.safety_text, self.remote_text, self.program_text]:
                        variable.set("未知（未连接）")
                    self.version_text.set("要求：UR5e / PolyScope 5.6+ / Dashboard Server")
            elif kind == "status":
                self.last_status = value
                self.mode_text.set(f"{value.mode}  ·  {MODE_LABELS.get(value.mode, '请查看示教器')}")
                self.safety_text.set(value.safety)
                self.remote_text.set("是（Remote Control）" if value.remote else "否（Local Control）")
                self.program_text.set("正在运行" if value.program_running else "未运行")
            elif kind == "version":
                self.version_text.set(value)
            elif kind == "error":
                self.operation_text.set("操作未完成，请查看日志并核实示教器状态。")
                # 不用模态错误框阻塞断开、下电或窗口关闭。
            elif kind == "done":
                self.busy = False
                self.operation_text.set("操作处理结束，请查看实时状态和日志。" if self.connected else "未连接。请核实机器人状态后手动连接。")
            self._buttons()
        if not self.closing:
            self.root.after(80, self._drain)

    def _save_log(self) -> None:
        path = filedialog.asksaveasfilename(parent=self.root, title="保存当前日志", defaultextension=".txt",
                                          initialfile=f"ur5e_power_{datetime.now():%Y%m%d_%H%M%S}.txt",
                                          filetypes=[("文本文件", "*.txt")])
        if path:
            try:
                with open(path, "w", encoding="utf-8") as output:
                    output.write(self.log_widget.get("1.0", "end-1c"))
                self._log(f"当前日志已保存到：{path}")
            except OSError as exc:
                messagebox.showerror("保存失败", str(exc), parent=self.root)

    def _close(self) -> None:
        if not self.closing:
            self.closing = True
            self.worker.stopping.set()
            self.worker.cancel.set()
            self.operation_text.set("正在断开连接并关闭窗口；不会自动下电。")
            self._buttons()
        if self.worker.is_alive():
            self.root.after(100, self._close)
        else:
            self.root.destroy()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_IP, help="机器人 IP，默认 %(default)s")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Dashboard 端口，默认 %(default)s")
    parser.add_argument("--timeout", type=float, default=3.0, help="单次 TCP 往返超时秒数，默认 3")
    parser.add_argument("--wait-timeout", type=float, default=40.0, help="每个状态转换的等待秒数，默认 40")
    parser.add_argument("--demo", action="store_true", help="使用内存模拟器，无网络通信")
    args = parser.parse_args(argv)
    if not (0 < args.timeout <= 60 and 0 < args.wait_timeout <= 600):
        parser.error("timeout 应在 (0, 60]，wait-timeout 应在 (0, 600] 秒内")
    return args


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    PowerGUI(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
