"""集成版 Dashboard 通信、模拟器及电源控制。"""
from __future__ import annotations
from concurrent.futures import Future
import argparse
import ipaddress
import queue
import socket
import threading
import time
from dataclasses import dataclass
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

    def power_off(self):
        status = self.status()
        self._require_remote(status)
        self._check_cancel()
        if status.program_running:
            raise DashboardError("仍有程序运行，无法确认来源。请现场检查，未发送下电指令。")
        if status.mode == "POWER_OFF":
            return status
        if status.mode not in {"RUNNING", "IDLE"}:
            raise DashboardError(f"当前模式 {status.mode}，请现场确认后再操作。")
        self._expect("power off", "Powering off")
        return self._wait(lambda s: s.mode == "POWER_OFF", "下电完成 POWER_OFF")


class DashboardWorker(threading.Thread):
    """唯一的 socket 所有者。调用者在后台等待各自的 Future，GUI 只读快照。"""

    def __init__(self, args, log):
        super().__init__(name="dashboard", daemon=True)
        self.args, self.log = args, log
        self.jobs = queue.Queue()
        self.cancel = threading.Event()
        self.controller = None
        self.version = ""
        self.snapshot = (None, 0.0)

    def publish(self, status):
        self.snapshot = status, time.monotonic()

    def fresh(self):
        status, stamp = self.snapshot
        return status if time.monotonic() - stamp < 3 else None

    def submit(self, action, **options):
        result = Future()
        self.jobs.put((action, options, result))
        return result

    def disconnect(self):
        self.publish(None)
        self.version = ""
        if self.controller:
            self.controller.client.close()
            self.controller = None

    def execute(self, action, options):
        if action in ("disconnect", "quit"):
            self.disconnect()
            return True
        if self.cancel.is_set():
            raise ActionCancelled("已取消尚未发送的步骤，已发送的指令无法撤回。")
        if action == "connect":
            if self.controller:
                raise DashboardError("已连接")
            client = (DemoDashboardClient(self.log) if self.args.demo else
                      DashboardClient(options["host"], options["port"], self.args.timeout, self.log))
            self.controller = PowerController(client, self.log, self.publish, self.cancel,
                                              self.args.wait_timeout)
            client.connect()
            self.version = client.query("PolyscopeVersion")
            self.log(self.version)
            action = "status"
        if not self.controller:
            raise DashboardError("请连接 Dashboard")
        return {"status": self.controller.status, "startup": self.controller.startup,
                "power_on": self.controller.power_on, "power_off": self.controller.power_off}[action]()

    def run(self):
        while True:
            try:
                action, options, result = self.jobs.get(timeout=1)
            except queue.Empty:
                if self.controller:
                    try:
                        self.controller.status()
                    except Exception as exc:
                        self.log(f"状态查询失败，已断开：{exc}")
                        self.disconnect()
                continue
            try:
                result.set_result(self.execute(action, options))
            except Exception as exc:
                if action == "connect" or isinstance(exc, (TransportError, OSError)) or action == "status":
                    self.disconnect()
                result.set_exception(exc)
            if action == "quit":
                return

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

