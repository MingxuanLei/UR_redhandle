"""离线回归测试。全部通信使用内存对象，记录留在内存。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox
from GUI_pv_integrated import Workstation
from ur_dashboard import DashboardError, DemoDashboardClient, RobotStatus, parse_args
from system_coordinator import SystemCoordinator, ControlMode, SessionArm


def wait_for(predicate, timeout=5):
    end = time.monotonic() + timeout
    while not predicate():
        QApplication.processEvents()
        if time.monotonic() >= end:
            raise AssertionError("等待测试状态超时")
        time.sleep(.01)


class WindowCase(unittest.TestCase):
    args = ["--demo"]
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = Workstation(parse_args(self.args))
        self.c = self.w.coordinator
        self.db = self.w.db
        self.w.show()
        self.w.connect_btn.click()
        self.done()
        self.client = self.db.controller.client

    def done(self):
        wait_for(lambda: not self.w.worker_running)

    def tearDown(self):
        self.w.timer.stop()
        if self.db.is_alive():
            self.db.cancel.set()
            self.db.submit("quit").result(5)
            self.db.join(2)
        self.w.closed = True
        self.w.close()
        self.w.deleteLater()
        QApplication.processEvents()


class OfflineTests(WindowCase):
    @patch.object(QMessageBox, "question", return_value=QMessageBox.Yes)
    def test_power_and_exit(self, confirm):
        w = self.w
        self.assertFalse(w.start_btn.isEnabled())
        w.confirm.setChecked(True)
        w.on_btn.click()
        self.done()
        self.assertEqual(self.db.fresh().mode, "IDLE")
        w.confirm.setChecked(True)
        w.start_btn.click()
        self.done()
        self.assertEqual(self.db.fresh().mode, "RUNNING")
        for btn in (w.btn_master_init, w.btn_ur_connect, w.btn_gripper_connect, w.btn_start_replay):
            self.assertFalse(btn.isEnabled())
        self.assertFalse(w.ip_edit.isEnabled())
        w.off_btn.click()
        self.done()
        self.assertEqual(self.db.fresh().mode, "POWER_OFF")
        w.exiting = True
        w.release("退出", False)
        self.done()
        self.assertTrue(w.closed)
        self.assertFalse(self.db.is_alive())

    def test_cancel_before_brake(self):
        self.w.dashboard_job("startup")
        wait_for(lambda: self.client.mode == "POWER_ON")
        self.w.cancel_btn.click()
        self.done()
        self.assertNotEqual(self.client.mode, "RUNNING")
        self.assertNotIn(">> brake release", self.w.log_box.toPlainText())

    def test_reject_external_program_and_local(self):
        self.client.mode = "RUNNING"
        self.client.program_running = True
        with self.assertRaises(DashboardError):
            self.db.submit("power_off").result()
        self.assertTrue(self.client.program_running)
        self.client.program_running = False
        self.client.remote = False
        with self.assertRaises(DashboardError):
            self.db.submit("power_off").result()
        self.client.remote = True
        self.client.safety = "PROTECTIVE_STOP"
        with self.assertRaises(DashboardError):
            self.db.submit("startup").result()

    def test_existing_record(self):
        files = list(Path(__file__).resolve().parents[1].glob("teach_records/*.npz"))
        if not files:
            self.skipTest("没有现有轨迹")
        self.assertTrue(self.c.load_trajectory(str(files[0])))

    def test_lost_dashboard_latches_stop(self):
        self.c.ur.connected = True
        self.c.session_ok = True
        self.db.publish(None)
        self.w.refresh_status()
        self.done()
        self.assertTrue(self.c.halt.is_set())
        self.assertFalse(self.c.session_ok)
        self.assertFalse(self.w.off_btn.isEnabled())
        self.assertTrue(self.w.btn_safe_stop.isEnabled())
        self.w.btn_safe_stop.click()
        self.done()
        self.assertFalse(self.c.ur.connected)
        self.assertFalse(self.c.halt.is_set())

    def test_small_window_stop_visible(self):
        self.w.resize(1080, 710)
        QApplication.processEvents()
        self.assertTrue(self.w.btn_safe_stop.isVisible())
        self.assertTrue(self.w.centralWidget().rect().contains(self.w.btn_safe_stop.geometry()))

    def test_global_stop_during_power_transition(self):
        self.w.dashboard_job("startup")
        wait_for(lambda: self.client.mode == "POWER_ON")
        self.w.btn_safe_stop.click()
        self.done()
        self.assertFalse(self.w.pending_stop)
        self.assertFalse(self.c.halt.is_set())
        self.assertTrue(self.client.connected)
        self.assertNotIn(">> brake release", self.w.log_box.toPlainText())


class RTDEChainTests(WindowCase):
    """走实际按钮、后台任务、Dashboard 队列及 SessionArm，只替换设备接口。"""
    host = "192.0.2.15"
    args = ["--host", host]

    def mock_device(self, target, **kwargs):
        p = patch(target, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        self.mock_device("ur_dashboard.DashboardClient",
                         side_effect=lambda host, port, timeout, log: DemoDashboardClient(log))
        self.receive = self.mock_device("ur_pv.rtde_receive.RTDEReceiveInterface")
        self.control = self.mock_device("ur_pv.rtde_control.RTDEControlInterface")
        super().setUp()
        self.assertIsInstance(self.c.ur, SessionArm)
        self.client.mode = "RUNNING"
        self.db.submit("status").result(2)
        self.w.refresh_status()
        self.assertTrue(self.w.btn_ur_connect.isEnabled())
        self.r, self.ctrl = self.receive.return_value, self.control.return_value
        self.r.getActualQ.return_value = [0.] * 6
        self.r.getActualQd.return_value = [0.] * 6
        self.r.getTimestamp.side_effect = time.monotonic
        self.r.isConnected.return_value = self.ctrl.isConnected.return_value = True
        self.ctrl.isProgramRunning.return_value = True
        self.events = []

        def start(host, frequency):
            self.client.program_running = True
            return self.ctrl

        def stop():
            self.events.append("stopScript")
            self.client.program_running = False

        self.control.side_effect = start
        self.ctrl.stopScript.side_effect = stop
        self.ctrl.disconnect.side_effect = lambda: self.events.append("control")
        self.r.disconnect.side_effect = lambda: self.events.append("receive")

    def connect(self):
        self.w.btn_ur_connect.click()
        self.done()
        self.assertFalse(self.w.error, self.w.error)
        self.assertTrue(self.c.session_ok)
        self.assertTrue(self.c.ur.connected)
        self.assertTrue(self.c.ready(self.db.fresh()))

    def assert_disconnected(self):
        self.assertFalse(self.c.session_ok)
        self.assertFalse(self.c.ur.connected)
        self.assertIsNone(self.c.ur.rtde_c)
        self.assertIsNone(self.c.ur.rtde_r)
        self.ctrl.servoStop.assert_not_called()

    def test_button_connect_stop_reconnect_cleanup(self):
        self.connect()
        self.receive.assert_called_once_with(self.host, 50.)
        self.control.assert_called_once_with(self.host, 125.)
        self.r.getActualQ.assert_called()
        self.assertFalse(self.w.btn_ur_connect.isEnabled())
        self.w.btn_safe_stop.click()
        self.done()
        self.assert_disconnected()
        self.assertEqual(self.events, ["stopScript", "control", "receive"])
        self.w.refresh_btn.click()
        self.done()
        self.connect()
        self.c.cleanup()
        self.assert_disconnected()
        self.assertEqual(self.events, ["stopScript", "control", "receive"] * 2)

    def test_delayed_program_status(self):
        self.ctrl.isProgramRunning.side_effect = [False, True]
        self.connect()
        self.assertEqual(self.control.call_count, 1)
        self.c.release()
        self.assert_disconnected()

    def test_external_program_blocks_connection(self):
        self.client.program_running = True
        with self.assertRaises(DashboardError):
            self.c.connect_arm(self.host)
        self.receive.assert_not_called()
        self.control.assert_not_called()

    def test_failed_script_check_closes_both_channels(self):
        self.ctrl.isProgramRunning.side_effect = RuntimeError("程序状态读取失败")
        self.w.btn_ur_connect.click()
        self.done()
        self.assertIn("程序状态读取失败", self.w.error)
        self.assert_disconnected()
        self.assertEqual(self.events, ["control", "receive"])

    def test_disconnect_error_still_closes_receive_and_blocks_power_off(self):
        self.connect()
        self.ctrl.disconnect.side_effect = RuntimeError("模拟断开失败")
        with self.assertRaisesRegex(RuntimeError, "模拟断开失败"):
            self.c.release(power_off=True)
        self.r.disconnect.assert_called_once()
        self.assert_disconnected()
        self.assertEqual(self.client.mode, "RUNNING")


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.c = c = SystemCoordinator(parse_args([]))
        c.dashboard.publish(RobotStatus("RUNNING", "NORMAL", True, True))
        c.session_ok = True
        c.master = Mock(initialized=True)
        c.master.get_dh_q.return_value = [0.] * 6
        c.master.get_tool_position.return_value = .5
        c.master.get_dh_velocity.return_value = [0.] * 6
        c.master.get_tool_velocity.return_value = 0.
        c.master.get_arm_torque.return_value = [0.] * 6
        c.master.get_tool_torque.return_value = 0.
        c.master.get_max_torque_vector.return_value = [10.] * 7
        c.ur = Mock(connected=True)
        c.ur.get_actual_q.return_value = [0.] * 6
        c.gripper = Mock(connected=True)
        c.gripper.get_actual_opening.return_value = .5
        c.gripper.feedback_is_fresh.return_value = True

    def tearDown(self):
        self.c.stop_motion()
        self.c.dashboard.submit("quit").result(3)
        self.c.dashboard.join(2)

    def test_prepare_teleop_record(self):
        c = self.c
        self.assertTrue(c.run_preparation(.3, .035, 2))
        self.assertTrue(c.start_teleop())
        self.assertTrue(c.start_recording())
        wait_for(lambda: len(c.record_frames) > 5)
        self.assertTrue(c.stop_recording(save=False))
        self.assertTrue(c.stop_teleop())
        self.assertFalse(c.active)
        self.assertGreater(len(c.loaded_trajectory["timestamp"]), 5)
        c.ur.servo_stop.assert_called()

    def test_replay_torque_takeover(self):
        c = self.c
        c.loaded_trajectory = dict(timestamp=np.arange(500)*.008, ur_q=np.zeros((500, 6)),
                                   gripper_open=np.full(500, .5))
        self.assertTrue(c.start_replay())
        wait_for(lambda: c.takeover_armed)
        c.dashboard.publish(RobotStatus("RUNNING", "NORMAL", True, True))
        c.master.get_arm_torque.return_value = [5.] + [0.] * 5
        wait_for(lambda: c.teleop_running)
        self.assertTrue(c.takeover_triggered)
        self.assertTrue(c.stop_replay())
        self.assertIs(c.control_mode, ControlMode.TELEOP)
        self.assertTrue(c.teleop_running)
        c.ur.servo_stop.assert_not_called()
        c.stop_motion()
        self.assertFalse(c.active)
        self.assertTrue(c.teleop_stop_event.is_set())

    def test_replay_normal_finish(self):
        c = self.c
        c.loaded_trajectory = dict(timestamp=np.arange(10)*.008, ur_q=np.zeros((10, 6)),
                                   gripper_open=np.full(10, .5))
        self.assertTrue(c.start_replay(takeover_enabled=False))
        wait_for(lambda: not c.active)
        self.assertEqual(c.ur.servo_j.call_count, 10)
        self.assertIs(c.control_mode, ControlMode.IDLE)
        c.ur.servo_stop.assert_called()

    def test_stop_during_preparation(self):
        c = self.c
        c.master.get_dh_q.side_effect = lambda: (c.request_stop(), [1.] * 6)[1]
        self.assertFalse(c.run_preparation(.3, .035, 10))
        self.assertFalse(c.preparation_done)
        c.master.hold_current_in_pv.assert_called()

    def test_failed_stop_blocks_power_off(self):
        self.c.ur.finish_script.side_effect = RuntimeError("未静止")
        self.c.master.gravity_thread = None
        with patch.object(self.c.dashboard, "submit") as send:
            with self.assertRaisesRegex(RuntimeError, "未下电"):
                self.c.release(True)
            send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
