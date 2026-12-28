"""Offline only. No RTDE sockets or physical actuators."""
import json
import unittest
from unittest.mock import Mock, patch
from threading import Event
from types import SimpleNamespace
from handle_ft_zero import zero_before_recording
from handle_static_panel import acquire


class ZeroTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.stop.wait = Mock()
        self.ctl, self.rx = Mock(), Mock()
        self.ctl.getAsyncOperationProgress.return_value = -1
        self.ctl.zeroFtSensor.return_value = True
        self.rx.getSafetyMode.return_value = 1
        self.rx.getRobotMode.return_value = 7
        self.c = SimpleNamespace(demo=False, active=False, saving=False, halt=Event(),
            ur=SimpleNamespace(connected=True, rtde_r=self.rx, rtde_c=self.ctl, ip="mock"),
            check_motion=Mock(), dashboard=Mock(), ready=lambda _:True)
        self.tick = 0
        self.speed = 0.
        p = patch("handle_ft_zero.feedback", side_effect=self.sample)
        p.start()
        self.addCleanup(p.stop)

    def sample(self, rx):
        self.tick += 1
        z = [0.]*6
        return self.tick*.02, z, [self.speed]*6, z, z, z if self.ctl.zeroFtSensor.called else [1.]*6

    def test_static(self):
        with patch("handle_static_panel.collect") as collect:
            acquire(self.c, dict(ip="mock", receiver="existing", zero_ft=True), None, self.stop, Mock())
            data = collect.call_args.kwargs["config"]["ft_zero"]
            self.assertEqual(data["before"]["median"], [1.]*6)
            self.assertEqual(data["after"]["median"], [0.]*6)
            json.dumps(data)
            self.ctl.zeroFtSensor.assert_called_once()

    def test_moving(self):
        self.speed = .1
        with self.assertRaises(RuntimeError):
            zero_before_recording(self.c, self.stop, Mock())
        self.ctl.zeroFtSensor.assert_not_called()

    def test_no_readonly_fallback(self):
        with self.assertRaises(RuntimeError):
            acquire(self.c, dict(receiver="receive_only", zero_ft=True), None, self.stop, Mock())
        self.ctl.zeroFtSensor.assert_not_called()

    def test_failed(self):
        self.ctl.zeroFtSensor.return_value = False
        with patch("handle_static_panel.collect") as collect:
            with self.assertRaises(RuntimeError):
                acquire(self.c, dict(ip="mock", receiver="existing", zero_ft=True), None, self.stop, Mock())
            collect.assert_not_called()

    def test_cancel(self):
        self.stop.set()
        with self.assertRaises(InterruptedError):
            zero_before_recording(self.c, self.stop, Mock())
        self.ctl.zeroFtSensor.assert_not_called()
