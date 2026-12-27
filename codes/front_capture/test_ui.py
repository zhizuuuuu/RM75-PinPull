"""Offline UI checks. The optional Tk layout probe is never run by discovery."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import Mock, patch

from front_capture.ui import DIRECTIONS, MOTION, Window, _parameters, _permitted


def _view(**kw):
    view = dict(mode="离线演练", stage="人工判断中", note="等待下一次选择",
                prediction="预测：上右前，夹爪闭合", frames={}, error=False,
                allowed=set(MOTION) | {"refresh", "finish", "stop"}, simulated=True,
                ref_id=42, opening=301, max_speed=2, trial="20261227_100000_00000000", busy=False)
    return {**view, **kw}


class Requests(unittest.TestCase):
    def test_confirmation_and_stage(self):
        live = _view(simulated=False)
        for action in MOTION:
            self.assertFalse(_permitted(live, action, False))
            self.assertTrue(_permitted(live, action, True))
            self.assertTrue(_permitted(_view(), action, False))
            self.assertFalse(_permitted(_view(allowed=set()), action, True))
        self.assertEqual(_parameters(live, "coarse", True), {"confirmed": True})
        self.assertEqual(_parameters(live, "reference", True), dict(confirmed=True, ref_id=42))
        self.assertEqual(_parameters(_view(allowed={"manual"}), "manual", False), {})
        self.assertEqual(_parameters(live, "stop", False), {})

    def test_manual_directions_are_absolute_intent(self):
        expected = {"上": ("Y", 1), "下": ("Y", -1), "右": ("X", 1),
                    "左": ("X", -1), "前": ("Z", 1), "后": ("Z", -1)}
        self.assertEqual({name: (axis, sign) for name, axis, sign in DIRECTIONS}, expected)
        for _, axis, sign in DIRECTIONS:
            for mm in (5, 10, 50):
                self.assertEqual(_parameters(_view(), "translate", False, axis=axis, sign=sign,
                    speed="2", distance=str(mm)), dict(confirmed=True, ref_id=42,
                                                       axis=axis, amount=sign*mm, speed=2))
            for step in ("0.002", "0.005", "0.010"):
                self.assertEqual(_parameters(_view(), "rotate", False, axis=axis, sign=sign,
                    speed="1", angle=step)["amount"], sign*float(step))
        for action, invalid in (("translate", {"distance": 1}), ("rotate", {"angle": "0.05"})):
            with self.assertRaises(ValueError):
                _parameters(_view(), action, True, axis="X", sign=1, speed="1", **invalid)

    def test_limits_and_grasp_flag(self):
        for target, grasp in (("1000", False), ("1", True)):
            self.assertEqual(_parameters(_view(), "grip", False, target=target, grasp=grasp,
                speed="2"), dict(confirmed=True, speed=2, target=int(target), grasp=grasp, ref_id=42))
        for target in ("0", "1.2", "-2", "", "1001", "1e3"):
            with self.assertRaises(ValueError):
                _parameters(_view(), "grip", True, target=target, speed="2")
        for speed in ("3", "-1", "1e1", "0", "101"):
            with self.assertRaises(ValueError):
                _parameters(_view(), "translate", True, axis="Y", sign=1, speed=speed)

    def test_mark_result(self):
        view = _view(allowed={"mark", "label"}, simulated=False)
        with self.assertRaises(ValueError):
            _parameters(view, "mark", False, batch=" ")
        self.assertEqual(_parameters(view, "mark", False, batch="  复位 1 "), dict(reset_batch="复位 1"))
        with self.assertRaises(ValueError):
            _parameters(view, "label", False, outcome="选择结果")
        for result in ("夹住", "夹空", "中止", "不确定"):
            self.assertEqual(_parameters(view, "label", False, outcome=result), dict(outcome=result))

    def test_close_does_not_destroy_while_active(self):
        for allowed, busy, action in (({"stop", "manual", "finish"}, False, "stop"),
                                      ({"stop", "finish"}, True, "stop"),
                                      ({"finish"}, False, "finish"),
                                      (set(), True, None)):
            window = Mock()
            window.controller.view.return_value = _view(allowed=allowed, busy=busy)
            Window.close(window)
            window.root.destroy.assert_not_called()
            if action is None:
                window.controller.submit.assert_not_called()
            else:
                window.controller.submit.assert_called_once_with(action)
        idle = Mock()
        idle.controller.view.return_value = _view(allowed={"connect"})
        Window.close(idle)
        idle.root.destroy.assert_called_once_with()

    def test_escape_independent_of_display(self):
        window = Mock()
        window.shown = None
        self.assertEqual(Window.stop(window), "break")
        window.controller.submit.assert_called_once_with("stop")
        window.controller.view.assert_not_called()
        window.confirmed.set.assert_called_once_with(False)

    def test_real_connect_requires_operator_confirmation(self):
        with patch.dict(sys.modules, {"tkinter": Mock()}) as modules:
            prompt = modules["tkinter"].messagebox.askokcancel
            for simulated, accepts in ((False, False), (False, True), (True, False)):
                prompt.reset_mock()
                prompt.return_value = accepts
                window = Mock()
                window.shown = _view(simulated=simulated, allowed={"connect"})
                Window.submit(window, "connect")
                if simulated:
                    prompt.assert_not_called()
                else:
                    prompt.assert_called_once()
                    self.assertEqual(prompt.call_args.kwargs["default"], "cancel")
                if simulated or accepts:
                    window.controller.submit.assert_called_once_with("connect", **({} if simulated else {"authorized": True}))
                else:
                    window.controller.submit.assert_not_called()


def smoke_layout():
    """Optional, transparent local Tk geometry check. No camera, SDK, files or network."""
    import tkinter as tk
    import numpy as np

    root = tk.Tk()
    root.withdraw()
    try:
        root.overrideredirect(True)
        root.attributes("-alpha", 0.0)
        controller = Mock()
        frames = {name: np.zeros((360, 640, 3), np.uint8) for name in ("hand", "left", "right")}
        controller.view.return_value = _view(frames=frames)
        window = Window(root, controller)
        root.deiconify()
        for width, height in ((1326, 674), (1120, 620), (1540, 900)):
            root.geometry(f"{width}x{height}+0+0")
            root.update()
            window.render(controller.view())
            root.update()
            for widget in ([b for _, b, _ in window.buttons] + list(window.views.values()) +
                           [window.grasp_check, window.note, window.permit, window.target_input,
                            window.prediction, window.speed_input, window.mode, window.stage]):
                assert widget.winfo_ismapped(), (width, height, widget)
                x, y = widget.winfo_rootx()-root.winfo_rootx(), widget.winfo_rooty()-root.winfo_rooty()
                w, h = widget.winfo_width(), widget.winfo_height()
                assert 0 <= x < x+w <= width and 0 <= y < y+h <= height, (widget, x, y, w, h)
                if widget not in window.views.values() and widget is not window.note:
                    assert h >= widget.winfo_reqheight(), (widget, h, widget.winfo_reqheight())
                    assert w >= widget.winfo_reqwidth(), (widget, w, widget.winfo_reqwidth())
            assert window.views["hand"].winfo_width() > window.views["left"].winfo_width()
            assert len(window.photos) == 3
        controller.submit.assert_not_called()
        window.submit("translate", "X", -1)
        controller.submit.assert_called_once_with("translate", axis="X", amount=-5, speed=2,
                                                  confirmed=True, ref_id=42)
        # Only fake data, even when exercising the operator interlock.
        controller.submit.reset_mock()
        controller.view.return_value = _view(simulated=False, mode="现场确认测试", frames=frames)
        window.render(controller.view())
        buttons = {name: button for name, button, _ in window.buttons}
        assert buttons["grip"]["state"] == "disabled"
        window.permit.invoke()
        window.target.set("201")
        window.grasp_check.invoke()
        buttons["grip"].invoke()
        controller.submit.assert_called_once_with("grip", target=201, grasp=True, speed=2,
                                                  confirmed=True, ref_id=42)
        assert not window.grasp.get()
        controller.submit.reset_mock()
        controller.view.return_value = _view(simulated=False, mode="预检测试", frames=frames,
            allowed={"refresh", "finish"})
        window.render(controller.view())
        assert all(b["state"] == "disabled" for name, b, _ in window.buttons if name in MOTION)
        buttons["refresh"].invoke()
        controller.submit.assert_called_once_with("refresh")
    finally:
        root.destroy()
