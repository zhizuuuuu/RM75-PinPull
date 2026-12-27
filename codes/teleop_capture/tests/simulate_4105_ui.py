"""Invisible Windows Tk interaction check with simulated images, faults and acknowledgments."""
from datetime import datetime
from pathlib import Path
import tempfile
import time
import tkinter as tk
from unittest.mock import patch

from test_session import SimCameras, SimFeedback, session
import app


class Feedback(SimFeedback):
    def __init__(self, config, folder):
        super().__init__(config, folder)
        self.fault = True
        self.offer = 50
        self.calls = []

    def latest(self):
        return None if self.fault else super().latest()

    def summary(self):
        return dict(super().summary(), invalid_count=1, valid_count=self.n,
                    last_error="主控制器报警 4105" if self.fault else None,
                    clear_offer=self.offer if self.fault else None,
                    receiver=dict(joined=True, closed_ack=True, port_released=True, exit_code=0),
                    push_restore=dict(verified=True, set_return=0))

    def clear_4105(self, token, deadline):
        self.calls.append(token)
        assert self.fault and token == self.offer and token is not None
        self.fault = False
        return dict(ok=True, sent=True, message="4105 已清除")


def smoke():
    with tempfile.TemporaryDirectory() as tmp, patch.object(app, "messagebox") as boxes:
        raw = Path(tmp) / (datetime.now().strftime("%Y%m%d") + "-teleop") / "raw"

        def make(*args):
            return session.Session(*args, root=raw, telemetry_cls=Feedback, rig_cls=SimCameras)

        win = tk.Tk()
        win.withdraw()
        errors = []
        win.report_callback_exception = lambda *args: errors.append(str(args))
        ui = app.App(win, make_session=make, recordings_root=raw)
        # Map transparently off screen so Tk dispatches pointer events at real widget sizes.
        win.attributes("-alpha", 0.0)
        win.geometry("920x612+16000+16000")
        win.deiconify()
        btn = ui.clear_btn

        def wait_for(test):
            until = time.monotonic() + 8
            while True:
                win.update()
                if errors or time.monotonic() > until:
                    raise RuntimeError((errors, ui.state, btn["state"], ui.msg["text"], boxes.mock_calls))
                if test():
                    return
                time.sleep(.015)

        def pause(seconds):
            until = time.monotonic() + seconds
            wait_for(lambda: time.monotonic() >= until)

        def press():
            btn.event_generate("<ButtonPress-1>", x=5, y=5)

        def release():
            btn.event_generate("<ButtonRelease-1>", x=5, y=5)
            pause(.2)

        try:
            wait_for(win.winfo_ismapped)
            assert btn["state"] == "disabled"
            ui.arm.invoke()
            wait_for(lambda: ui.state == "ready" and btn["state"] == "normal")
            dev = ui.session.telemetry
            assert ui.start["state"] == "disabled"
            assert win.winfo_width() == 920
            for widget in (btn, ui.arm, ui.stop, ui.start):
                assert widget.winfo_ismapped()
                assert widget.winfo_width() >= widget.winfo_reqwidth(), widget["text"]

            press()
            pause(.1)
            release()
            assert not dev.calls

            # Lose the original offer mid-press. Even renewed eligibility cannot
            # turn that earlier press into authorization for a different packet.
            press()
            pause(.3)
            dev.offer = None
            wait_for(lambda: btn["state"] == "disabled")
            dev.offer = 100
            wait_for(lambda: btn["state"] == "normal")
            pause(1.6)
            release()
            assert not dev.calls

            press()
            pause(1.65)
            assert not dev.calls, "must wait for release"
            release()
            wait_for(lambda: ui.start["state"] == "normal")
            assert dev.calls == [100] and btn["state"] == "disabled"
            assert ui.state == "ready" and ui.session.data["start_s"] is None
            ui.start.invoke()
            wait_for(lambda: ui.state == "recording" and dev.n >= 7)
            dev.fault = True
            dev.offer = 150
            pause(.4)
            assert btn["state"] == "disabled" and ui.state == "recording"
            ui.stop.invoke()
            assert ui.state == "saving" and btn["state"] == "disabled"
            wait_for(lambda: ui.state == "done")
            assert btn["state"] == "disabled" and dev.calls == [100]
            assert not ui.session.data["errors"], ui.session.data["errors"]
            print("PASS simulated 4105 UI: short press, offer change, hold/release, manual start, guards, 920px")
        finally:
            if ui.session:
                ui.session.request_end()
                deadline = time.monotonic() + 6
                while ui.state not in ("idle", "done") and time.monotonic() < deadline:
                    win.update()
                    time.sleep(.02)
            win.destroy()


if __name__ == "__main__":
    smoke()
