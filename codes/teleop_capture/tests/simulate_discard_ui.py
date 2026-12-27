"""Run an invisible Tk trial, discard, retry, and undo using synthetic I/O."""
from datetime import datetime
from pathlib import Path
import tempfile
import time
import tkinter as tk
from tkinter import messagebox
from unittest.mock import patch

from test_session import SimFeedback, SimCameras, session
import app


class Feedback(SimFeedback):
    def summary(self):
        return dict(super().summary(), valid_count=self.n, written_count=self.n,
                    receiver=dict(joined=True, closed_ack=True, port_released=True, exit_code=0),
                    push_restore=dict(verified=True, set_return=0))


def contents(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def smoke():
    with tempfile.TemporaryDirectory() as tmp, patch.object(app, "messagebox") as boxes:
        boxes.NO = messagebox.NO
        boxes.WARNING = messagebox.WARNING
        raw = Path(tmp) / (datetime.now().strftime("%Y%m%d") + "-teleop") / "raw"
        trash = raw.parent / "trash"
        made = []

        def make(*args):
            s = session.Session(*args, root=raw, telemetry_cls=Feedback, rig_cls=SimCameras)
            made.append(s)
            return s

        win = tk.Tk()
        win.withdraw()
        errors = []
        win.report_callback_exception = lambda *args: errors.append(str(args))
        ui = app.App(win, make_session=make, recordings_root=raw)
        win.geometry("920x612")

        def wait_for(predicate):
            until = time.monotonic() + 8
            while True:
                win.update()
                if errors or time.monotonic() > until:
                    raise RuntimeError((errors, ui.state, ui.msg["text"], boxes.mock_calls))
                if predicate():
                    return
                time.sleep(.015)

        def check_width():
            win.update_idletasks()
            # A withdrawn toplevel has no mapped geometry. Compare the requested
            # width of each packed button strip with the minimum inner width.
            for widget in (ui.arm, ui.start, ui.stop, ui.discard, ui.undo, ui.result):
                assert widget.winfo_manager(), widget["text"]
                row = widget.master
                assert row.winfo_reqwidth() <= 920 - 28, (widget["text"], row.winfo_reqwidth())

        def keep_recording():
            assert ui.discard["state"] == ui.undo["state"] == "disabled", ui.state
            assert ui.delete_only["state"] == "disabled"
            n = boxes.askyesno.call_count
            ui.discard.invoke()
            ui.undo.invoke()
            assert boxes.askyesno.call_count == n and ui.session.folder.is_dir()

        def finish_one():
            wait_for(lambda: ui.state == "ready" and ui.start["state"] == "normal")
            keep_recording()
            ui.start.invoke()
            wait_for(lambda: ui.state == "recording" and ui.session.telemetry.n >= 6)
            keep_recording()
            ui.stop.invoke()
            keep_recording()
            wait_for(lambda: ui.state == "done")
            assert not ui.session.data["errors"]
            assert ui.discard["state"] == "normal", ui.msg["text"]
            check_width()

        try:
            ui.kind.current(1)
            ui.pin.current(2)
            ui.direction.current(3)
            ui.arm.invoke()
            finish_one()
            first = ui.session.folder
            original = contents(first)

            ui.arm.invoke()
            finish_one()
            second = ui.session.folder
            ui.session.review("中止", "待复看", ui.direction.get(), "b2", "模拟重录")
            saved = contents(second)
            assert Path("review.json") in saved
            deleted = trash / second.name
            boxes.askyesno.return_value = False
            ui.discard.invoke()
            assert boxes.askyesno.call_count == 1
            assert str(boxes.askyesno.call_args.kwargs.get("default")).lower() == "no"
            assert ui.state == "done" and len(made) == 2
            assert contents(second) == saved and not deleted.exists()

            ui.kind.current(0)
            ui.pin.current(0)
            ui.direction.current(0)
            boxes.askyesno.return_value = True
            ui.discard.invoke()
            wait_for(lambda: ui.state == "ready" and ui.start["state"] == "normal")
            assert len(made) == 3 and ui.session.data["start_s"] is None
            assert not second.exists() and contents(deleted) == saved
            assert contents(first) == original
            for key in ("kind", "target", "orientation"):
                assert made[1].data[key] == made[2].data[key]
            finish_one()
            third = ui.session.folder
            latest = contents(third)
            assert third not in (first, second) and ui.undo["state"] == "normal"
            ui.undo.invoke()
            wait_for(lambda: second.exists() and not deleted.exists())
            assert contents(first) == original and contents(second) == saved
            assert contents(third) == latest and len(made) == 3
            ui.delete_only.invoke()
            assert ui.state == "idle" and ui.session is None and len(made) == 3
            assert ui.result["state"] == ui.discard["state"] == "disabled"
            assert not third.exists() and contents(trash / third.name) == latest
            ui.undo.invoke()
            assert contents(third) == latest and ui.completed == third
            assert ui.state == "idle" and len(made) == 3
            assert not boxes.showerror.called, boxes.mock_calls
            print("PASS synthetic discard UI: cancel, retry, settings, guards, undo, delete only, data integrity, 920px")
        finally:
            for s in made:
                s.request_end()
            deadline = time.monotonic() + 6
            while ui.state not in ("idle", "done") and time.monotonic() < deadline:
                win.update()
                time.sleep(.02)
            win.destroy()


if __name__ == "__main__":
    smoke()
