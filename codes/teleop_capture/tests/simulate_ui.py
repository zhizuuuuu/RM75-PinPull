"""Test interactions in withdrawn Tk window using deterministic synthetic signals."""
from test_session import *
import app, tkinter as tk
from functools import partial

def smoke():
    win=tk.Tk()
    win.withdraw()
    exc=[]
    win.report_callback_exception=lambda *args:exc.append(str(args))
    with tempfile.TemporaryDirectory() as d:
        ui=app.App(win,partial(make_session,root=Path(d)))
        def wait_for(fn):
            start=time.monotonic()
            while not fn():
                win.update()
                time.sleep(.014)
                if exc or time.monotonic()>start+6:raise RuntimeError((ui.state,ui.msg.cget("text"),exc))
        for k in [0,1]:
            ui.kind.current(k)
            ui.arm.invoke()
            wait_for(lambda:ui.state=="ready")
            if k:ui.start.invoke()
            else:ui.begin()
            wait_for(lambda:ui.state=="recording")
            wait_for(lambda:ui.session.telemetry.n>10)
            ui.stop.invoke()
            wait_for(lambda:ui.state=="done")
            print(ui.stage["text"], ui.info["text"],ui.msg["text"])
            assert ui.session.quality["gripper_changed"] and not ui.session.data["errors"]
            assert ui.result["state"]=="normal"
        win.destroy()
        print("PASS synthetic GUI",len(list(Path(d).glob("*/record.json"))))
if __name__=="__main__":smoke()
