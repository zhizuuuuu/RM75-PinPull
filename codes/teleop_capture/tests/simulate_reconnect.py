"""Retain an actual loopback socket in a simulated device worker and reuse a Tk window."""
import os
import tempfile
import time
from pathlib import Path
from functools import partial
from test_session import SimFeedback, SimCameras, session
from test_feedback_worker import occupy, verify_port_released, FeedbackWorker
import app
import tkinter as tk
held=[]
class StickySim(SimFeedback):
    def __init__(self,config,path):
        super().__init__(config,path)
        self.port=config["push_port"]
    def connect(self):
        held.append(occupy(self.port))
        super().connect()
    def summary(self):
        return dict(super().summary(),valid_count=self.n)
    # Never release the socket here. The SDK process must exit to release it.

def simulate(root,port):
    def make(*args):
        def receiver(cfg,folder):
            return FeedbackWorker(dict(cfg,push_port=port),folder,factory=StickySim)
        return session.Session(*args,root=root,telemetry_cls=receiver,rig_cls=SimCameras)
    win=tk.Tk()
    win.withdraw()
    errs=[]
    win.report_callback_exception=lambda *e:errs.append(str(e))
    ui=app.App(win,make)
    def until(check):
        t=time.perf_counter()
        while not check():
            win.update()
            time.sleep(.01)
            if errs or time.perf_counter()-t>10:raise RuntimeError((ui.state,ui.msg.cget("text"),errs))
    try:
        for kind in (0,1,1):
            ui.kind.current(kind)
            ui.arm.invoke()
            until(lambda:ui.state=="ready" or ui.state=="done")
            assert ui.state=="ready",ui.msg.cget("text")
            ui.start.invoke()
            until(lambda:ui.state=="recording")
            until(lambda:ui.session.telemetry.summary()['valid_count']>=9)
            ui.stop.invoke()
            until(lambda:ui.state=="done")
            stats=ui.session.data['feedback']['receiver']
            print(ui.session.data["kind"],port,stats,ui.msg.cget("text"),flush=True)
            assert not ui.session.data["errors"] and stats["port_released"] and stats["joined"]
            assert ui.session.quality["gripper_changed"]
            verify_port_released(port)
    finally:
        if ui.session:
            ui.session.request_end()
            if ui.state not in ("idle","done"):
                deadline=time.perf_counter()+10
                while ui.state!="done" and time.perf_counter()<deadline:
                    win.update()
                    time.sleep(.02)
    win.destroy()
    print("PASS repeated UDP binding under one window")
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        with occupy(int(os.environ.get("SIMULATE_PORT",0))) as probe:
            port=probe.getsockname()[1]
        simulate(Path(d),port)
