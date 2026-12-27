"""Windows entry point. Nothing connects before an explicit click."""
from __future__ import annotations

import argparse
import importlib.util
import multiprocessing
import os
import queue
import sys
import threading
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from capture import Capture, PURPOSES, PINS, ORIENTATIONS, configure, settings, raw_root
from app import label, panel, button, choice, App, FONT, TEAL, MUTED, NAVY, BG, RED

VIEWS = (("hand", "腕部彩色"), ("depth", "同帧深度  ·  黑色无读数"),
         ("left", "左侧"), ("right", "右侧"))


def depth_image(z, scale, size):
    small = cv2.resize(z, size, interpolation=cv2.INTER_NEAREST)
    # Display only. Save native and registered integer values including zeros.
    gray = np.clip(255 - small.astype(np.float32) * float(scale) * 255 / 1.2, 0, 255)
    rgb = cv2.applyColorMap(gray.astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1]
    rgb[small == 0] = 0
    return rgb


class Window:
    def __init__(self, root, factory=Capture):
        self.root, self.factory = root, factory
        self.state = "idle"
        self.events = queue.SimpleQueue()
        self.latest = self.session = self.last_time = None
        self.closing = False
        self.views, self.photos = {}, {}
        root.title("RM75   /   v3 同步采集   ·   独立遥操作")
        root.configure(bg=BG)
        w, h = min(1152, root.winfo_screenwidth()-32), min(864, root.winfo_screenheight()-85)
        root.geometry(f"{w}x{h}+12+10")
        root.minsize(850, 540)
        root.option_add("*TCombobox*Listbox.font", (FONT, -14))
        header = panel(root, NAVY)
        header.pack(fill="x")
        label(header, "RM75    /    近区同步采集", 20, "white", True).pack(side="left", padx=16, pady=10)
        label(header, "独立遥操作   ·   不发动作   ·   Esc 只结束采集，不能停机", 14,
              "#d0e8f6").pack(side="right", padx=16)
        body = panel(root, BG)
        body.pack(fill="both", expand=True, padx=12, pady=8)
        bar = panel(body)
        bar.pack(fill="x")
        self.purpose = choice(bar, "内容", PURPOSES, 20)
        self.pin = choice(bar, "目标", PINS, 6)
        self.direction = choice(bar, "销钉朝向", ORIENTATIONS, 8)
        self.folder = button(bar, "打开记录目录", self.browse, MUTED)
        self.folder.pack(side="right", padx=9, pady=6)
        self.folder["state"] = "disabled"
        controls = panel(body)
        controls.pack(side="bottom", fill="x")
        self.connect = button(controls, "① 连接并预录", self.open)
        self.start = button(controls, "② 标记开始  /  空格", self.begin)
        self.stop = button(controls, "③ 结束并保存  /  Esc", self.end, RED)
        self.review = button(controls, "补记结果", lambda: App.review(self), MUTED)
        for b in (self.connect, self.start, self.stop, self.review):
            b.pack(side="right" if b is self.review else "left", padx=8, pady=8)
            if b is not self.connect:
                b["state"] = "disabled"
        self.msg = label(body, "选实际朝向。连接后预录也会保存。请等四幅图和反馈刷新，再按空格。",
                         14, MUTED, anchor="w", justify="left", wraplength=w-52)
        self.msg.pack(side="bottom", fill="x", pady=6)
        readings = panel(body)
        readings.pack(side="bottom", fill="x")
        self.stage = label(readings, "尚未连接", 18, TEAL, True)
        self.stage.pack(side="left", padx=10, pady=7)
        self.info = label(readings, "深度  —     开度  —     反馈  —     腕力  —", 15, NAVY, True)
        self.info.pack(side="right", padx=10)
        grid = panel(body, BG)
        grid.pack(fill="both", expand=True, pady=5)
        for i in range(2):
            grid.rowconfigure(i, weight=1, uniform="row")
            grid.columnconfigure(i, weight=1, uniform="col")
        for i, (role, title) in enumerate(VIEWS):
            box = panel(grid, "#0d2435")
            box.grid(row=i//2, column=i%2, sticky="nsew", padx=2, pady=2)
            self.views[role] = label(box, title, 17, "#b6d7e6")
            self.views[role].place(relwidth=1, relheight=1)
            label(box, title, 13, "white", True, padx=8, pady=3).place(x=7, y=6)
        root.bind("<space>", self.begin)
        root.bind("<Escape>", self.end)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(65, self.tick)

    def browse(self):
        if self.session:
            os.startfile(str(self.session.folder))

    def message(self, text, alert=False):
        self.msg.configure(text=text, fg=RED if alert else MUTED)

    def publish(self, event, value):
        if event == "frame":
            self.latest = value  # preview is bounded to one set
        else:
            self.events.put((event, value))

    def worker(self):
        try:
            self.session.run(self.publish)
        except Exception as exc:
            self.publish("finished", str(exc))
        else:
            self.publish("finished", None)

    def open(self):
        if self.state not in ("idle", "done") or self.closing or self.connect["state"] == "disabled":
            return
        try:
            self.session = self.factory(self.purpose.get(), self.pin.get(), self.direction.get())
        except Exception as exc:
            self.message("无法创建记录  " + str(exc), True)
            return
        self.root.focus_set()
        self.latest = self.last_time = None
        self.state = "opening"
        self.stage.configure(text="正在连接", fg=TEAL)
        self.info.configure(text="等待三路彩色、腕部深度和设备反馈")
        self.message("连接后开始预录，四幅图和反馈正常再按空格。")
        for c in (self.purpose, self.pin, self.direction, self.connect, self.start, self.review):
            c["state"] = "disabled"
        self.folder["state"] = self.stop["state"] = "normal"
        threading.Thread(target=self.worker, name="capture-session", daemon=False).start()

    def begin(self, event=None):
        if self.state == "ready" and self.start["state"] == "normal":
            self.session.request_start()
        return "break"

    def end(self, event=None):
        if self.state in ("opening", "ready", "recording"):
            self.session.request_end()
            self.saving()
        return "break"

    def saving(self):
        self.state = "saving"
        self.stop["state"] = self.start["state"] = "disabled"
        self.stage.configure(text="保存核对中", fg=MUTED)
        self.message("正在关闭采集、保存原件和核对时间，请保留窗口。")

    def draw(self, value):
        frames, row, t, issues, summary = value
        z, scale = frames["depth"]
        cover = np.count_nonzero(z) / z.size
        for role, widget in self.views.items():
            ratio = min(widget.winfo_width()/z.shape[1], widget.winfo_height()/z.shape[0])
            size = (max(1, int(z.shape[1]*ratio)), max(1, int(z.shape[0]*ratio)))
            if role == "depth":
                rgb = depth_image(z, scale, size)
            else:
                source = frames["observation.images."+role+"_camera"].rgb
                rgb = cv2.resize(source, size, interpolation=cv2.INTER_LINEAR)
            self.photos[role] = ImageTk.PhotoImage(Image.fromarray(rgb))
            widget.configure(image=self.photos[role], text="")
        written = min(s.recorded_frames for s in frames["stats"].values())
        drops = sum(s.dropped_frames for s in frames["stats"].values())
        active = self.session.data["start_s"]
        detail = "等待设备反馈"
        if row:
            s = row["state"]
            hz = summary.get("observed_hz") or 0.
            detail = f"开度  {s[7]:g}    反馈  {hz:.1f} Hz    腕力  {s[13]:.1f}   {s[14]:.1f}   {s[15]:.1f}"
        self.info.configure(text=f"深度非零  {cover:.0%}    {detail}    写盘丢帧  {drops}")
        if active is None:
            self.state = "ready"
            self.stage.configure(text="预录中", fg=TEAL)
            self.start["state"] = "disabled" if issues or not written or not cover else "normal"
            self.message("四幅图和反馈正常后按空格，看到“记录中”再开始示范。"
                         if written else "正在确认三路录像开始写入。")
        else:
            self.state = "recording"
            self.stage.configure(text=f"● 记录中  {max(0,t-active):.1f} 秒", fg=RED)
            self.start["state"] = "disabled"
            self.message("完成操作并停稳后按 Esc 保存。请保留实际结果，稍后再补记。")
        if issues or not cover:
            self.message("  /  ".join(issues or ["深度当前全部缺测"]) + "。请核对现场和采集状态。", True)

    def finish(self, error):
        self.state = "done"
        self.latest = None
        s, q = self.session, self.session.quality
        feedback = s.data.get("feedback", {})
        failures = ([error] if error else []) + s.data["errors"]
        warnings = q.get("warnings", [])
        sync = q.get("rgbd")
        if sync:
            detail = f"时序配齐  {sync['matched']} / {sync['total']} 帧     有效反馈  {q['feedback_count']} 条"
        else:
            detail = f"反馈  {feedback.get('valid_count',0)} 条    反馈异常  {feedback.get('invalid_count',0)} 条"
        self.info.configure(text=detail)
        state = "保存异常" if failures else "已保存·待核" if warnings else "已保存" if q else "仅预录"
        self.stage.configure(text=state, fg=RED if failures or warnings else TEAL)
        self.message(s.folder.name+"    "+(" / ".join(failures+warnings)[:210] or
                     ("已保存同步索引，可稍后补记。" if q else "未标记开始，预录已保留。")),
                     bool(failures or warnings))
        self.start["state"] = self.stop["state"] = "disabled"
        if s.data["start_s"] is not None:
            self.review["state"] = "normal"
        for c in (self.purpose, self.pin, self.direction):
            c["state"] = "readonly"
        for widget in self.views.values():
            widget.configure(image="", text="采集已结束")
        self.photos.clear()
        self.connect.configure(text="① 再录一条", state="normal")
        if (feedback.get("receiver", {}).get("joined") is False or error
                or any("关闭设备" in msg or "上报恢复" in msg or "Enable UDP" in msg
                       for msg in failures)):
            self.connect["state"] = "disabled"
            self.message("收尾或上报状态未确认，请先核对设备和采集状态。  "+
                         " / ".join(failures)[:155], True)
        if self.closing:
            self.root.destroy()

    def tick(self):
        try:
            while not self.events.empty():
                name, value = self.events.get()
                if name == "saving":
                    self.saving()
                elif name == "finished":
                    self.finish(value)
                    if self.closing:
                        return
            frame = self.latest
            if self.state in ("opening", "ready", "recording") and frame:
                if time.perf_counter() - frame[2] > 1.:
                    self.start["state"] = "disabled"
                    self.message("预览未刷新，请检查采集状态。", True)
                elif frame[2] != self.last_time:
                    self.draw(frame)
                    self.last_time = frame[2]
        except Exception as exc:
            self.start["state"] = "disabled"
            self.message("预览异常  "+str(exc), True)
        self.root.after(75, self.tick)

    def close(self):
        if self.state in ("idle", "done"):
            self.root.destroy()
        else:
            self.closing = True
            self.end()


def main():
    parser = argparse.ArgumentParser(description="RM75 RGB-D 近区同步采集")
    parser.add_argument("--check", action="store_true", help="仅检查依赖，不连接硬件")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise RuntimeError("请用 Windows 的 pi05_client 启动")
    cfg = configure(settings())
    for module in ("Robotic_Arm", "pyrealsense2"):
        if not importlib.util.find_spec(module):
            raise RuntimeError("缺少依赖 "+module)
    if args.check:
        import feedback_worker, telemetry, pyrealsense2
        print("配置与依赖正常，未连接设备。", cv2.__version__, cfg["cameras"], raw_root())
        return
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    Window(root)
    root.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
