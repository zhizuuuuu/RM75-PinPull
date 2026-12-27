"""Local display for one operator using the physical teach pendant."""
from __future__ import annotations

import ctypes
import math
import multiprocessing
import os
import sys
import tkinter as tk
from tkinter import messagebox

from marked_session import MarkedSession, CONTENTS, raw_root, clock, PINS, ORIENTATIONS, check_sample
from desktop import Window, panel, label, button, TEAL, NAVY, MUTED, RED
from jog_bin import JogBin, FINAL


class PendantBin(JogBin):
    """The shared per-day tree also contains other recorders' sessions."""
    def _belongs(self, data):
        return (data.get("capture_schema")=="rm75_teleop_rgbd_v1"
                and data.get("recording_policy")=="mark_only_v1"
                and data.get("control_source")=="teach_pendant"
                and data.get("command_log") is False
                and data.get("synthetic") is self.simulated
                and data.get("source")==("synthetic_test" if self.simulated else "independent_teleoperation"))

    def details(self, folder, deleted=False):
        data=self._read(folder,deleted)
        if not self._belongs(data) or data.get("format")!="teleop_raw_v1":
            raise ValueError("不是本窗口的示教器记录")
        self._opened(data)
        end=data.get("end_s")
        if data.get("status") not in FINAL or type(end) not in (int,float) or not math.isfinite(end) or end<0:
            raise ValueError("本条尚未完成收尾")
        feedback=data.get("feedback")
        receiver=feedback.get("receiver") if isinstance(feedback,dict) else None
        if not isinstance(receiver,dict) or receiver.get("joined") is not True:
            raise ValueError("反馈进程退出未确认")
        return data


CONNECT="① 连接并预览"
PREVIEW="仅预览，不保存。用示教器摆位，按空格或点「标记开始」。看到「记录中」再开始示范。"


class PendantWindow(Window):
    def __init__(self,root,factory=MarkedSession,*,recordings_root=None):
        simulated=factory is not MarkedSession
        if simulated != (recordings_root is not None):
            raise ValueError("真机使用当天目录，模拟须指定独立目录")
        super().__init__(root,factory)
        root.title("RM75   /   示教器采集   ·   标记后录制")
        header,body=root.winfo_children()[:2]
        header.winfo_children()[0].configure(text="RM75    /    示教器采集")
        header.winfo_children()[1].configure(text="示教器控制   ·   电脑只采集   ·   Esc 结束采集，不能停机")
        self.connect.configure(text=CONNECT)
        self.stop.configure(text="③ 结束预览  /  Esc")
        self.purpose.configure(values=CONTENTS)
        self.simulated=simulated
        self.bin=PendantBin(recordings_root if simulated else raw_root(),simulated=simulated)
        self.completed=self.removed=None
        history=panel(body)
        history.pack(side="bottom",fill="x",after=self.connect.master,pady=(1,0))
        self.delete_only=button(history,"仅删除",lambda:self.remove(False),MUTED)
        self.discard=button(history,"删除本条并重录",lambda:self.remove(True),RED)
        self.undo=button(history,"撤销删除",self.restore,MUTED)
        for b in (self.delete_only,self.discard,self.undo):
            b.configure(pady=4,padx=10,state="disabled")
            b.pack(side="left",padx=7,pady=3)
        self.record_hint=label(history,"",13,MUTED,anchor="w")
        self.record_hint.pack(side="left",padx=5,fill="x",expand=True)
        self.message("连接只打开预览和状态反馈。标记开始前不录制，未标记就结束不会创建记录。")
        self.refresh_records()

    def open(self):
        if not self.manage_ready():
            return
        super().open()
        if self.state=="opening":
            self.completed=None
            self.update_actions()
            self.folder["state"]="disabled"
            self.stop.configure(text="③ 结束预览  /  Esc")
            self.message("正在连接相机和状态上报。当前未录制。")

    def begin(self,event=None):
        if self.state=="ready" and self.start["state"]=="normal" and self.latest:
            if not 0<=clock.monotonic()-self.latest[2]<=.5:
                self.message("预览未刷新，请核对画面。",True)
                return "break"
            self.session.request_start()
            if self.session.pending_start.is_set():
                self.start["state"]="disabled"
                self.stage.configure(text="准备录制",fg=NAVY)
                self.message("正在打开记录文件，等「记录中」再操作示教器。")
        return "break"

    def draw(self,value):
        super().draw(value)
        frames,row,_,issues,_=value
        mode=row.get("arm_mode") if row else None
        if mode is not None:
            self.info.configure(text=self.info["text"]+f"    模式 {mode}")
        if self.state=="ready":
            self.start["state"]="disabled"
            if self.session.pending_start.is_set():
                self.stage.configure(text="准备录制",fg=NAVY)
                self.message("正在打开记录文件，等「记录中」再操作示教器。")
                return
            self.stage.configure(text="仅预览 · 未录制",fg=NAVY)
            if not issues and frames["depth"][0].any():
                try:
                    check_sample(row,value[2],idle=False)
                except ValueError as exc:
                    self.message(str(exc)+"。未开始录制，请现场核实。",True)
                else:
                    self.start["state"]="normal"
                    self.message(PREVIEW)
        else:
            self.folder["state"]="normal"
            self.stop.configure(text="③ 结束并保存  /  Esc")
            start=self.session.data["start_s"]
            # A stale preview can still be displayed during the transition.
            # Do not invite the operator to move until all four streams are
            # in the new window and the writers have actually made progress.
            if not issues and (not row or row["time_s"]<start or
                    any(frames[f"observation.images.{k}_camera"].captured_at_s<start
                        for k in ("hand","left","right")) or
                    any(s.recorded_frames<1 for s in frames["stats"].values()) or
                    value[4].get("written_count",0)<1):
                self.stage.configure(text="等待首帧",fg=NAVY)
                self.message("已标记，正在核对视频、深度和反馈写入。请等显示「记录中」。")
            elif not issues:
                self.message("示教器控制，电脑正在记录。停稳后点「结束并保存」，或按 Esc。")
        if mode in (9,10,11):
            self.message(f"反馈模式 {mode}，请保持停止并按现场规程核实示教器。电脑只采集，不能停机或复位。",True)

    def saving(self):
        super().saving()
        if not self.session.created:
            self.stage.configure(text="结束预览",fg=MUTED)
            self.message("正在关闭相机并核对上报恢复。未标记，不保存本次预览。")

    def finish(self,error):
        super().finish(error)
        if self.closing:
            return
        s=self.session
        self.connect.configure(text=CONNECT)
        self.stop.configure(text="③ 结束预览  /  Esc")
        if not s.created:
            self.folder["state"]="disabled"
            self.review["state"]="disabled"
            if not error and not s.data["errors"]:
                self.stage.configure(text="预览已结束",fg=NAVY)
                self.message("未标记开始。本次没有生成记录。")
        if s.created and not s.data["start_s"]:
            self.stage.configure(text="录制未开始",fg=RED)
        self.refresh_records()


    def browse(self):
        path=self.session.folder if self.session else self.completed
        if path and path.is_dir():
            os.startfile(str(path))
        elif self.bin.raw.is_dir():
            os.startfile(str(self.bin.raw))

    def manage_ready(self):
        return self.state in ("idle","done") and not self.closing and self.connect["state"]=="normal"

    def update_actions(self):
        ready=self.manage_ready()
        delete=ready and self.completed is not None
        self.delete_only["state"]=self.discard["state"]="normal" if delete else "disabled"
        self.discard["text"]="删除上条并重录" if self.state=="idle" and delete else "删除本条并重录"
        self.undo["state"]="normal" if ready and self.removed else "disabled"
        if ready:
            self.folder["state"]="normal" if self.completed else "disabled"
        self.record_hint["text"]=("当前  "+self.completed.name if delete else
                                  "可恢复  "+self.removed.name if ready and self.removed else
                                  "保存后可删除或撤销" if not ready else "暂无可删除的示教器记录")

    def refresh_records(self):
        self.completed=self.removed=None
        try:
            if self.session is not None:
                self.bin=PendantBin(self.session.folder.parent,simulated=self.simulated)
                if self.manage_ready() and self.session.created:
                    self.bin.details(self.session.folder)
                    self.completed=self.session.folder
            else:
                self.completed=self.bin.previous()
            self.removed=self.bin.last_deleted()
        except (OSError,ValueError,KeyError) as exc:
            self.message(f"记录目录待核对。{exc}",True)
        self.update_actions()

    def remove(self,retry):
        folder=self.completed
        if not self.manage_ready() or not folder:
            return
        try:
            data=self.bin.details(folder)
            settings=(data["purpose"],data["target"],data["orientation"])
            if any(v not in choices for v,choices in zip(settings,(CONTENTS,PINS,ORIENTATIONS))):
                raise ValueError("请核对记录内容、目标和朝向")
            action="确认后按原设置重新连接并预览，标记开始后才录制。" if retry else "删除后保持未连接。"
            title="删除并重录" if retry else "仅删除"
            if not messagebox.askyesno(title,folder.name+"\n"+"  ·  ".join(settings)+
                    "\n\n将整条记录移入当天回收站，包含视频、深度、反馈和补记。可撤销。\n"+action,
                    parent=self.root,icon="warning",default="no"):
                return
            if not self.manage_ready() or self.completed!=folder:
                return
            self.removed=self.bin.discard(folder)
        except (OSError,ValueError,KeyError) as exc:
            self.message(f"未能移入回收站。{exc}",True)
            return
        self.completed=self.session=self.latest=None
        self.state="idle"
        self.review["state"]="disabled"
        self.connect.configure(text=CONNECT)
        self.stage.configure(text="已移入回收站",fg=TEAL)
        self.info.configure(text=folder.name)
        self.message("可点「撤销删除」恢复刚才的整条记录。")
        self.update_actions()
        if retry:
            for control,value in zip((self.purpose,self.pin,self.direction),settings):
                control.set(value)
            self.open()

    def restore(self):
        folder=self.removed
        if not self.manage_ready() or not folder:
            return
        if not messagebox.askyesno("撤销删除",f"将 {folder.name} 恢复到原记录目录？\n新录制的记录保留。",
                                   parent=self.root,default="no"):
            return
        if not self.manage_ready() or self.removed!=folder:
            return
        try:
            restored=self.bin.restore(folder)
        except (OSError,ValueError) as exc:
            self.message(f"未能恢复记录。{exc}",True)
            return
        self.message(f"已恢复 {restored.name}。")
        if not self.session or not self.session.created:
            self.session=None
            self.stage.configure(text="已恢复",fg=TEAL)
            self.info.configure(text=restored.name)
        self.refresh_records()

def main():
    if sys.platform!="win32" or len(sys.argv)!=1:
        raise SystemExit("请在 Windows 用 pi05_client 直接打开本窗口")
    ctypes.windll.user32.SetProcessDPIAware()
    root=tk.Tk()
    PendantWindow(root)
    root.mainloop()


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
