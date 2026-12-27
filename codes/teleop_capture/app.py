"""Single operator desktop UI. Opening this window does not access any devices."""
import argparse
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from record_bin import RecordBin
from session import (Session, ROLES, TYPES, OUTCOMES, CORRECTIONS, PINS, ORIENTATIONS,
                     HERE, settings, raw_root)

BG, PANEL, NAVY, MUTED, TEAL, RED = "#f0f4f8", "#ffffff", "#132d43", "#48647b", "#08766c", "#a63826"
FONT = "Microsoft YaHei UI"


def label(box, text="", size=14, color=NAVY, bold=False, **kw):
    return tk.Label(box, text=text, bg=box["bg"], fg=color,
                    font=(FONT, -size, "bold" if bold else "normal"), **kw)


def panel(parent, bg=PANEL):
    return tk.Frame(parent, bg=bg)


def button(box, text, fn, color=TEAL):
    return tk.Button(box, text=text, command=fn, font=(FONT,-15,"bold"), bg=color, fg="white",
                     activebackground=NAVY, activeforeground="white", padx=13, pady=6, relief="flat",
                     disabledforeground="#b0bdc9", cursor="hand2", takefocus=False)


def choice(box, text, choices, width):
    label(box,text,14,MUTED).pack(side="left",padx=(10,4))
    control=ttk.Combobox(box,state="readonly",values=choices,width=width,font=(FONT,-14))
    control.current(0)
    control.pack(side="left",padx=(0,5))
    return control


def show_num(value):
    return "—" if value is None else f"{value:.1f}"


class App:
    def __init__(self, root, make_session=Session, recordings_root=None):
        self.root=root
        self.new=make_session
        root.title("拔销研究   /   独立遥操作采集")
        root.configure(bg=BG)
        w,h=min(root.winfo_screenwidth()-28,1100),min(root.winfo_screenheight()-78,810)
        root.geometry(f"{w}x{h}+12+12")
        root.minsize(920,612)
        root.option_add("*TCombobox*Listbox.font",(FONT,-14))
        self.shots={}
        self.session=None
        self.events=queue.SimpleQueue()
        self.latest=None
        self.closing=False
        self.state="idle"
        self.bin = None
        self.completed = None
        self.removed = None
        self.clear_offer = self.held = self.notice = None
        self.clearing = False
        self.view={}
        self.last_draw=None
        top=panel(root,NAVY)
        top.pack(fill="x")
        label(top,"RM75   /   遥操作采集",20,"white",True).pack(side="left",padx=18,pady=11)
        label(top,"不发动作。仅预录时可手动清错。Esc 仅结束记录，不能停机。",14,"#cee7ef").pack(side="right",padx=17)
        outer=panel(root,BG)
        outer.pack(fill="both",expand=True,padx=14,pady=10)
        row=panel(outer)
        row.pack(fill="x")
        self.kind=choice(row,"试次",TYPES,13)
        self.pin=choice(row,"目标",PINS,5)
        self.direction=choice(row,"销钉朝向",ORIENTATIONS,7)
        self.folder=button(row,"打开记录目录",self.browse,MUTED)
        self.folder.pack(side="right",padx=8,pady=6)
        self.undo=button(row,"撤销删除",self.restore,MUTED)
        self.undo.pack(side="right",padx=(4,0))
        self.clear_btn=button(row,"按住 1.5 秒清 4105",None,RED)
        self.clear_btn.configure(state="disabled",bg=MUTED,padx=9)
        self.clear_btn.pack(side="right",padx=(0,4))
        self.clear_btn.bind("<ButtonPress-1>",self.press_clear)
        self.clear_btn.bind("<ButtonRelease-1>",self.release_clear)
        self.clear_btn.bind("<Leave>",self.cancel_hold)
        root.bind("<FocusOut>",self.cancel_hold,add="+")
        foot=panel(outer)
        foot.pack(side="bottom",fill="x",pady=(8,0))
        self.arm=button(foot,"① 连接并预录",self.open)
        self.start=button(foot,"② 标记开始  / 空格",self.begin)
        self.stop=button(foot,"③ 结束并保存  / Esc",self.end,RED)
        for b in (self.arm,self.start,self.stop):
            b.pack(side="left",padx=(9,0),pady=9)
        self.start["state"]=self.stop["state"]="disabled"
        self.result=button(foot,"补记结果",self.review,MUTED)
        self.result.pack(side="right",padx=8)
        self.result["state"]="disabled"
        self.discard=button(foot,"删除本条并重录",lambda:self.remove(True),RED)
        self.discard.pack(side="right",padx=(6,0))
        self.delete_only=button(foot,"仅删除",lambda:self.remove(False),MUTED)
        self.delete_only.pack(side="right",padx=(6,0))
        self.msg=label(outer,"",15,MUTED,anchor="w",justify="left",wraplength=w-66)
        self.msg.pack(side="bottom",fill="x",pady=(6,0))
        self.set_message("先退出 SFT 和其他采集程序。选好试次后再连接。预录画面和反馈会保存，空格标记正式起点。")
        readings=panel(outer)
        readings.pack(side="bottom",fill="x",pady=(8,0))
        self.stage=label(readings,"尚未连接",18,TEAL,True)
        self.stage.pack(side="left",padx=11,pady=8)
        self.info=label(readings,"夹爪开度  —       RM+  —       反馈  —       末端力  —",16,NAVY,True)
        self.info.pack(side="right",padx=10)
        views=panel(outer,BG)
        views.pack(fill="both",expand=True,pady=(8,0))
        for i in range(2): views.rowconfigure(i,weight=1,uniform="v")
        views.columnconfigure(0,weight=2,uniform="p")
        views.columnconfigure(1,weight=1,uniform="p")
        for i,role in enumerate(ROLES):
            slot=panel(views,"#142b40")
            slot.grid(row=max(0,i-1),column=int(i>0),rowspan=1 if i else 2,sticky="nsew",
                      padx=(6 if i else 0,0),pady=(5 if i==2 else 0,0))
            image=label(slot,["腕部主视角","左侧相机","右侧相机"][i],18,"#aec8d9")
            image.place(x=0,y=0,relwidth=1,relheight=1)
            self.view[role]=image
            label(slot,["腕部","左侧","右侧"][i],13,"white",True,padx=8,pady=3).place(x=7,y=6)
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.bind("<Escape>",self.end)
        root.bind("<space>",self.begin)
        if recordings_root is not None or make_session is Session:
            try:
                self.bin = RecordBin(recordings_root or raw_root())
                self.removed = self.bin.last_deleted()
                self.completed = self.bin.previous()
                if self.completed:
                    self.set_message(f"尚未连接。上条记录 {self.completed.name}。可重新采集或删除上条。")
            except (OSError, ValueError) as exc:
                self.set_message(f"无法读取上条记录。{exc}", True)
        self.update_actions()
        self.root.after(70,self.tick)

    def set_message(self,text,alert=False):
        self.msg.configure(text=text,fg=RED if alert else MUTED)

    def set_offer(self, token=None):
        if token != self.clear_offer:
            self.cancel_hold()
        self.clear_offer = token
        self.clear_btn.configure(state="normal" if token else "disabled",bg=RED if token else MUTED)

    def cancel_hold(self, event=None):
        self.held = None
        self.clear_btn.configure(relief="flat")

    def press_clear(self, event):
        if (self.state == "ready" and self.clear_offer and not self.clearing and not self.closing
                and self.latest and time.perf_counter()-self.latest[2] < .5):
            self.held = (self.clear_offer, time.perf_counter())
            self.clear_btn.configure(relief="sunken")
        return "break"

    def release_clear(self, event):
        held = self.held
        self.cancel_hold()
        if (held and held[0] == self.clear_offer and self.state == "ready" and not self.clearing
                and not self.closing and self.latest and time.perf_counter()-self.latest[2] < .5
                and 0 <= event.x < self.clear_btn.winfo_width()
                and 0 <= event.y < self.clear_btn.winfo_height()
                and 1.5 <= time.perf_counter() - held[1] <= 6):
            self.clearing = self.session.request_clear(held[0])
            self.set_offer()
            self.start["state"] = "disabled"
            if self.clearing:
                self.set_message("正在复查主控、关节与静止状态。请勿操作遥控端。",True)
        return "break"

    def browse(self):
        path = self.session.folder if self.session else self.completed
        base = self.bin.raw if self.bin else raw_root()
        if not path or not path.is_dir():
            path = base
            path.mkdir(parents=True,exist_ok=True)
        os.startfile(str(path))

    def update_actions(self):
        idle = self.state in {"idle", "done"} and not self.closing
        can_remove = idle and self.completed is not None
        self.delete_only["state"] = self.discard["state"] = "normal" if can_remove else "disabled"
        self.discard["text"] = "删除上条并重录" if self.state == "idle" and self.completed else "删除本条并重录"
        self.undo["state"] = "normal" if idle and self.removed else "disabled"

    def remove(self, retry):
        folder = self.completed
        if self.state not in {"done", "idle"} or self.closing or not folder:
            return
        try:
            data = self.bin.details(folder)
            settings = (data["kind"], data.get("target") or self.pin.get(),
                        data.get("orientation") or self.direction.get())
            if any(v not in choices for v,choices in zip(settings, (TYPES,PINS,ORIENTATIONS))):
                raise ValueError("记录中的试次、目标或朝向无法识别")
            action = "随后按原设置连接并预录，按空格才正式开始。" if retry else "删除后保持未连接。"
            title = "删除本条并重录" if retry else "仅删除这条记录"
            description = "  ·  ".join(v for v in (data["kind"],data.get("target"),data.get("orientation")) if v)
            if not messagebox.askyesno(title, f"{description}\n{folder.name}\n\n"
                    f"将这条记录的三路录像、反馈和补记一起移入回收站，可撤销。\n{action}",
                    parent=self.root, icon="warning", default="no"):
                return
            if self.state not in {"done","idle"} or self.completed != folder or self.closing:
                return
            self.removed = self.bin.discard(folder)
        except (OSError, ValueError, KeyError) as exc:
            self.set_message(f"未能移入回收站。{exc}", True)
            return
        self.completed = self.session = self.latest = None
        self.state = "idle"
        self.result["state"] = "disabled"
        self.arm.configure(text="① 连接并预录",state="normal")
        self.stage.configure(text="已移入回收站",fg=TEAL)
        self.info.configure(text=folder.name)
        self.set_message("可在右上角撤销删除。点击连接并预录可录制新的一条。")
        self.update_actions()
        if retry:
            for control,value in zip((self.kind,self.pin,self.direction),settings):
                control.set(value)
            self.open()

    def restore(self):
        folder = self.removed
        if self.state not in {"done","idle"} or self.closing or not folder:
            return
        if not messagebox.askyesno("撤销删除",f"将 {folder.name} 恢复到原记录目录？\n保留新录制的记录。",
                                   parent=self.root,default="no"):
            return
        try:
            restored = self.bin.restore(folder)
        except (OSError, ValueError) as exc:
            self.set_message(f"未能恢复记录。{exc}", True)
            return
        self.removed = None
        try:
            self.removed = self.bin.last_deleted()
        except (OSError,ValueError):
            pass
        if not self.session and not self.completed:
            self.completed = restored
            self.stage.configure(text="已恢复",fg=TEAL)
            self.info.configure(text=restored.name)
        self.set_message(f"已恢复 {restored.name}。原始录像、反馈和补记均已回到记录目录。")
        self.update_actions()

    def publish(self,kind,value):
        if kind=="frame":
            self.latest=value
        else:
            self.events.put((kind,value))

    def worker(self):
        try:
            self.session.run(self.publish)
            self.publish("finished",None)
        except Exception as exc:
            self.publish("finished",str(exc))

    def open(self):
        if self.state not in {"idle","done"} or self.closing or self.arm["state"]=="disabled":return
        try:
            self.session=self.new(self.kind.get(),self.pin.get(),self.direction.get())
        except Exception as e:
            self.set_message("无法创建记录。"+str(e),True)
            return
        self.state="opening"
        self.notice = None
        self.clearing = False
        self.set_offer()
        self.completed = None
        self.update_actions()
        self.latest=None
        for role,widget in self.view.items():
            widget.configure(image="",text="连接中")
        self.shots.clear()
        self.info.configure(text="等待三路图像与关节、夹爪、六维力反馈")
        self.stage.configure(text="正在连接",fg=TEAL)
        self.arm["state"]=self.result["state"]="disabled"
        for c in (self.kind,self.pin,self.direction):c["state"]="disabled"
        self.stop["state"]="normal"
        self.set_message("将打开反馈推送和摄像头。请等三路画面与反馈就绪后再按空格。")
        threading.Thread(target=self.worker,daemon=False).start()

    def begin(self,e=None):
        if self.state=="ready" and self.start["state"]=="normal":
            self.session.request_start()
        return "break"

    def end(self,e=None):
        if self.state in {"opening","ready","recording"}:
            self.session.request_end()
            self.saving()
        return "break"

    def saving(self):
        self.state="saving"
        self.set_offer()
        self.start["state"]=self.stop["state"]="disabled"
        self.stage.configure(text="收尾中",fg=MUTED)
        self.set_message("正在关闭采集设备、写入时间戳和检查文件。请保留窗口。")

    def draw(self,value):
        frames,row,t,issues,summary=value
        for role in ROLES:
            widget=self.view[role]
            rgb=frames["observation.images."+role+"_camera"].rgb
            scale=min(widget.winfo_width()/rgb.shape[1],widget.winfo_height()/rgb.shape[0])
            if scale<=0:continue
            # Only the on-screen preview is resized. Raw video uses the camera's configured resolution.
            size=(max(1,int(rgb.shape[1]*scale)),max(1,int(rgb.shape[0]*scale)))
            image=Image.fromarray(rgb).resize(size,Image.Resampling.BILINEAR)
            self.shots[role]=ImageTk.PhotoImage(image)
            widget.configure(image=self.shots[role],text="")
        started=self.session.data["start_s"]
        if started is None:
            self.state="ready"
            self.stage.configure(text="预录中",fg=TEAL)
            self.start["state"]="disabled" if issues or self.clearing else "normal"
            self.set_message("请核对腕部、左、右画面。按空格标记开始，等“记录中”出现再做示范。")
        else:
            self.state="recording"
            self.stage.configure(text=f"● 记录中   {max(0,t-started):.1f} 秒",fg=RED)
            self.start["state"]="disabled"
            self.set_message("保留调整前、纠偏、实际开合与结果。操作结束后按 Esc 存档，未完成也会保留。")
        if issues:self.set_message("  /  ".join(issues)+"。请查看现场和采集状态。",True)
        can_offer = started is None and row is None and not self.clearing and not self.closing
        self.set_offer(summary.get("clear_offer") if can_offer else None)
        if self.clearing:
            self.set_message("正在复查 4105，请保持停稳。不会自动开始录制。",True)
        elif self.held:
            elapsed = time.perf_counter()-self.held[1]
            msg = ("已超时，松开取消" if elapsed > 6 else
                   "松开确认系统清错" if elapsed >= 1.5 else f"再按住 {1.5-elapsed:.1f} 秒")
            self.set_message(f"{msg}，移出按钮可取消。请确认已退出遥操作、停稳并已处理超速原因。",True)
        elif self.clear_offer:
            self.set_message("主控 4105。仅在已退出拖动和遥操作、已停稳且超速原因已处理后，按住右上按钮 1.5 秒再松开，执行一次系统清错。",True)
        elif row is None and summary.get("clear_attempted") and issues:
            self.set_message("  /  ".join(issues)+"。本次预录已尝试清错，请暂停并在示教器核对。", True)
        if self.notice and time.perf_counter() < self.notice[0] and started is None and not self.held:
            result = self.notice[1]
            if not result["ok"] or not issues:
                self.set_message(result["message"]+("  /  "+"  /  ".join(issues) if issues else ""),True)
        if row is None:
            self.info.configure(text="已收到异常反馈，请核对设备状态" if summary.get("invalid_count") else "等待设备反馈")
        else:
            s=row["state"]
            self.info.configure(text=f"开度  {s[7]:g}     RM+  在线    夹爪状态  {row['dof_state']}     "
                f"反馈  {show_num(summary.get('observed_hz'))} Hz     力  {s[13]:.1f}   {s[14]:.1f}   {s[15]:.1f}")

    def finish(self,error):
        self.state="done"
        self.set_offer()
        self.clearing = False
        s=self.session
        q=s.quality
        self.latest=None
        self.start["state"]=self.stop["state"]="disabled"
        self.arm.configure(text="① 再录一条",state="normal")
        for c in (self.kind,self.pin,self.direction):c["state"]="readonly"
        if s.data["start_s"] is not None:self.result["state"]="normal"
        problems=([error] if error else [])+s.data["errors"]+q.get("warnings",[])
        stats=s.data.get("feedback",{})
        if s.data["start_s"] is None and stats.get("invalid_count"):
            problems.insert(0,f"未正式录制。历史异常 {stats['invalid_count']} 条，最近一次为 {stats.get('last_error') or '状态无效'}")
        if s.data.get("manual_clear_4105",{}).get("ok"):
            problems.append("预录清错后曾复核正常，历史报警保留")
        if not q.get("gripper_changed") and s.data["start_s"] is not None:
            problems.insert(0,"未证实开度变化，先别批量录制")
        self.stage.configure(text="请检查" if problems else ("已保存" if q else "仅预录"),fg=RED if problems else TEAL)
        self.info.configure(text=f"开度  {show_num(q.get('gripper_min'))} 至 {show_num(q.get('gripper_max'))}    "
            f"反馈  {q.get('feedback_count',0)} 条     {show_num(q.get('feedback_hz'))} Hz")
        if s.data["start_s"] is None:
            self.info.configure(text=f"预录有效反馈 {stats.get('valid_count',0)} 条    异常 {stats.get('invalid_count',0)} 条")
        msg="  /  ".join(problems)[:220] if problems else ("请复看录像，确认开度和实际动作一致。可稍后补记结果。" if q else "未标记正式开始。")
        self.set_message(s.folder.name+"    "+msg,bool(problems))
        for widget in self.view.values():widget.configure(image="",text="采集已结束")
        self.shots.clear()
        if s.data.get("feedback",{}).get("receiver",{}).get("joined") is False:
            self.arm["state"]="disabled"
            self.set_message(msg+"。接收进程未确认退出。请先核对设备和采集状态。",True)
        elif not error and s.folder.parent.name == "raw":
            try:
                if not self.bin or self.bin.raw != s.folder.parent.absolute():
                    self.bin = RecordBin(s.folder.parent)
                    self.removed = self.bin.last_deleted()
                self.bin.details(s.folder)
                self.completed = s.folder
            except (OSError, ValueError) as exc:
                self.set_message(f"{msg}。暂不能删除本条。{exc}", True)
        self.update_actions()
        if self.closing:
            if problems:messagebox.showwarning("记录有待核对",msg)
            self.root.destroy()

    def review(self):
        s=self.session
        dlg=tk.Toplevel(self.root)
        dlg.title("单人记录   /   "+s.folder.name)
        dlg.configure(bg=PANEL)
        label(dlg,"可留待复看，结果不算自主成功",17,TEAL,True).pack(pady=14)
        def row():
            r=panel(dlg)
            r.pack(padx=13,pady=5,fill="x")
            return r
        outcome=choice(row(),"现场结果",OUTCOMES,24)
        correction=choice(row(),"纠偏类型",CORRECTIONS,24)
        angle=choice(row(),"销钉朝向",ORIENTATIONS,24)
        angle.set(s.data["orientation"] or "待复看")
        def entry(name):
            r=row()
            label(r,name,14,MUTED).pack(side="left",padx=8)
            text=ttk.Entry(r,width=30)
            text.pack(side="left")
            return text
        batch=entry("复位批次")
        notes=entry("补充说明")
        previous=s.folder/"review.json"
        if previous.exists():
            import json
            record=json.loads(previous.read_text(encoding="utf-8"))
            for c,k in [(angle,"orientation"),(outcome,"outcome"),(correction,"correction")]:c.set(record[k])
            batch.insert(0,record["reset_batch"] or "")
            notes.insert(0,record["notes"])
        def submit():
            s.review(outcome.get(),correction.get(),angle.get(),batch.get(),notes.get())
            dlg.destroy()
        button(dlg,"保存本条补记",submit).pack(pady=13)
        dlg.transient(self.root)
        dlg.grab_set()

    def tick(self):
        while not self.events.empty():
            event,value=self.events.get()
            if event=="saving":self.saving()
            elif event=="clear_result":
                self.clearing = False
                self.notice = (time.perf_counter()+5, value)
            elif event=="finished":
                self.finish(value)
                if self.closing:return
        latest=self.latest
        if self.state in {"opening","ready","recording"} and latest:
            if time.perf_counter()-latest[2]>1.0:
                self.set_offer()
                self.start["state"]="disabled"
                self.set_message("预览长时间没有更新，请结束记录后检查采集状态。",True)
            elif getattr(self,"last_draw",None)!=latest[2]:
                self.draw(latest)
                self.last_draw=latest[2]
        self.root.after(85,self.tick)

    def close(self):
        if self.state in {"idle","done"}:
            self.root.destroy()
        else:
            self.closing=True
            self.end()


def main():
    parser=argparse.ArgumentParser(description="独立遥操作记录")
    parser.add_argument("--grasp", action="store_true",help="预选遥操作抓拔，不连接设备")
    parser.add_argument("--check",action="store_true",help="仅核对依赖与配置，不连接设备")
    args=parser.parse_args()
    if args.check:
        import importlib.util
        import quality,feedback_worker,telemetry
        cfg=settings()
        missing=[k for k in ("numpy","cv2","PIL","Robotic_Arm","pyrealsense2") if not importlib.util.find_spec(k)]
        if missing:raise RuntimeError(f"缺少依赖 {missing}")
        print("本地配置和依赖就绪，未打开硬件。",list(cfg["cameras"]),raw_root())
        return
    if sys.platform!="win32":raise RuntimeError("请使用 Windows 启动采集窗口")
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()
    root=tk.Tk()
    ui=App(root)
    if args.grasp:ui.kind.current(1)
    root.mainloop()


if __name__=="__main__":main()
