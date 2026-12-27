"""Single-operator front-stage monitor. Tk dispatches intent, never SDK calls."""
from __future__ import annotations

from datetime import datetime
from functools import partial
from time import monotonic

FONT = "Microsoft YaHei UI"
BG, WHITE, INK, MUTED = "#edf2f5", "#ffffff", "#122f43", "#496478"
TEAL, BLUE, RED, DARK = "#007468", "#315582", "#af392b", "#0d2030"
DIM, DIM_TEXT = "#e2e9ed", "#667c8c"
STEPS, ANGLES = (5, 10, 50), ("0.002", "0.005", "0.010")
OUTCOMES = ("夹住", "夹空", "不确定", "中止")
# X, Y and Z are logical right, up and forward for translations only.
DIRECTIONS = (("上", "Y", 1), ("下", "Y", -1), ("左", "X", -1),
              ("右", "X", 1), ("前", "Z", 1), ("后", "Z", -1))
CORRECTIONS = frozenset(("translate", "rotate", "grip"))
MOTION = CORRECTIONS | {"coarse", "reference"}


def _integer(value, limit, what):
    raw = str(value).strip()
    if not raw.isascii() or not raw.isdigit() or len(raw) > 4 or not 1 <= int(raw) <= limit:
        raise ValueError(f"{what}请输入 1 至 {limit} 的整数")
    return int(raw)


def _permitted(view, action, confirmed):
    return action in view["allowed"] and (
        action not in MOTION or view["simulated"] is True or confirmed is True)


def _parameters(view, action, confirmed, *, batch="", outcome="", speed="", target="",
                grasp=False, axis=None, sign=None, distance=5, angle="0.002"):
    """Use the reference actually displayed when clicked, never a newer one."""
    if not _permitted(view, action, confirmed):
        raise ValueError("当前阶段不允许此操作，或尚未勾选本人现场看护")
    if action == "mark":
        if not batch.strip() or not batch.strip().isprintable():
            raise ValueError("请填写本次复位批次")
        return dict(reset_batch=batch.strip())
    if action == "label":
        if outcome not in OUTCOMES:
            raise ValueError("请先选择这条试次的结果")
        return dict(outcome=outcome)
    if action not in MOTION:
        return {}
    request = dict(confirmed=True)
    if action == "coarse":
        return request
    request["ref_id"] = view["ref_id"]
    if action == "reference":
        return request
    request["speed"] = _integer(speed, view["max_speed"], "臂速百分比")
    if action == "grip":
        request.update(target=_integer(target, 1000, "目标开度"), grasp=grasp)
    else:
        if axis not in ("X", "Y", "Z") or sign not in (-1, 1):
            raise ValueError("请核对动作方向")
        if action == "translate":
            if str(distance) not in tuple(map(str, STEPS)):
                raise ValueError("请选择平移步长")
            amount = int(distance)
        elif action == "rotate" and angle in ANGLES:
            amount = float(angle)
        else:
            raise ValueError("请选择旋转步长")
        request.update(axis=axis, amount=sign * amount)
    return request


def _batch():
    return datetime.now().strftime("reset-%Y%m%d-%H%M%S")


def _font(size, bold=False):
    return (FONT, -size, "bold" if bold else "normal")


def _connection_notice(mode):
    return (
        f"{mode}    /    左上销钉朝右\n\n"
        "连接将打开三路相机与腕部深度，临时配置反馈上报。"
        "本次连接不运动，仅预览不录制。标记开始后才写盘。\n\n"
        "本轮每次预测会将三张 224 × 224 彩色图和 56 维状态发往已核实的 "
        "135000 步 SFT 服务。请先核实本次转发目标。\n\n"
        "请确认设备空载停稳、无报警或急停，相机空闲，其他控制端已停手。"
        "已按现场规程核实人员隔离、路径净空、独立限速与防护、急停和本人看护。\n\n"
        "是否允许本轮连接、采集及预测？"
    )


class Window:
    """All rendering runs on Tk's thread. The controller owns the live devices."""

    def __init__(self, root, controller):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root, self.controller = root, controller
        self.shown = None
        self.note_until = 0.0
        self.views, self.photos, self.buttons = {}, {}, []
        self.confirmed = tk.BooleanVar(root)
        self.grasp = tk.BooleanVar(root)
        self.target, self.speed = tk.StringVar(root), tk.StringVar(root, "2")
        self.batch = tk.StringVar(root, _batch())
        self.speed_limit = None
        root.title("RM75   /   第一阶段残差采集")
        root.configure(bg=BG)
        w = min(1580, root.winfo_screenwidth() - 40)
        h = min(940, root.winfo_screenheight() - 94)
        root.geometry(f"{w}x{h}+10+8")
        root.minsize(1120, 620)
        root.option_add("*TCombobox*Listbox.font", _font(15))
        self._header()
        self._footer()
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=(8, 0))
        side = tk.Frame(body, bg=WHITE, width=390)
        side.pack(side="right", fill="y", padx=(10, 0))
        side.pack_propagate(False)
        self._manual(side)
        self._preview(body)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.stop)
        self.tick()

    def _row(self, parent, **kw):
        box = self.tk.Frame(parent, bg=WHITE)
        box.pack(fill="x", **kw)
        return box

    def _text(self, parent, text="", size=14, color=INK, bold=False, **kw):
        return self.tk.Label(parent, text=text, font=_font(size, bold), bg=parent["bg"],
                             fg=color, bd=0, padx=0, pady=0, **kw)

    def _button(self, parent, action, text, color=TEAL, *, size=15, axis=None, sign=None):
        fn = self.stop if action == "stop" else partial(self.submit, action, axis, sign)
        button = self.tk.Button(parent, text=text, command=fn, font=_font(size, True),
            bg=DIM, fg=WHITE, state="disabled", disabledforeground=DIM_TEXT,
            activebackground=INK, activeforeground=WHITE, bd=0, highlightthickness=0,
            takefocus=False, padx=10, pady=6, relief="flat", cursor="hand2")
        self.buttons.append((action, button, color))
        return button

    def _choice(self, parent, values, width):
        combo = self.ttk.Combobox(parent, values=values, width=width, state="readonly",
                                  font=_font(15), justify="center")
        combo.current(0)
        return combo

    def _check(self, parent, text, variable):
        return self.tk.Checkbutton(parent, text=text, variable=variable, fg=INK, bg=WHITE,
            activebackground=WHITE, selectcolor=WHITE, font=_font(14, True),
            highlightthickness=0, bd=0, command=self._enable, padx=2)

    def _header(self):
        top = self.tk.Frame(self.root, bg=INK)
        top.pack(fill="x")
        self._text(top, "RM75    /    第一阶段残差采集", 18, WHITE, True).pack(side="left", padx=14)
        self.mode = self._text(top, size=15, color=WHITE, bold=True)
        self.mode.pack(side="left", padx=6, ipadx=10, ipady=4)
        self._button(top, "stop", "请求停止   Esc", RED, size=16).pack(side="right", padx=12, pady=6)
        self._text(top, "停止锁定本轮，不能停爪或代替急停", 13, "#bcd2de").pack(side="right")
        self.stage = self._text(top, size=18, color="#8ce9dc", bold=True)
        self.stage.pack(side="left", padx=14)

        bar = self._row(self.root)
        self._button(bar, "connect", "① 连接预览", MUTED).pack(side="left", padx=(12, 4), pady=7)
        self._button(bar, "mark", "② 开始记录 · 不运动").pack(side="left", padx=4)
        self.permit = self._check(bar, "现场防护已核实，本人看护", self.confirmed)
        self.permit.pack(side="left", padx=10)
        self._button(bar, "coarse", "③ 启动 SFT 粗接近 · 随模型开合", BLUE).pack(side="left", padx=4)
        self._button(bar, "manual", "④ 开始人工判断").pack(side="left", padx=4)
        self._button(bar, "finish", "结束并保存", MUTED).pack(side="right", padx=12)

    def _footer(self):
        bar = self._row(self.root, side="bottom")
        self._text(bar, "复位批次", 14, MUTED).pack(side="left", padx=(12, 7))
        self.batch_input = self.tk.Entry(bar, textvariable=self.batch, width=24, font=_font(14))
        self.batch_input.pack(side="left", ipady=3)
        self._text(bar, "本人事后补记", 14, MUTED).pack(side="left", padx=(22, 7))
        self.outcome = self._choice(bar, ("选择结果",) + OUTCOMES, 8)
        self.outcome.pack(side="left")
        self._button(bar, "label", "保存结果", MUTED, size=14).pack(side="left", padx=6, pady=6)
        self._button(bar, "undo", "撤销删除", MUTED, size=14).pack(side="right", padx=(3, 12))
        self._button(bar, "delete", "删除本条", RED, size=14).pack(side="right", padx=3)
        self._text(bar, "左上销钉朝右    /    首抓停稳后结束", 14, MUTED).pack(
            side="left", fill="x", expand=True)
        line = self.tk.Frame(self.root, bg=BG, height=52)
        line.pack(side="bottom", fill="x", padx=12)
        self.trial = self._text(line, size=13, color=MUTED, anchor="e")
        self.trial.place(relx=1, width=238, relheight=1, anchor="ne")
        self.note = self._text(line, size=14, anchor="w", justify="left")
        self.note.place(relwidth=1, width=-250, relheight=1)
        self.note.bind("<Configure>", lambda e: self.note.configure(wraplength=max(200, e.width - 4)))

    def _preview(self, body):
        left = self.tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        row = self._row(left, side="bottom", pady=(7, 0))
        self._button(row, "reference", "执行 SFT 参考短段\n前 6 点，仅动臂，保持开度", BLUE,
                     size=14).pack(side="right", padx=(3, 9), pady=6)
        self._button(row, "refresh", "刷新预测", MUTED, size=14).pack(side="right", padx=3)
        self.prediction = self._text(row, size=16, color=TEAL, bold=True, justify="left",
                                     anchor="w")
        self.prediction.pack(side="left", fill="both", expand=True, padx=12)
        self.prediction.bind("<Configure>", lambda e: self.prediction.configure(
            wraplength=max(150, e.width - 4)))
        grid = self.tk.Frame(left, bg=BG)
        grid.pack(fill="both", expand=True)
        grid.columnconfigure(0, weight=2, uniform="views")
        grid.columnconfigure(1, weight=1, uniform="views")
        for index in (0, 1):
            grid.rowconfigure(index, weight=1, uniform="rows")
        for name, title, r, c in (("hand", "腕部", 0, 0), ("left", "左侧", 0, 1),
                                   ("right", "右侧", 1, 1)):
            box = self.tk.Frame(grid, bg=DARK)
            box.grid(row=r, column=c, rowspan=1 if c else 2, sticky="nsew",
                     padx=(4*c, 0), pady=(4*r, 0))
            view = self.views[name] = self._text(box, "等待画面", 15, "#8da6b7")
            view.place(relwidth=1, relheight=1)
            self._text(box, title, 13, WHITE, True).place(x=6, y=6, width=52, height=22)

    def _manual(self, side):
        head = self._row(side, padx=13, pady=(10, 2))
        self._text(head, "夹爪坐标系（法兰参考）", 17, INK, True).pack(side="left")
        self._text(head, "单击一步", 13, MUTED).pack(side="right")
        row = self._row(side, padx=13, pady=4)
        self._text(row, "步进臂速", 14, MUTED).pack(side="left", padx=(0, 6))
        self.speed_input = self.tk.Entry(row, textvariable=self.speed, width=4, font=_font(15),
                                         justify="center")
        self.speed_input.pack(side="left", ipady=1)
        self.speed_input.bind("<KeyRelease>", self._speed_changed)
        self._text(row, "%", 14, MUTED).pack(side="left", padx=4)
        self.cap = self._text(row, color=MUTED)
        self.cap.pack(side="right", padx=(5, 0))
        self.speed_slider = self.tk.IntVar(self.root, 2)
        self.slider = self.tk.Scale(row, from_=1, to=100, orient="horizontal", variable=self.speed_slider,
            command=lambda n: self.speed.set(str(n)), showvalue=False,
            highlightthickness=0, bd=0, bg=WHITE, troughcolor="#cfe4e1",
            activebackground=TEAL, sliderlength=18, width=14)
        self.slider.pack(side="left", fill="x", expand=True)
        block = self._row(side, padx=10, pady=(6, 0), expand=True)
        block.pack_configure(fill="both")
        for row_index in range(1, 4):
            block.rowconfigure(row_index, weight=1, uniform="step")
        for col in range(4):
            block.columnconfigure(col, weight=1, uniform="buttons")
        for col, title, values, unit in ((0, "平移", STEPS, "mm"), (2, "姿态", ANGLES, "rad")):
            row = self.tk.Frame(block, bg=WHITE)
            row.grid(row=0, column=col, columnspan=2, pady=(0, 5))
            self._text(row, title, 14, INK, True).pack(side="left")
            combo = self._choice(row, values, 6)
            combo.pack(side="left", padx=5)
            self._text(row, unit, 13, MUTED).pack(side="left")
            if col == 0:
                self.mm = combo
            else:
                self.rad = combo
        for i, (name, axis, sign) in enumerate(DIRECTIONS):
            self._button(block, "translate", name, axis=axis, sign=sign).grid(
                row=i//2+1, column=i%2, sticky="nsew", padx=2, pady=2, ipady=2)
            axis = "XYZ"[i//2]
            self._button(block, "rotate", "R"+axis+(" −" if i%2 == 0 else " +"),
                         BLUE, axis=axis, sign=-1 if i%2 == 0 else 1).grid(
                row=i//2+1, column=i%2+2, sticky="nsew", padx=2, pady=2, ipady=2)
        self._text(block, "50 mm 仅作粗调，转腕时指尖会随法兰移动", 13, MUTED).grid(
            row=4, columnspan=4, pady=(5, 1))
        self.tk.Frame(side, height=1, bg=DIM).pack(fill="x", padx=13, pady=5)
        head = self._row(side, padx=13, pady=3)
        self._text(head, "夹爪开度", 16, INK, True).pack(side="left")
        self.opening = self._text(head, size=17, color=TEAL, bold=True)
        self.opening.pack(side="right")
        row = self._row(side, padx=13, pady=2)
        self._text(row, "目标", color=MUTED).pack(side="left")
        self.target_input = self.tk.Entry(row, textvariable=self.target, width=6,
                                          justify="center", font=_font(16))
        self.target_input.pack(side="left", padx=6, ipady=3)
        self._text(row, "1–1000 计数", 13, MUTED).pack(side="left")
        self._button(row, "grip", "执行目标开度").pack(side="right")
        row = self._row(side, padx=13, pady=(3, 8))
        self.grasp_check = self._check(row, "本次为抓取动作", self.grasp)
        self.grasp_check.pack(side="left")
        self._text(row, "到位容差 5 计数", 13, MUTED).pack(side="right")

    def _speed_changed(self, event=None):
        try:
            self.speed_slider.set(_integer(self.speed.get(), self.speed_limit, "臂速"))
        except ValueError:
            pass  # Allow edits. Submission validates the full field again.

    def _enable(self):
        view = self.shown
        if view is None:
            return
        allowed = view["allowed"]
        for name, button, color in self.buttons:
            enabled = _permitted(view, name, self.confirmed.get())
            state = "normal" if enabled else "disabled"
            if button["state"] != state:
                button.configure(state=state, bg=color if enabled else DIM)
        for widget, enabled in (
            (self.permit, not view["simulated"] and not view["busy"] and bool(MOTION & allowed)),
            (self.batch_input, "mark" in allowed or "connect" in allowed),
            (self.speed_input, bool(CORRECTIONS & allowed)),
            (self.slider, bool(CORRECTIONS & allowed)),
            (self.mm, "translate" in allowed), (self.rad, "rotate" in allowed),
            (self.target_input, "grip" in allowed), (self.grasp_check, "grip" in allowed),
            (self.outcome, "label" in allowed),
        ):
            active = "readonly" if widget in (self.mm, self.rad, self.outcome) else "normal"
            state = active if enabled else "disabled"
            if str(widget["state"]) != state:
                widget.configure(state=state)

    def _notice(self, text):
        self.note_until = monotonic() + 4
        self.note.configure(text=text, fg=RED)

    def submit(self, action, axis=None, sign=None):
        from tkinter import messagebox

        view = self.shown
        if view is None:
            return
        try:
            params = _parameters(view, action, self.confirmed.get(), batch=self.batch.get(),
                outcome=self.outcome.get(), speed=self.speed.get(), target=self.target.get(),
                grasp=self.grasp.get(), axis=axis, sign=sign,
                distance=self.mm.get(), angle=self.rad.get())
            if action == "connect" and not view["simulated"] and not messagebox.askokcancel(
                    "本人现场确认", _connection_notice(view["mode"]), default="cancel",
                    parent=self.root):
                return
            if action == "connect" and not view["simulated"]:
                params["authorized"] = True
            if action == "delete" and not messagebox.askyesno(
                    "删除本条", f"将本条 {view['trial']} 移入回收站？\n整条记录可撤销删除。",
                    default="no", parent=self.root):
                return
            self.controller.submit(action, **params)
            self.note_until = 0
            if action == "grip":
                self.grasp.set(False)
            if action in ("connect", "finish"):
                self.confirmed.set(False)
                self.grasp.set(False)
                self.target.set("")
                self.outcome.current(0)
            if action == "connect":
                self.mm.current(0)
                self.rad.current(0)
                self.speed.set(str(min(2, view["max_speed"])))
                self.speed_slider.set(int(self.speed.get()))
            if action == "mark":
                self.batch.set(params["reset_batch"])
        except Exception as exc:
            self._notice(str(exc))
            return
        self._refresh()

    def stop(self, event=None):
        try:
            # Never wait for a new image or stale UI flag to dispatch Esc.
            self.controller.submit("stop")
            self.note_until = 0
        except Exception as exc:
            self._notice(f"停止请求未确认，请核实现场。{exc}")
        finally:
            self.confirmed.set(False)
            self._enable()
        return "break"

    def close(self):
        try:
            view = self.controller.view()
            if "connect" in view["allowed"] and not view["busy"]:
                self.root.destroy()
            elif "stop" in view["allowed"] and (
                    view["busy"] or "manual" in view["allowed"] or "finish" not in view["allowed"]):
                self.controller.submit("stop")
                self.confirmed.set(False)
                self._notice("已请求停止，请先核实实际停稳，再结束保存。")
            elif "finish" in view["allowed"] and not view["busy"]:
                self.controller.submit("finish")
                self._notice("已请求结束，请等待收尾后再关闭窗口。")
            else:
                self._notice("正在收尾或等待现场核实，请暂时保留窗口。")
        except Exception as exc:
            self._notice(f"请先核实现场状态。{exc}")

    def _draw(self, frames):
        from PIL import Image, ImageTk

        for name, widget in self.views.items():
            frame = frames.get(name)
            if frame is None:
                if name in self.photos:
                    widget.configure(image="", text="暂无画面")
                    self.photos.pop(name)
                continue
            width, height = widget.winfo_width(), widget.winfo_height()
            if width < 2 or height < 2:
                continue
            h, w = frame.shape[:2]
            ratio = min(width/w, height/h)
            size = (max(1, int(w*ratio)), max(1, int(h*ratio)))
            image = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
            self.photos[name] = ImageTk.PhotoImage(image, master=self.root)
            widget.configure(image=self.photos[name], text="")

    def render(self, view):
        self._draw(view["frames"])
        allowed = view["allowed"]
        if "connect" in allowed and self.shown and "connect" not in self.shown["allowed"]:
            self.confirmed.set(False)
            self.batch.set(_batch())
        self.shown = view
        self._enable()
        limit = view["max_speed"]
        if self.speed_limit != limit:
            self.speed_limit = limit
            self.cap.configure(text=f"上限 {limit}%")
            self.speed.set(str(min(limit, 2)))
            self.slider.configure(to=limit)
            self._speed_changed()
        self.mode.configure(text=view["mode"], bg=TEAL if view["simulated"] else "#973820")
        self.stage.configure(text=view["stage"])
        self.trial.configure(text=view["trial"] or "标记前仅预览")
        self.opening.configure(text="实测  " + ("—" if view["opening"] is None else str(view["opening"])))
        self.prediction.configure(text=view["prediction"] or "等待 SFT 预测")
        if view["error"] or monotonic() >= self.note_until:
            self.note.configure(text=view["note"], fg=RED if view["error"] else INK)

    def _refresh(self):
        try:
            self.render(self.controller.view())
            self.controller.rendered()
        except Exception as exc:
            self.shown = None
            self.confirmed.set(False)
            for name, button, _ in self.buttons:
                if name == "stop":
                    button.configure(state="normal", bg=RED)
                else:
                    button.configure(state="disabled", bg=DIM)
            for widget in self.views.values():
                widget.configure(image="", text="预览异常")
            self.photos.clear()
            self._notice(f"预览异常，请核对现场。{exc}")

    def tick(self):
        self._refresh()
        self.root.after(80, self.tick)
