"""Reversible per-day storage for finished manual-button sessions only."""
from datetime import datetime
import json
import math
from pathlib import Path

try:
    from teleop_capture.record_bin import FINAL, TRIAL, RecordBin
except ModuleNotFoundError:
    from record_bin import FINAL, TRIAL, RecordBin


class JogBin(RecordBin):
    """Use the original sibling trash and non-overwriting directory moves."""

    def __init__(self, raw, *, simulated=False):
        super().__init__(raw)
        if type(simulated) is not bool:
            raise ValueError("模拟标记必须为布尔值")
        self.simulated = simulated
        self.source = "synthetic_test" if simulated else "operator_buttons"
        self._check_dir(self.raw)

    def _check_dir(self, path):
        super()._check_dir(path)
        if self.simulated and any(s.casefold()=="bench" for p in (path,path.resolve()) for s in p.parts):
            raise ValueError("模拟回收站不得位于现场目录")

    def _read(self, folder, deleted):
        base = self.trash if deleted else self.raw
        self._check_dir(base)
        meta = folder/"record.json"
        if (folder.parent != base or not TRIAL.fullmatch(folder.name)
                or folder.is_symlink() or folder.resolve() != base.resolve()/folder.name
                or meta.is_symlink() or not meta.is_file()):
            raise ValueError("记录已移动、不完整或不属于当前日期")
        data = json.loads(meta.read_text(encoding="utf-8-sig"))
        if not isinstance(data,dict) or data.get("trial_id")!=folder.name:
            raise ValueError("记录编号不一致，操作已取消")
        return data

    def _belongs(self, data):
        return (data.get("capture_schema")=="rm75_jog_rgbd_v1" and
                data.get("source")==self.source and data.get("synthetic") is self.simulated)

    @staticmethod
    def _opened(data):
        stamp = data.get("opened_at")
        if not isinstance(stamp,str):
            raise ValueError("记录缺少开始时间")
        dt = datetime.fromisoformat(stamp)
        if dt.tzinfo is None:
            raise ValueError("记录开始时间缺少时区")
        return dt

    def details(self, folder, deleted=False):
        data = self._read(Path(folder),deleted)
        if (not self._belongs(data) or data.get("format")!="teleop_raw_v1"
                or not isinstance(data.get("kind"),str) or data.get("command_log") is not True):
            raise ValueError("不是当前窗口的按钮记录")
        self._opened(data)
        end = data.get("end_s")
        if (data.get("status") not in FINAL or type(end) not in (int,float)
                or not math.isfinite(end) or end < 0):
            raise ValueError("记录尚未保存完毕")
        feedback = data.get("feedback")
        receiver = feedback.get("receiver") if isinstance(feedback,dict) else None
        if not isinstance(receiver,dict) or receiver.get("joined") is not True:
            raise ValueError("接收进程未确认退出，请保留记录")
        return data

    def _newest(self, *bases):
        # Consider active and discarded button sessions before checking finality.
        # Never fall back to an older record when the newest one is unavailable.
        candidates = []
        for base in bases:
            self._check_dir(base)
            if not base.is_dir():
                continue
            for path in base.iterdir():
                if not TRIAL.fullmatch(path.name):
                    continue
                data = self._read(path,base==self.trash)
                if self._belongs(data):
                    candidates.append((self._opened(data),path,data))
        if not candidates:
            return None
        candidates.sort(key=lambda item:item[0],reverse=True)
        if len(candidates)>1 and candidates[0][0]==candidates[1][0]:
            raise ValueError("最新按钮记录时间重合，请核对目录")
        _,path,data = candidates[0]
        if path.parent!=bases[0] or data.get("status") not in FINAL:
            return None
        self.details(path,deleted=path.parent==self.trash)
        return path

    def previous(self):
        return self._newest(self.raw,self.trash)

    def last_deleted(self):
        return self._newest(self.trash)
