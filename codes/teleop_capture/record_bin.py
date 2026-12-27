"""Move one finished capture, including its videos and review, without copying data."""
import json
import os
import re
from pathlib import Path

TRIAL = re.compile(r"[0-9]{8}_[0-9]{6}_[a-f0-9]{8}")
FINAL = {"saved", "review_needed", "preview_only", "incomplete"}


class RecordBin:
    def __init__(self, raw):
        self.raw = Path(raw).absolute()
        self.trash = self.raw.with_name("trash")
        if self.raw.name != "raw":
            raise ValueError("记录目录应为当日的 raw 文件夹")

    def _check_dir(self, path):
        if path.is_symlink() or path.resolve() != self.raw.parent.resolve() / path.name:
            raise ValueError("记录目录指向其他位置，操作已取消")

    def details(self, folder, *, deleted=False):
        base = self.trash if deleted else self.raw
        self._check_dir(base)
        if folder.parent != base or not TRIAL.fullmatch(folder.name):
            raise ValueError("不是所选日期的独立遥操作记录")
        meta = folder / "record.json"
        if (folder.is_symlink() or folder.resolve() != base.resolve() / folder.name
                or meta.is_symlink() or not meta.is_file()):
            raise ValueError("记录已移动或不完整，请查看记录目录")
        data = json.loads(meta.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("format") != "teleop_raw_v1"
                or data.get("trial_id") != folder.name or data.get("source") != "independent_teleoperation"
                or not isinstance(data.get("opened_at"), str) or not isinstance(data.get("kind"), str)):
            raise ValueError("记录编号或来源不一致，操作已取消")
        if data.get("status") not in FINAL or data.get("end_s") is None:
            raise ValueError("记录尚未保存完毕")
        feedback = data.get("feedback", {})
        receiver = feedback.get("receiver", {}) if isinstance(feedback, dict) else None
        if not isinstance(receiver, dict) or receiver.get("joined") is False:
            raise ValueError("接收进程未确认退出，请保留记录")
        return data

    def _latest(self, base):
        self._check_dir(base)
        if not base.is_dir():
            return None
        paths = [p for p in base.iterdir() if TRIAL.fullmatch(p.name)]
        if not paths:
            return None
        second = max(p.name[:15] for p in paths)
        recent = [p for p in paths if p.name[:15] == second]
        if len(recent) == 1:
            return recent[0]
        # The random suffix is not a timestamp. Disambiguate quick retries.
        return max(recent, key=lambda p: self.details(p, deleted=base == self.trash)["opened_at"])

    def previous(self):
        # A restart after discarding must not silently target an earlier capture.
        raw = self._latest(self.raw)
        deleted = self._latest(self.trash)
        if not raw or deleted and raw.name[:15] < deleted.name[:15]:
            return None
        record = self.details(raw)
        if deleted and raw.name[:15] == deleted.name[:15]:
            if record["opened_at"] <= self.details(deleted, deleted=True)["opened_at"]:
                return None
        return raw

    def last_deleted(self):
        return self._latest(self.trash)

    def _move(self, folder, *, restore):
        self.details(folder, deleted=restore)
        base = self.raw if restore else self.trash
        self._check_dir(base)
        base.mkdir(exist_ok=True)
        target = base / folder.name
        if os.path.lexists(target):
            raise FileExistsError(f"已有同名记录，未覆盖 {folder.name}")
        # Both locations are on the same filesystem. No copy or recursive removal.
        return folder.rename(target)

    def discard(self, folder):
        return self._move(folder, restore=False)

    def restore(self, folder):
        return self._move(folder, restore=True)
