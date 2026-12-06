import re

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit

from stem_separator.gui.hardware import HardwareButton
from stem_separator.gui.surfaces import HardwarePanel
from stem_separator.gui.theme import SPACE, technical_font


def clip_time(frames: int, rate: int) -> str:
    milliseconds = (frames * 1000 + rate // 2) // rate
    minutes, remaining = divmod(milliseconds, 60_000)
    seconds, fraction = divmod(remaining, 1000)
    return f"{minutes}:{seconds:02d}.{fraction:03d}"


def clip_frame(text: str, current: int, rate: int, limit: int) -> int | None:
    text = text.strip()
    if text == clip_time(current, rate):
        return current
    if text == clip_time(limit, rate):
        return limit
    match = re.fullmatch(r"(?:(\d{1,8}):([0-5]\d)|(\d{1,10}))(?:\.(\d{1,3}))?", text, re.ASCII)
    if match is None:
        return None
    minutes, seconds, total_seconds, fraction = match.groups()
    milliseconds = (int(minutes or 0) * 60 + int(seconds or total_seconds)) * 1000
    milliseconds += int((fraction or "").ljust(3, "0"))
    frame = (milliseconds * rate + 500) // 1000
    return frame if frame <= limit else None


class ClipEditor(HardwarePanel):
    times_edited = Signal()

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2 * SPACE, SPACE, 2 * SPACE, SPACE)
        layout.setSpacing(SPACE)
        self.track = QLabel()
        self.track.setMinimumWidth(65)
        layout.addWidget(self.track)
        self.start = self._time_input(layout, "起点")
        self.end = self._time_input(layout, "终点")
        self.duration = QLabel()
        self.duration.setFont(technical_font(13))
        layout.addWidget(self.duration, 1)
        self.preview = HardwareButton("试听片段", width=82)
        self.save = HardwareButton("保存片段", primary=True, width=82)
        self.dismiss = HardwareButton("关闭", width=51)
        for key in (self.preview, self.save, self.dismiss):
            layout.addWidget(key)
        self.hide()

    def _time_input(self, layout: QHBoxLayout, name: str) -> QLineEdit:
        field = QLineEdit(accessibleName=f"截取{name}", placeholderText="0:00.000")
        field.setFont(technical_font(13))
        field.setMinimumWidth(field.fontMetrics().horizontalAdvance("999:59.999") + 16)
        field.setMaximumWidth(126)
        field.textEdited.connect(lambda _text: self.times_edited.emit())
        label = QLabel(name)
        label.setBuddy(field)
        layout.addWidget(label)
        layout.addWidget(field)
        return field

    def show_range(self, track: str, start: int, end: int, rate: int) -> None:
        self.track.setText(track)
        self.start.setText(clip_time(start, rate))
        self.end.setText(clip_time(end, rate))
        self.update_duration(end - start, rate)
        self.show()

    def update_duration(self, frames: int | None, rate: int) -> None:
        valid = frames is not None
        self.duration.setText(f"时长 {clip_time(frames, rate)}" if valid else "时间无效")
        self.duration.setToolTip("片段时长" if valid else "请输入歌曲范围内的时间，终点须晚于起点。")
        self.preview.setEnabled(valid)
        self.save.setEnabled(valid)
