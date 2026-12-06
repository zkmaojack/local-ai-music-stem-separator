from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from stem_separator.application.types import SeparationError
from stem_separator.backends.base import Audio, ModelSpec

MAX_PCM_24 = 1.0 - 2.0**-23


def check_destination(destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise SeparationError(f"Output already exists: {destination}. Choose another output directory.")


@contextmanager
def _stage_export(destination: Path, *, file: bool = False) -> Iterator[Path]:
    check_destination(destination)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".stems-", dir=destination.parent) as temp:
            staging = Path(temp) / (destination.name if file else "stems")
            if not file:
                staging.mkdir()
            yield staging
            if file and os.name != "nt":
                os.link(staging, destination)
            else:
                staging.rename(destination)
    except InterruptedError:
        raise
    except (OSError, sf.SoundFileError) as error:
        raise SeparationError(f"Could not export to {destination}: {error}") from error


def copy_stems(destination: Path, selected: list[Path], *,
               progress: Callable[[int, int], None] | None = None,
               check_cancel: Callable[[], None] | None = None) -> Path:
    total = sum(path.stat().st_size for path in selected)
    done = 0
    last_percent = 0
    with _stage_export(destination) as staging:
        if progress is not None:
            progress(0, total)
        for path in selected:
            with path.open("rb") as source, (staging / path.name).open("wb") as output:
                while True:
                    if check_cancel is not None:
                        check_cancel()
                    block = source.read(4 * 1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    done += len(block)
                    percent = done * 100 // max(1, total)
                    if progress is not None and percent != last_percent:
                        progress(done, total)
                        last_percent = percent
        if check_cancel is not None:
            check_cancel()
    return destination


def copy_stem_clip(source: Path, destination: Path, start: int, end: int, *,
                   progress: Callable[[int, int], None] | None = None,
                   check_cancel: Callable[[], None] | None = None) -> Path:
    """Write the half-open range [start, end) without re-quantizing 24-bit samples."""
    with _stage_export(destination, file=True) as staging, sf.SoundFile(source) as audio:
        if audio.subtype != "PCM_24" or not 0 <= start < end <= audio.frames:
            raise SeparationError("选区超出音轨范围，或音轨格式不受支持。")
        audio.seek(start)
        total = end - start
        written = last_percent = 0
        if progress is not None:
            progress(0, total)
        with sf.SoundFile(staging, "w", audio.samplerate, audio.channels, subtype="PCM_24", format="WAV") as output:
            while written < total:
                if check_cancel is not None:
                    check_cancel()
                frames = min(65_536, total - written)
                block = audio.read(frames, dtype="int32", always_2d=True)
                if len(block) != frames:
                    raise SeparationError("读取音轨片段时提前到达文件末尾。")
                output.write(block)
                written += frames
                percent = written * 100 // total
                if progress is not None and percent != last_percent:
                    progress(written, total)
                    last_percent = percent
        if check_cancel is not None:
            check_cancel()
    return destination


def export_stems(
    destination: Path, stems: dict[str, Audio], spec: ModelSpec, frames: int,
    *, check_cancel: Callable[[], None] | None = None,
) -> tuple[dict[str, Path], float]:
    check_destination(destination)
    if set(stems) != set(spec.stems):
        raise SeparationError("The model returned an unexpected set of stems.")
    peak = 0.0
    for name, samples in stems.items():
        if check_cancel is not None:
            check_cancel()
        if samples.shape != (spec.channels, frames) or not np.isfinite(samples).all():
            raise SeparationError(f"The {name} stem has an invalid shape or non-finite samples.")
        peak = max(peak, float(samples.max()), -float(samples.min()))
    gain = min(1.0, MAX_PCM_24 / peak) if peak else 1.0

    with _stage_export(destination) as staging:
        for name in spec.stems:
            if check_cancel is not None:
                check_cancel()
            samples = stems[name] if gain == 1.0 else stems[name] * gain
            sf.write(staging / f"{name}.wav", samples.T, spec.sample_rate, subtype="PCM_24")
        if check_cancel is not None:
            check_cancel()
    return {name: destination / f"{name}.wav" for name in spec.stems}, gain
