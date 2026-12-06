"""Four stems first, then the dominant instruments from what is left.

1. A four-stem model separates vocals, drums, bass and other.
2. Weak drum and bass stems without support are pooled back into "other". In solo piano or
   orchestral music they are often bleed from the main instrument.
3. Mega 53 tries the common heads (plus classifier candidates) on that pool.
4. Each extracted head gets a confidence from its energy, how much more YAMNet recognises the
   instrument after extraction, and whether another head is taking the same sound. Up to three
   heads with high confidence get their own track; the rest stay in "other". The tracks always
   sum to the input mix.
"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from stem_separator.application import dominant
from stem_separator.application.instruments import FOUR_STEM_TARGETS, LABELS
from stem_separator.application.types import Device, Progress, ProgressCallback, Quality
from stem_separator.backends.base import Audio, InferenceResult, ModelSpec, SeparationBackend

# Same limits the results view uses to fold weak broad stems.
POOL_LIMITS = {"drums": .025, "bass": .025}


class CascadeBackend:
    def __init__(self, base: SeparationBackend, root: Path, quality: Quality, hints: tuple[str, ...] = (), *,
                 extractor_factory=None, scanner_factory=None, passt_factory=None) -> None:
        self.base = base
        self.root = root
        self.quality = quality
        self.hints = hints
        self.spec = base.spec
        self.report = dominant.CascadeReport()
        self.notice = ""
        self._extractor_factory = extractor_factory or self._mega53
        self._scanner_factory = scanner_factory or (
            lambda rate, progress: dominant.yamnet_scanner(root, rate, progress, "正在分析「其他」轨中的乐器…"))
        self._passt_factory = passt_factory or (
            lambda rate, progress: dominant.passt_runner(root, rate, quality, progress, lambda: None))

    def load(self) -> None:
        self.base.load()

    def unload(self) -> None:
        self.base.unload()

    def _mega53(self, targets: tuple[str, ...]):
        from stem_separator.backends.mega53 import Mega53Backend
        from stem_separator.storage.model_cache import model_assets

        assets = model_assets(self.root, True)
        if not all(asset.path.is_file() for asset in assets):
            return None
        return Mega53Backend(*assets, targets, quality=self.quality)

    def separate(self, audio: Audio, device: Device, progress: ProgressCallback) -> InferenceResult:
        started = perf_counter()
        try:
            first = self.base.separate(audio, device, progress)
        finally:
            self.base.unload()
        rate = self.base.spec.sample_rate
        stems = dict(first.stems)
        report = self.report = dominant.CascadeReport()
        report.elapsed["four_stem"] = perf_counter() - started

        # Decide which broad stems keep their own track. Drums and bass need enough energy.
        # The vocal track needs a voice: in instrumental music the vocal estimate is a lead
        # instrument or bleed, and it belongs with "other". Low confidence goes to "other".
        scan = self._scanner_factory(rate, progress)
        mix_energy = float(np.einsum('ij,ij->', audio, audio, dtype=np.float64)) or 1.
        supported = {FOUR_STEM_TARGETS.get(name, name) for name in self.hints}
        pooled = []
        for name in ("vocals", "drums", "bass"):
            if name not in stems:
                continue
            ratio = (float(np.einsum('ij,ij->', stems[name], stems[name], dtype=np.float64)) / mix_energy) ** .5
            if name == "vocals":
                voice = None
                if ratio > 0 and scan is not None:
                    try:
                        voice = dominant.voice_presence(scan(stems[name]))
                    except (ImportError, OSError, RuntimeError, ValueError):
                        voice = None
                report.broad[name] = {"level": round(ratio, 4), "voice": voice}
                # Without a working classifier keep the track, as before the cascade existed.
                if voice is not None and not dominant.keeps_voice(voice, ratio) and name not in supported:
                    pooled.append(name)
            else:
                report.broad[name] = {"level": round(ratio, 4)}
                if name not in supported and ratio < POOL_LIMITS[name]:
                    pooled.append(name)
        pool = stems.pop("other").copy()
        for name in pooled:
            pool += stems.pop(name)
        report.pooled = tuple(pooled)

        step = perf_counter()
        progress(Progress("analysis", "正在分析「其他」轨中的主导乐器…"))
        before = None
        passt = self._passt_factory(rate, progress)
        try:
            candidates, before, _ = dominant.analyze(pool, rate, self.root, self.quality, progress,
                                                                lambda: None, self.hints, scan=scan, passt=passt)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            candidates = []
            self.notice = f"「其他」轨的乐器分析不可用：{error}"
        report.candidates = candidates
        report.targets = dominant.plan_heads(candidates)
        report.elapsed["analysis"] = perf_counter() - step

        extracted: dict[str, Audio] = {}
        devices = [first.device]
        allocated = [first.cuda_peak_allocated_bytes]
        reserved = [first.cuda_peak_reserved_bytes]
        extractor = self._extractor_factory(report.targets)
        if extractor is not None and before is not None:
            step = perf_counter()
            progress(Progress("load", "正在加载细分乐器模型，逐一尝试常见乐器…", model=extractor.spec.name))
            extractor.load()
            try:
                source = dominant.resample(pool, rate, extractor.spec.sample_rate)
                second = extractor.separate(source, device, progress)
            finally:
                extractor.unload()
            devices.append(second.device)
            allocated.append(second.cuda_peak_allocated_bytes)
            reserved.append(second.cuda_peak_reserved_bytes)
            report.elapsed["extract"] = perf_counter() - step
            step = perf_counter()
            progress(Progress("postprocess", "正在为提取出的乐器计算置信度…"))
            estimates = {name: fit_length(dominant.resample(second.stems[name], extractor.spec.sample_rate, rate),
                                          pool.shape[-1]) for name in report.targets}
            report.verdicts = dominant.judge(estimates, pool, scan, before)
            extracted = {item.id: estimates[item.id] for item in sorted(
                (item for item in report.verdicts if item.accepted), key=lambda item: item.confidence, reverse=True)}
            report.elapsed["verify"] = perf_counter() - step
        elif extractor is None:
            self.notice = "缺少 Mega 53 细分乐器模型，未提取细分乐器。"

        other = pool
        for estimate in extracted.values():
            other = other - estimate
        stems.update(extracted)
        stems["other"] = other.astype(np.float32)
        order = [name for name in ("vocals", "drums", "bass") if name in stems] + list(extracted) + ["other"]
        stems = {name: stems[name] for name in order}
        name = self.base.spec.name + (" + Mega 53" if extracted else "")
        self.spec = ModelSpec(name, rate, self.base.spec.channels, tuple(order))
        self.notice = (self.notice + self._summary()).strip()
        return replace(first, stems=stems, elapsed_seconds=perf_counter() - started,
                       device=" / ".join(dict.fromkeys(devices)),
                       cuda_peak_allocated_bytes=max((v for v in allocated if v), default=None),
                       cuda_peak_reserved_bytes=max((v for v in reserved if v), default=None))

    def _summary(self) -> str:
        report = self.report
        parts = []
        if report.pooled:
            parts.append("置信度较低的" + "、".join(LABELS.get(name, name) for name in report.pooled) + "估计已并入「其他」。")
        accepted = sorted((item for item in report.verdicts if item.accepted), key=lambda item: item.confidence,
                          reverse=True)
        if accepted:
            parts.append("已从「其他」中提取：" + "、".join(
                f"{LABELS[item.id]}（置信度 {item.confidence:.0%}）" for item in accepted) + "。")
        # Only heads that carried real energy are worth mentioning.
        doubtful = [item for item in report.verdicts if not item.accepted and item.share >= dominant.PROBE_MIN_SHARE]
        if doubtful:
            parts.append("置信度不够、留在「其他」：" + "、".join(
                f"{LABELS[item.id]}（{item.reason}）" for item in doubtful) + "。")
        if not accepted:
            parts.append("「其他」轨中没有置信度足够高的单件乐器。")
        return "".join(parts)

    def analysis(self) -> dict:
        report = self.report
        return {
            "pooled": list(report.pooled),
            "broad": report.broad,
            "candidates": [{"id": item.id, "presence": round(item.presence, 4), "strength": round(item.strength, 4),
                            "sources": list(item.sources)} for item in report.candidates],
            "targets": list(report.targets),
            "verdicts": [{"id": item.id, "accepted": item.accepted, "share": round(item.share, 4),
                          "level_before": item.level_before, "level_after": item.level_after,
                          "confidence": round(item.confidence, 3), "correlation": round(item.correlation, 3),
                          "partner": item.partner, "reason": item.reason} for item in report.verdicts],
            "elapsed_seconds": {key: round(value, 3) for key, value in report.elapsed.items()},
        }


def fit_length(audio: Audio, frames: int) -> Audio:
    if audio.shape[-1] >= frames:
        return audio[..., :frames]
    return np.pad(audio, ((0, 0), (0, frames - audio.shape[-1])))


class Resampled:
    """Run a backend at its own rate on audio that stays at `rate` on both ends."""

    def __init__(self, base: SeparationBackend, rate: int) -> None:
        self.base = base
        self.spec = replace(base.spec, sample_rate=rate)

    @property
    def notice(self) -> str:
        return getattr(self.base, "notice", "")

    def load(self) -> None:
        self.base.load()

    def unload(self) -> None:
        self.base.unload()

    def separate(self, audio: Audio, device: Device, progress: ProgressCallback) -> InferenceResult:
        rate, inner = self.spec.sample_rate, self.base.spec.sample_rate
        result = self.base.separate(dominant.resample(audio, rate, inner), device, progress)
        stems = {name: fit_length(dominant.resample(stem, inner, rate), audio.shape[-1]).astype(np.float32)
                 for name, stem in result.stems.items()}
        return replace(result, stems=stems)
