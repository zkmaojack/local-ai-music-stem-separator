"""Find the instruments that dominate a separated stem and verify extracted tracks.

The four-stem models already isolate vocals, drums and bass well. What is left in
"other" no longer hides piano, guitar, strings or brass under the vocal and drum
kit, so the instrument classifiers are run on that stem instead of the full mix.
All thresholds here are starting points for calibration with tools/benchmark_cascade.py.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from stem_separator.application.instruments import GROUPS, HEAD_IDS, LABELS
from stem_separator.application.recognition import TAG_CLASSES
from stem_separator.application.types import ProgressCallback, Quality

# Mega 53 heads that the cascade may extract from "other". Vocals, the drum kit and bass
# already have their own tracks from the four-stem model.
EXTRACTABLE = (
    "piano", "digital-piano", "organ", "synth", "harpsichord", "keys",
    "guitar", "acoustic-guitar", "electric-guitar", "banjo", "mandolin", "ukulele", "sitar",
    "bowed_strings", "violin", "viola", "cello", "harp",
    "brass", "trumpet", "trombone", "french-horn", "tuba",
    "woodwind", "flute", "clarinet", "oboe", "bassoon", "saxophone",
    "accordion", "harmonica", "marimba", "glockenspiel", "bells",
)
# Families collapse to one broad head when several members are present. A section of
# violins and cellos is easier to keep together than to split by register.
FAMILIES = {
    "bowed_strings": ("violin", "viola", "cello", "double-bass", "strings"),
    "brass": ("trumpet", "trombone", "french-horn", "tuba"),
    "woodwind": ("flute", "clarinet", "oboe", "bassoon"),
    "keys": ("piano", "digital-piano", "organ", "synth", "harpsichord"),
    "guitar": ("acoustic-guitar", "electric-guitar"),
}
PASST_TO_HEAD = {
    "accordion": "accordion", "banjo": "banjo", "cello": "cello", "clarinet": "clarinet", "flute": "flute",
    "guitar": "guitar", "mallet-percussion": "marimba", "mandolin": "mandolin", "organ": "organ",
    "piano": "piano", "saxophone": "saxophone", "synth": "synth", "trombone": "trombone",
    "trumpet": "trumpet", "ukulele": "ukulele", "violin": "violin",
}
YAMNET_TO_HEAD = {"strings": "bowed_strings"}
# PaSST names these on almost every "other" stem of the BabySlakh calibration songs, including
# ones without them. Without a full-mix hint they also need some YAMNet support.
PASST_BIASED = {"synth", "violin"}
# Labels a classifier reports that map to a head in the four-stem output.
BROAD = {"vocal", "lead-vocal", "back-vocal", "drums", "kick", "snare", "hh", "toms", "percussion", "bass"}

MAX_TARGETS = 3
# Common heads that are always tried on "other". Mega 53 is used as the detector here: each
# head is extracted and then judged, which found three times as many real instruments as the
# classifiers on the BabySlakh held-out songs.
PROBES = ("piano", "guitar", "synth", "organ", "bowed_strings", "brass", "woodwind")
MAX_HEADS = 8
# Thresholds fitted on the 8 BabySlakh calibration songs (tools/probe_heads.py) and checked on
# the 12 held-out songs: 12 of 15 accepted heads were real, against 4 of 4 for the classifier route
# but with three times the recall.
PROBE_MIN_SHARE = .06      # Energy of the extracted head relative to "other".
MIN_AFTER = .035           # YAMNet mean score of the head's classes on the extracted track.
MIN_GAIN = .03             # How much that score must rise compared with "other".
STRONG_BEFORE = .10        # A class already this clear in "other" only has to hold its score:
HOLD = .9                  # after extraction it may keep this fraction of it. A solo piano is
                           # already the whole "other" track, so its score cannot rise.
MAX_CORRELATION = .5       # Two heads this correlated are taking the same sound.
# YAMNet barely scores synthesizers, so a head that takes most of "other" on its own counts by
# its share, as long as the classifier does not hear less of it after extraction.
DOMINANT_SHARE = .45         # .40-.45 found one more real guitar on BabySlakh; .36 took a false head.
MIN_CONFIDENCE = .3
YAMNET_PRESENCE = .25      # Share of active windows above the per-class YAMNet floor.
PASST_PRESENCE = .25       # Share of 10 s PaSST windows above PASST_FLOOR.
PASST_FLOOR = .40
HINT_PRESENCE = .10        # A full-mix candidate needs less support on the stem.
CROSS_PRESENCE = .10       # YAMNet support a biased PaSST label needs without a hint.
# The vocal track is kept when YAMNet hears a voice in enough windows of it. On 21
# instrumental songs the share was exactly 0; on 4 songs with singing it was .10 to .36.
VOICE_PRESENCE = .05
LOUD_VOCALS = .2           # A vocal stem this loud (RMS relative to the mix) only needs some voice.
# YAMNet speech, singing, choir, yodeling, chant, mantra, child singing, synthetic singing, rap.
VOICE_CLASSES = (0, 24, 25, 27, 28, 29, 30, 31, 32)
VOICE_FLOOR = .25


@dataclass
class Candidate:
    id: str
    presence: float
    strength: float
    sources: tuple[str, ...] = ()

    @property
    def rank(self) -> float:
        return self.presence + .5 * self.strength


@dataclass
class Verdict:
    id: str
    accepted: bool
    share: float
    level_before: float | None
    level_after: float | None
    reason: str = ""
    confidence: float = 0.
    correlation: float = 0.
    partner: str = ""


@dataclass
class CascadeReport:
    candidates: list[Candidate] = field(default_factory=list)
    targets: tuple[str, ...] = ()
    verdicts: list[Verdict] = field(default_factory=list)
    pooled: tuple[str, ...] = ()
    broad: dict[str, dict] = field(default_factory=dict)
    elapsed: dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.verdicts if item.accepted)


def resample(audio: NDArray[np.float32], source: int, target: int) -> NDArray[np.float32]:
    if source == target:
        return audio
    from scipy.signal import resample_poly

    factor = gcd(source, target)
    return resample_poly(audio, target // factor, source // factor, axis=-1).astype(np.float32)


def mono(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    return audio.mean(axis=0) if audio.ndim == 2 else audio


def yamnet_indices(head: str) -> tuple[int, ...]:
    """YAMNet classes that support a Mega 53 head, including its family members."""
    names = {head} | set(GROUPS.get(head, ())) | set(FAMILIES.get(head, ()))
    if head == "bowed_strings":
        names.add("strings")
    return tuple(sorted({index for name in names if name in TAG_CLASSES for index in TAG_CLASSES[name][0]}))


def yamnet_floor(head: str) -> float:
    names = {head} | set(FAMILIES.get(head, ()))
    floors = [TAG_CLASSES[name][1] for name in names if name in TAG_CLASSES]
    return min(floors) * .75 if floors else .3


def yamnet_presence(values: NDArray[np.float32], head: str) -> tuple[float, float]:
    indices = yamnet_indices(head)
    if not len(values) or not indices:
        return 0., 0.
    scores = values[:, indices].max(axis=1)
    return float(np.mean(scores >= yamnet_floor(head))), float(np.percentile(scores, 90))


def yamnet_level(values: NDArray[np.float32], head: str) -> float:
    """Mean of the strongest supporting class score per window. Continuous, so a weak
    candidate found by another classifier is still compared before and after extraction."""
    indices = yamnet_indices(head)
    if not len(values) or not indices:
        return 0.
    return float(values[:, indices].max(axis=1).mean())


def keeps_voice(voice: float, level: float) -> bool:
    """Whether the vocal estimate carries a real voice and deserves its own track."""
    return voice >= VOICE_PRESENCE or (voice > 0 and level >= LOUD_VOCALS)


def voice_presence(values: NDArray[np.float32]) -> float:
    """Share of windows in which YAMNet hears a human voice."""
    if not len(values):
        return 0.
    return float(np.mean(values[:, VOICE_CLASSES].max(axis=1) >= VOICE_FLOOR))


def collect_candidates(yamnet: NDArray[np.float32] | None, passt: list | None,
                       hints: tuple[str, ...] = ()) -> list[Candidate]:
    hints = tuple(YAMNET_TO_HEAD.get(name, name) for name in hints)

    def hinted(head: str) -> bool:
        return head in hints or any(hint in FAMILIES.get(head, ()) for hint in hints)

    yamnet_rows: dict[str, tuple[float, float]] = {}
    if yamnet is not None and len(yamnet):
        for label in TAG_CLASSES:
            if label in BROAD:
                continue
            head = YAMNET_TO_HEAD.get(label, label)
            if head in EXTRACTABLE or head in FAMILIES:
                yamnet_rows[head] = yamnet_presence(yamnet, head if head in FAMILIES else label)
    passt_rows: dict[str, tuple[float, float]] = {}
    if passt:
        from stem_separator.backends.passt_openmic import CLASSES

        scores = np.asarray([row[2] for row in passt], dtype=np.float32)
        for index, label in enumerate(CLASSES):
            head = PASST_TO_HEAD.get(label)
            if head is not None:
                column = scores[:, index]
                passt_rows[head] = (float(np.mean(column >= PASST_FLOOR)), float(column.max()))

    found: list[Candidate] = []
    for head in dict.fromkeys((*yamnet_rows, *passt_rows)):
        sources, presence, strength = [], 0., 0.
        y_presence, y_strength = yamnet_rows.get(head, (0., 0.))
        p_presence, p_strength = passt_rows.get(head, (0., 0.))
        if y_presence >= (HINT_PRESENCE if hinted(head) else YAMNET_PRESENCE):
            sources.append("YAMNet")
            presence, strength = max(presence, y_presence), max(strength, y_strength)
        if p_presence >= (HINT_PRESENCE if hinted(head) else PASST_PRESENCE):
            if head in PASST_BIASED and not hinted(head) and y_presence < CROSS_PRESENCE and not sources:
                continue
            sources.append("PaSST")
            presence, strength = max(presence, p_presence), max(strength, p_strength)
        if sources:
            found.append(Candidate(head, presence, strength, tuple(sources)))
    return sorted(found, key=lambda item: item.rank, reverse=True)


def members_of(head: str) -> set[str]:
    return set(GROUPS.get(head, ())) | set(FAMILIES.get(head, ()))


def choose_targets(candidates: list[Candidate], limit: int = MAX_TARGETS) -> tuple[str, ...]:
    """Pick up to `limit` non-overlapping Mega 53 heads, preferring a family for orchestral sections."""
    by_id = {item.id: item for item in candidates}
    chosen: list[str] = []
    for item in candidates:
        head = item.id
        section = next((name for name in ("bowed_strings", "brass", "woodwind") if head in FAMILIES[name]), None)
        if section and (section in by_id or sum(name in by_id for name in FAMILIES[section]) >= 2):
            head = section
        elif head in ("keys", "guitar"):
            # A specific keyboard or guitar is usually the better-trained head.
            specific = [name for name in FAMILIES[head] if name in by_id]
            if specific:
                head = max(specific, key=lambda name: by_id[name].rank)
        if head not in HEAD_IDS or head in chosen:
            continue
        if members_of(head) & set(chosen) or any(head in members_of(name) for name in chosen):
            continue
        chosen.append(head)
        if len(chosen) == limit:
            break
    return tuple(chosen)


def plan_heads(candidates: list[Candidate]) -> tuple[str, ...]:
    """The probe heads plus classifier candidates that no probe head covers."""
    heads = list(PROBES)
    for name in choose_targets(candidates, limit=MAX_HEADS):
        if len(heads) == MAX_HEADS:
            break
        if name in heads or members_of(name) & set(heads) or any(name in members_of(head) for head in heads):
            continue
        heads.append(name)
    return tuple(heads)


def confidence(share: float, before: float, after: float, correlation: float) -> tuple[float, str]:
    """Confidence that an extracted head is a real, separable instrument, and the reason if it is low."""
    if share < PROBE_MIN_SHARE:
        return 0., "能量太低"
    if correlation >= MAX_CORRELATION:
        return 0., "与其他乐器争抢同一声音"
    evidence = after - before
    if before >= STRONG_BEFORE and after >= HOLD * before:
        evidence = max(evidence, after)
    value = float(min(1., max(0., evidence) / .1)) if after >= MIN_AFTER else 0.
    if share >= DOMINANT_SHARE and after >= HOLD * before:
        value = max(value, float(min(1., share)))
    return value, "" if value >= MIN_CONFIDENCE else "置信度低"


def judge(estimates: dict[str, NDArray[np.float32]], pool: NDArray[np.float32],
          scan: Callable[[NDArray[np.float32]], NDArray[np.float32]],
          before: NDArray[np.float32], limit: int = MAX_TARGETS) -> list[Verdict]:
    """Score every extracted head; keep at most `limit` with high confidence."""
    pool_energy = float(np.einsum('ij,ij->', pool, pool, dtype=np.float64)) or 1.
    norms = {name: float(np.linalg.norm(audio)) for name, audio in estimates.items()}
    shares = {name: norms[name] ** 2 / pool_energy for name in estimates}
    verdicts = []
    for name, audio in estimates.items():
        share = shares[name]
        correlation, partner = 0., ""
        for other, other_audio in estimates.items():
            # A near-empty head that leaks a little of the same sound is not a competitor: on a
            # solo piano every head returns a trace of the piano.
            if other != name and norms[name] and norms[other] and shares[other] >= PROBE_MIN_SHARE:
                value = abs(float(np.einsum('ij,ij->', audio, other_audio, dtype=np.float64))) / (norms[name] * norms[other])
                if value > correlation:
                    correlation, partner = value, other
        level_before = yamnet_level(before, name)
        level_after = yamnet_level(scan(audio), name) if share >= PROBE_MIN_SHARE and yamnet_indices(name) else 0.
        value, reason = confidence(share, level_before, level_after, correlation)
        verdicts.append(Verdict(name, not reason, share, level_before, level_after, reason, value, correlation, partner))
    ranked = sorted((item for item in verdicts if item.accepted), key=lambda item: (item.confidence, item.share),
                    reverse=True)
    for item in ranked[limit:]:
        item.accepted, item.reason = False, "置信度不在前三"
    return verdicts


def dominance(stems: dict[str, NDArray[np.float32]], residual: str = "other") -> list[tuple[str, float]]:
    """Energy share of each named track, largest first. The residual is listed last."""
    energies = {name: float(np.einsum('ij,ij->', audio, audio, dtype=np.float64)) for name, audio in stems.items()}
    total = sum(energies.values()) or 1.
    named = sorted(((name, value / total) for name, value in energies.items() if name != residual),
                   key=lambda row: row[1], reverse=True)
    return named + ([(residual, energies[residual] / total)] if residual in energies else [])


def dominance_notice(rows: list[tuple[str, float]], minimum: float = .05, limit: int = 4) -> str:
    named = [(name, share) for name, share in rows if name not in ("other", "remainder") and share >= minimum][:limit]
    if not named:
        return ""
    return "主导乐器（按能量）：" + "、".join(f"{LABELS.get(name, name)} {share:.0%}" for name, share in named) + "。"


def analyze(pool: NDArray[np.float32], rate: int, model_dir: Path, quality: Quality, progress: ProgressCallback,
            check_cancel: Callable[[], None], hints: tuple[str, ...] = (), *,
            scan: Callable[[NDArray[np.float32]], NDArray[np.float32]] | None = None,
            passt: Callable[[NDArray[np.float32]], list] | None = None,
            ) -> tuple[list[Candidate], NDArray[np.float32] | None, list | None]:
    """Score instruments in a stereo stem at `rate`. Returns candidates, YAMNet windows and PaSST segments."""
    values = scan(pool) if scan else None
    segments = passt(pool) if passt else None
    check_cancel()
    return collect_candidates(values, segments, hints), values, segments


def yamnet_scanner(model_dir: Path, rate: int, progress: ProgressCallback, message: str):
    from stem_separator.application.recognition import scan_yamnet

    def scan(audio: NDArray[np.float32]) -> NDArray[np.float32]:
        signal = resample(mono(audio), rate, 16000)
        # Compare timbre, not loudness: a quiet but clean stem should score like a loud one.
        peak = float(np.abs(signal).max()) if signal.size else 0.
        if peak > 2e-6:
            signal = signal * (.9 / peak)
        values, _, _ = scan_yamnet(signal.astype(np.float32), model_dir, progress, message)
        return values
    return scan


def passt_runner(model_dir: Path, rate: int, quality: Quality, progress: ProgressCallback,
                 check_cancel: Callable[[], None]):
    from stem_separator.storage.model_cache import passt_asset

    asset = passt_asset(model_dir)
    if quality == "fast" or not asset.path.is_file():
        return None

    def run(audio: NDArray[np.float32]) -> list:
        from stem_separator.backends.passt_openmic import RATE, predict

        limit = {"fast": 6, "balanced": 18, "high": 48}[quality]
        return predict(resample(mono(audio), rate, RATE), asset, progress, check_cancel, limit=limit)
    return run
