from dataclasses import dataclass, field

import numpy as np
import pytest
import soundfile as sf

from stem_separator.application import dominant
from stem_separator.application.instruments import validate_selection
from stem_separator.application.planning import plan_automatic
from stem_separator.application.recognition import TAG_CLASSES
from stem_separator.application.separation import SeparationService
from stem_separator.application.types import SeparationRequest
from stem_separator.audio.decode import decode_audio
from stem_separator.backends.base import InferenceResult, ModelSpec
from stem_separator.backends.cascade import CascadeBackend
from stem_separator.storage.model_cache import assets_for_targets, model_assets

RATE = 48000


def windows(**labels):
    """YAMNet-shaped scores: label -> score in every window."""
    values = np.zeros((20, 521), dtype=np.float32)
    for label, score in labels.items():
        values[:, TAG_CLASSES[label.replace("_", "-")][0]] = score
    return values


@dataclass
class FourStems:
    """Solo piano: the model leaks a little piano into vocals and bass."""
    spec = ModelSpec("test four", RATE, 2, ("vocals", "drums", "bass", "other"))

    def load(self):
        pass

    def unload(self):
        pass

    def separate(self, audio, device, progress):
        vocals, bass = audio * .01, audio * .015
        return InferenceResult({"vocals": vocals, "drums": np.zeros_like(audio), "bass": bass,
                                "other": audio - vocals - bass}, "CPU", 0.)


@dataclass
class Extractor:
    targets: tuple
    gains: dict
    shared: tuple = ()
    spec: ModelSpec = field(init=False)

    def __post_init__(self):
        self.spec = ModelSpec("fake mega", 44100, 2, (*self.targets, "remainder"))

    def load(self):
        pass

    def unload(self):
        pass

    def separate(self, audio, device, progress):
        # Each head with a gain gets its own share of the samples, so heads do not correlate,
        # unless `shared` lists heads that take the same sound.
        active = [name for name in self.targets if self.gains.get(name) and name not in self.shared]
        index = np.arange(audio.shape[-1]) // 1000
        stems = {}
        for name in self.targets:
            mask = 1. if name in self.shared or len(active) < 2 else (index % len(active) == active.index(name)) \
                if name in active else 0.
            stems[name] = (audio * self.gains.get(name, 0.) * mask).astype(np.float32)
        stems["remainder"] = audio - sum(stems.values())
        return InferenceResult(stems, "CPU", 0.)


def cascade(scores, gains, hints=(), shared=()):
    calls = []

    def scanner(rate, progress):
        def scan(audio):
            calls.append(audio)
            return scores[min(len(calls), len(scores)) - 1]
        return scan

    backend = CascadeBackend(FourStems(), None, "balanced", hints,
                             extractor_factory=lambda targets: Extractor(targets, gains, shared),
                             scanner_factory=scanner, passt_factory=lambda *_: None)
    return backend, calls


def song(tmp_path, seconds=2.):
    t = np.arange(int(44100 * seconds)) / 44100
    tone = .2 * np.sin(2 * np.pi * 220 * t) + .05 * np.sin(2 * np.pi * 660 * t)
    path = tmp_path / "piano.wav"
    sf.write(path, np.stack([tone, tone * .9], axis=1), 44100, subtype="FLOAT")
    return path


def test_solo_instrument_is_pooled_extracted_and_sums_to_the_mix(tmp_path):
    source = song(tmp_path)
    # Calls: the vocal estimate (no voice), the pool, then the extracted piano.
    backend, calls = cascade([windows(), windows(piano=.6), windows(piano=.8)], {"piano": .9})
    result = SeparationService(backend).run(SeparationRequest(source, tmp_path / "out"), lambda _: None,
                                            filter_empty=True)
    assert backend.report.pooled == ("vocals", "drums", "bass")
    assert backend.report.targets[:len(dominant.PROBES)] == dominant.PROBES
    assert backend.report.accepted == ("piano",)
    assert tuple(result.paths) == ("piano", "other")
    assert "钢琴（置信度 100%）" in result.validation_notice and "主导乐器" in result.validation_notice
    assert result.analysis["verdicts"][0]["confidence"] == 1.
    assert result.analysis["dominance"][0][0] == "piano"
    mix = sum(sf.read(path, dtype="float64")[0] for path in result.paths.values())
    expected = decode_audio(source, RATE, 2).T
    np.testing.assert_allclose(mix, expected * result.export_gain, atol=5e-7)  # 24-bit rounding per track
    assert len(calls) == 3


def test_a_voice_keeps_the_vocal_track(tmp_path):
    source = song(tmp_path)
    voice = windows()
    voice[:, 24] = .7  # YAMNet "Singing"
    backend, _ = cascade([voice, windows(piano=.6), windows(piano=.8)], {"piano": .9})
    result = SeparationService(backend).run(SeparationRequest(source, tmp_path / "out"), lambda _: None,
                                            filter_empty=True)
    assert backend.report.pooled == ("drums", "bass")
    assert backend.report.broad["vocals"]["voice"] == 1.
    assert tuple(result.paths) == ("vocals", "piano", "other")


def test_low_confidence_extractions_return_to_other(tmp_path):
    source = song(tmp_path)
    # Synth output is nearly empty; piano gets weaker on the classifier after extraction.
    backend, _ = cascade([windows(), windows(piano=.6, synth=.6), windows(piano=.1)], {"piano": .5, "synth": .001})
    result = SeparationService(backend).run(SeparationRequest(source, tmp_path / "out"), lambda _: None,
                                            filter_empty=True)
    assert backend.report.accepted == ()
    reasons = {item.id: item.reason for item in backend.report.verdicts}
    assert reasons["piano"] == "置信度低" and reasons["synth"] == "能量太低"
    assert tuple(result.paths) == ("other",)
    assert "钢琴（置信度低）" in result.validation_notice and "合成器" not in result.validation_notice
    assert "没有置信度足够高" in result.validation_notice


def test_heads_taking_the_same_sound_stay_in_other(tmp_path):
    source = song(tmp_path)
    backend, _ = cascade([windows(), windows(), windows(piano=.3), windows(organ=.3)], {"piano": .5, "organ": .5},
                         shared=("piano", "organ"))
    SeparationService(backend).run(SeparationRequest(source, tmp_path / "out"), lambda _: None, filter_empty=True)
    reasons = {item.id: item.reason for item in backend.report.verdicts if item.share >= .06}
    assert reasons == {"piano": "与其他乐器争抢同一声音", "organ": "与其他乐器争抢同一声音"}
    assert backend.report.accepted == ()


def test_nothing_clear_keeps_hinted_four_stems(tmp_path):
    source = song(tmp_path)
    backend = CascadeBackend(FourStems(), None, "balanced", ("vocal", "bass"),
                             extractor_factory=lambda targets: Extractor(targets, {}),
                             scanner_factory=lambda *_: (lambda audio: windows()), passt_factory=lambda *_: None)
    result = SeparationService(backend).run(SeparationRequest(source, tmp_path / "out"), lambda _: None,
                                            filter_empty=True)
    assert backend.report.pooled == ("drums",)
    assert tuple(result.paths) == ("vocals", "bass", "other")
    assert "没有置信度足够高" in result.validation_notice


def test_confidence_rule():
    assert dominant.confidence(.2, 0., .05, .1) == (pytest.approx(.5), "")
    assert dominant.confidence(.2, .2, .2, .1) == (1., "")           # already clear, holds its score
    assert dominant.confidence(.2, .2, .185, .1) == (1., "")         # ... within 10%
    assert dominant.confidence(.2, .2, .17, .1)[1] == "置信度低"       # ... but not when it drops more
    assert dominant.confidence(.2, .02, .04, .1)[1] == "置信度低"      # small rise
    assert dominant.confidence(.2, 0., .03, .1)[1] == "置信度低"       # too weak after extraction
    assert dominant.confidence(.03, 0., .5, .1)[1] == "能量太低"
    assert dominant.confidence(.91, .02, .027, .1) == (pytest.approx(.91), "")  # synth YAMNet barely hears
    assert dominant.confidence(.91, .05, .02, .1)[1] == "置信度低"               # ... unless it hears less
    assert dominant.confidence(.2, 0., .5, .6)[1] == "与其他乐器争抢同一声音"


def test_a_solo_instrument_is_kept_although_quiet_heads_leak_the_same_sound():
    pool = np.ones((2, 4000), dtype=np.float32)
    estimates = {"piano": pool * .99, "organ": pool * .01, "guitar": np.zeros_like(pool)}
    # The piano already fills "other", so its score only holds (.20 -> .19).
    verdicts = {item.id: item for item in dominant.judge(estimates, pool, lambda audio: windows(piano=.19),
                                                         windows(piano=.2))}
    assert verdicts["piano"].accepted and verdicts["piano"].confidence == 1. and verdicts["piano"].correlation == 0.
    assert verdicts["organ"].reason == "能量太低"


def test_vocal_track_needs_a_voice():
    assert not dominant.keeps_voice(0., .5)           # loud but no voice: a lead instrument
    assert dominant.keeps_voice(.1, .5)               # singing in 10% of windows
    assert dominant.keeps_voice(.02, .3)              # little voice, but a loud vocal stem
    assert not dominant.keeps_voice(.02, .02)


def test_only_the_three_most_confident_heads_are_kept():
    pool = np.ones((2, 4000), dtype=np.float32)
    estimates, after = {}, {}
    for index, (name, score) in enumerate((("piano", .2), ("guitar", .08), ("synth", .05), ("organ", .15))):
        audio = np.zeros_like(pool)
        audio[:, index * 1000:(index + 1) * 1000] = 1.
        estimates[name], after[id(audio)] = audio, windows(**{name: score})
    verdicts = {item.id: item for item in dominant.judge(estimates, pool, lambda audio: after[id(audio)], windows())}
    assert [name for name, item in verdicts.items() if item.accepted] == ["piano", "guitar", "organ"]
    assert verdicts["synth"].reason == "置信度不在前三" and verdicts["synth"].confidence == pytest.approx(.5)


def test_probe_plan_adds_only_heads_the_probes_do_not_cover():
    heads = dominant.plan_heads([candidate("trumpet", .9), candidate("saxophone", .8), candidate("accordion", .7),
                                 candidate("violin", .6)])
    assert heads == (*dominant.PROBES, "accordion")
    validate_selection(heads)


def candidate(name, presence=.5, strength=.5):
    return dominant.Candidate(name, presence, strength)


def test_orchestral_sections_collapse_and_targets_never_overlap():
    picked = dominant.choose_targets([candidate("violin", .9), candidate("cello", .8), candidate("trumpet", .7),
                                      candidate("keys", .6), candidate("piano", .5), candidate("flute", .4)])
    assert picked == ("bowed_strings", "trumpet", "piano")
    validate_selection(picked)
    picked = dominant.choose_targets([candidate("guitar"), candidate("electric-guitar", .3), candidate("woodwind", .2),
                                      candidate("saxophone", .1)])
    assert picked == ("electric-guitar", "woodwind")
    validate_selection(picked)


def test_full_mix_hints_lower_the_bar_and_broad_labels_are_ignored():
    values = windows(piano=.4)
    values[:3, TAG_CLASSES["synth"][0]] = .6   # 15% of windows
    values[:, TAG_CLASSES["vocal"][0]] = .9
    plain = {item.id for item in dominant.collect_candidates(values, None)}
    hinted = {item.id for item in dominant.collect_candidates(values, None, ("synth",))}
    assert plain == {"piano", "keys"}
    assert hinted == {"piano", "keys", "synth"}


def test_planning_uses_cascade_only_when_detail_weights_exist(tmp_path):
    for asset in assets_for_targets(tmp_path, (), "balanced", "auto"):
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        asset.path.touch()
    assert not plan_automatic(tmp_path, "balanced", "auto", ("synth",)).cascade
    for asset in model_assets(tmp_path, True):
        asset.path.parent.mkdir(parents=True, exist_ok=True)
        asset.path.touch()
    plan = plan_automatic(tmp_path, "balanced", "auto", ("synth",))
    assert plan.cascade and plan.targets == () and plan.recognized == ("synth",)
    assert not plan_automatic(tmp_path, "balanced", "subroformer", ("synth",)).cascade


def passt_segments(**labels):
    from stem_separator.backends.passt_openmic import CLASSES

    row = np.zeros(len(CLASSES), dtype=np.float32)
    for label, score in labels.items():
        row[CLASSES.index(label)] = score
    return [(start, start + 10., row) for start in range(0, 60, 10)]


def test_biased_passt_labels_need_a_hint_or_yamnet_support():
    segments = passt_segments(synth=.9, violin=.8, piano=.7)
    assert [item.id for item in dominant.collect_candidates(windows(), segments)] == ["piano"]
    hinted = {item.id for item in dominant.collect_candidates(windows(), segments, ("synth",))}
    assert {"synth", "piano"} <= hinted and "violin" not in hinted
    supported = {item.id for item in dominant.collect_candidates(windows(synth=.5), segments)}
    assert "synth" in supported


def test_resampled_backend_returns_tracks_at_the_source_rate():
    from stem_separator.backends.cascade import Resampled

    t = np.arange(4800) / RATE
    audio = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)]).astype(np.float32) * .1
    backend = Resampled(Extractor(("violin",), {"violin": .5}), RATE)
    result = backend.separate(audio, "cpu", lambda _: None)
    assert backend.spec.sample_rate == RATE and backend.spec.stems == ("violin", "remainder")
    assert all(stem.shape == audio.shape for stem in result.stems.values())
    # Away from the edges a band-limited signal survives the round trip.
    np.testing.assert_allclose((result.stems["violin"] + result.stems["remainder"])[:, 200:-200],
                               audio[:, 200:-200], atol=2e-3)


def test_adding_an_instrument_keeps_the_separated_tracks(tmp_path, monkeypatch):
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as error:
        pytest.skip(f"Qt is not available: {error}")
    from stem_separator.gui import app as gui

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(gui, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(gui, "assets_for_targets", lambda *args: ())
    QApplication.instance() or QApplication([])
    track = tmp_path / "track.wav"
    sf.write(track, np.zeros((441, 2), dtype=np.float32), 44100)
    window = gui.MainWindow(tmp_path)
    starts = []
    monkeypatch.setattr(window.job, "start", lambda *args, **kwargs: starts.append(args))
    try:
        window._begin_song(gui.SongSetup(track, "balanced", "auto", None))
        window._set_busy(False)
        # A finished automatic result: vocals, piano and the residual.
        window.automatic_plan = None
        window.recognized = True
        for name in ("vocals", "piano", "other"):
            sf.write(tmp_path / f"{name}.wav",
                     np.full((441, 2), .1, dtype=np.float32), 44100)
        window.paths = {name: tmp_path / f"{name}.wav" for name in ("vocals", "piano", "other")}
        window.result_targets, window.result_quality = (), window.quality
        assert window._result_instruments() == ("vocal", "piano")

        window._apply_instruments(("vocal", "piano", "violin"))
        window._prepare_separation()
        action, _, _, source, output, selection, model, *targets = starts[-1]
        assert (action, selection, model, targets) == ("separate", "extend", "detailed", ["violin"])
        assert source.name == "residual.wav" and source.is_file()
        kept = window.extension[0]
        assert set(kept) == {"vocals", "piano"} and all(path.is_file() for path in kept.values())

        new = output / "residual"
        new.mkdir()
        for name in ("violin", "remainder"):
            sf.write(new / f"{name}.wav", np.zeros((441, 2), dtype=np.float32), 44100)
        merged = window._merge_extension({"violin": new / "violin.wav", "remainder": new / "remainder.wav"})
        assert tuple(merged) == ("vocals", "piano", "violin", "other")
        assert merged["other"].name == "other.wav" and merged["other"].parent == new
    finally:
        window._set_busy(False)
        window.close()
