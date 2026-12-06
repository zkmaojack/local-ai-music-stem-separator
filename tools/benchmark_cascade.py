"""Compare the four-stem route with the cascade (four stems, then dominant instruments from "other").

Each song folder needs mix.wav and one WAV per reference source named by its label, as written by
`tools/benchmark_recognition.py --prepare` (piano.wav, guitar.wav, violin.wav, drums.wav, ...).
MUSDB-style names vocals.wav / gt_vocals.wav also work. The script runs the same worker
commands as the desktop app: recognition on the mix, then both separation routes.

    python tools/benchmark_cascade.py build/recognition-qa/excerpts/test build/recognition-qa/cascade --quality balanced
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import median
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_separation import si_sdr  # noqa: E402

from stem_separator.application.dominant import EXTRACTABLE, members_of  # noqa: E402
from stem_separator.audio.decode import decode_audio  # noqa: E402

BROAD = {"vocal": "vocals", "vocals": "vocals", "drums": "drums", "bass": "bass"}


def worker(models, quality, device, *arguments):
    env = os.environ | {"STEM_SEPARATOR_BENCH_DEVICE": device}
    start = perf_counter()
    completed = subprocess.run([sys.executable, "-m", "stem_separator.gui.worker", arguments[0], str(models), quality,
                                *map(str, arguments[1:])], capture_output=True, encoding="utf-8",
                               errors="replace", env=env)
    events = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith('{"event"')]
    if completed.returncode or not events or events[-1]["event"] != "result":
        raise RuntimeError(f"{events[-1] if events else ''}\n{completed.stderr[-2000:]}")
    return events[-1] | {"worker_wall_seconds": perf_counter() - start}


def references(folder):
    refs = {}
    for path in sorted(folder.glob("*.wav")):
        name = path.stem.removeprefix("gt_")
        if name not in ("mix", "other", "accompaniment", "linear_mixture"):
            refs[name] = path
    return refs


def covering(label, heads):
    return next((head for head in heads if label == head or label in members_of(head)), None)


def evaluate(folder, output, models, quality, device):
    mix_path = folder / "mix.wav"
    recognized = worker(models, quality, device, "recognize", mix_path)
    hints = recognized["targets"]
    baseline = worker(models, quality, device, "separate", mix_path, output / "four", "automatic", "auto")
    cascade = worker(models, quality, device, "separate", mix_path, output / "cascade", "cascade", "auto", *hints)
    analysis = cascade.get("analysis") or {}
    accepted = [item["id"] for item in analysis.get("verdicts", []) if item["accepted"]]
    rate = cascade["sample_rate"]
    mix = decode_audio(mix_path, rate, 2)
    refs = {name: decode_audio(path, rate, 2) for name, path in references(folder).items()}
    active = {name for name, audio in refs.items()
              if np.sqrt(np.mean(audio ** 2)) >= max(1e-5, .015 * np.sqrt(np.mean(mix ** 2)))}

    def load(result, name):
        path = result["paths"].get(name)
        if path is None:
            return np.zeros_like(mix)
        audio = decode_audio(Path(path), rate, 2) / result["export_gain"]
        return audio[:, :mix.shape[-1]] if audio.shape[-1] >= mix.shape[-1] else np.pad(
            audio, ((0, 0), (0, mix.shape[-1] - audio.shape[-1])))

    rows = {}
    # Score every accepted head against the sum of the references it covers.
    for head in accepted:
        covered = [name for name in refs if covering(name, [head])]
        if not covered:
            rows[head] = {"reference": [], "note": "no reference: false extraction"}
            continue
        target = np.sum([refs[name] for name in covered], axis=0)
        rows[head] = {"reference": covered,
                      "mix_si_sdr_db": si_sdr(mix, target),
                      "four_stem_other_si_sdr_db": si_sdr(load(baseline, "other"), target),
                      "cascade_si_sdr_db": si_sdr(load(cascade, head), target)}
    # The two "other" tracks are meant to hold different sources, so each gets its own reference.
    non_broad = [name for name in refs if name not in BROAD]
    residual = [name for name in non_broad if not covering(name, accepted)]
    rows["other"] = {
        "four_stem_reference": non_broad, "cascade_reference": residual,
        "four_stem_si_sdr_db": si_sdr(load(baseline, "other"), np.sum([refs[n] for n in non_broad], axis=0))
        if non_broad else None,
        "cascade_si_sdr_db": si_sdr(load(cascade, "other"), np.sum([refs[n] for n in residual], axis=0))
        if residual else None}
    for name in ("vocals", "drums", "bass"):
        ref = refs.get(name) if name in refs else refs.get({"vocals": "vocal"}.get(name, ""))
        if ref is not None:
            rows[name] = {"four_stem_si_sdr_db": si_sdr(load(baseline, name), ref),
                          "cascade_si_sdr_db": si_sdr(load(cascade, name), ref)}
    extractable = {name for name in active if name in EXTRACTABLE or name in ("viola", "violin", "cello")}
    detected = {name for name in extractable if covering(name, accepted)}
    return {"song": folder.name, "hints": hints, "active": sorted(active), "extractable": sorted(extractable),
            "detected": sorted(detected), "accepted": accepted,
            "false_heads": [head for head in accepted if not any(covering(name, [head]) for name in active)],
            "analysis": analysis, "validation_notice": cascade.get("validation_notice", ""), "scores": rows,
            "seconds": {"recognize": recognized["elapsed_seconds"], "four_stem": baseline["elapsed_seconds"],
                        "cascade": cascade["elapsed_seconds"]},
            "peak_rss_bytes": {"four_stem": baseline.get("peak_rss_bytes"), "cascade": cascade.get("peak_rss_bytes")},
            "peak_cuda_bytes": {"four_stem": baseline.get("peak_bytes"), "cascade": cascade.get("peak_bytes")}}


def summary(rows):
    found = sum(len(row["detected"]) for row in rows)
    present = sum(len(row["extractable"]) for row in rows)
    heads = sum(len(row["accepted"]) for row in rows)
    false = sum(len(row["false_heads"]) for row in rows)
    gains = [score["cascade_si_sdr_db"] - score["four_stem_other_si_sdr_db"]
             for row in rows for name, score in row["scores"].items()
             if "four_stem_other_si_sdr_db" in score and None not in (score["cascade_si_sdr_db"],
                                                                     score["four_stem_other_si_sdr_db"])]
    absolute = [score["cascade_si_sdr_db"] for row in rows for score in row["scores"].values()
                if "four_stem_other_si_sdr_db" in score and score["cascade_si_sdr_db"] is not None]
    return {"songs": len(rows), "extractable_present": present, "extracted_correctly": found,
            "recall": found / max(1, present), "accepted_heads": heads, "false_heads": false,
            "precision": (heads - false) / max(1, heads),
            "median_gain_vs_other_db": median(gains) if gains else None,
            "median_extracted_si_sdr_db": median(absolute) if absolute else None,
            "median_seconds": {key: median(row["seconds"][key] for row in rows)
                               for key in ("recognize", "four_stem", "cascade")} if rows else {}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("songs", type=Path, help="A song folder, or a folder of song folders")
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path(".model-cache"))
    parser.add_argument("--quality", choices=("balanced", "high"), default="balanced")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    options = parser.parse_args()
    folders = [options.songs] if (options.songs / "mix.wav").is_file() else sorted(
        path.parent for path in options.songs.glob("*/mix.wav"))
    rows = []
    for folder in folders:
        row = evaluate(folder, options.output / folder.name, options.models, options.quality, options.device)
        rows.append(row)
        print(folder.name, "extracted", row["accepted"], "present", row["extractable"], flush=True)
    options.output.mkdir(parents=True, exist_ok=True)
    path = options.output / f"cascade-{options.quality}.json"
    path.write_text(json.dumps({"summary": summary(rows), "rows": rows}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(json.dumps(summary(rows), ensure_ascii=False, indent=2))
    print(path)


if __name__ == "__main__":
    main()
