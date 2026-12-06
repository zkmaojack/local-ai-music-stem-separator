"""Collect calibration data for using Mega 53 itself as the instrument detector.

For every song folder that benchmark_cascade.py already processed, take the four-stem
"other" (plus the vocal estimate, which BabySlakh songs do not have), extract a fixed set
of common heads from it, and record for each head: energy share, YAMNet and PaSST levels
before and after, correlation with the other heads, and SI-SDR against the matching reference.

    python tools/probe_heads.py build/recognition-qa/excerpts/calibration build/recognition-qa/cascade-v2/calibration build/recognition-qa/probe/calibration.json
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_separation import si_sdr  # noqa: E402

from stem_separator.application import dominant  # noqa: E402
from stem_separator.audio.decode import decode_audio  # noqa: E402
from stem_separator.backends.mega53 import Mega53Backend  # noqa: E402
from stem_separator.storage.model_cache import model_assets  # noqa: E402

PROBES = dominant.PROBES


def aligned(score, estimate, reference):
    if reference is None:
        return None
    frames = min(estimate.shape[-1], reference.shape[-1])
    return score(estimate[:, :frames], reference[:, :frames])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("songs", type=Path)
    parser.add_argument("runs", type=Path, help="Output folder of benchmark_cascade.py for the same songs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path(".model-cache"))
    options = parser.parse_args()

    def quiet(_):
        pass

    backend = Mega53Backend(*model_assets(options.models, True), PROBES, quality="balanced")
    backend.load()
    rows = []
    try:
        for folder in sorted(path.parent for path in options.songs.glob("*/mix.wav")):
            stems = options.runs / folder.name / "four" / "mix"
            if not (stems / "other.wav").is_file():
                print("skip", folder.name, flush=True)
                continue
            rate = 44100
            pool = decode_audio(stems / "other.wav", rate, 2)
            if (stems / "vocals.wav").is_file():
                pool = pool + decode_audio(stems / "vocals.wav", rate, 2)[:, :pool.shape[-1]]
            refs = {path.stem: decode_audio(path, rate, 2) for path in folder.glob("*.wav") if path.stem != "mix"}
            mix = decode_audio(folder / "mix.wav", rate, 2)
            active = {name for name, audio in refs.items()
                      if np.sqrt(np.mean(audio ** 2)) >= max(1e-5, .015 * np.sqrt(np.mean(mix ** 2)))}
            start = perf_counter()
            result = backend.separate(pool, "auto", quiet)
            extract_seconds = perf_counter() - start
            scan = dominant.yamnet_scanner(options.models, rate, quiet, "")
            yamnet_before = scan(pool)
            pool_energy = float(np.sum(pool.astype(np.float64) ** 2)) or 1.
            heads = {}
            for name in PROBES:
                estimate = result.stems[name][:, :pool.shape[-1]]
                covered = [label for label in refs if label == name or label in dominant.members_of(name)]
                reference = np.sum([refs[label] for label in covered], axis=0) if covered else None
                heads[name] = {
                    "present": any(label in active for label in covered),
                    "share": float(np.sum(estimate.astype(np.float64) ** 2)) / pool_energy,
                    "yamnet_before": dominant.yamnet_level(yamnet_before, name),
                    "yamnet_after": dominant.yamnet_level(scan(estimate), name),
                    "si_sdr_db": aligned(si_sdr, estimate, reference),
                    "pool_si_sdr_db": aligned(si_sdr, pool, reference),
                }
            flat = {name: result.stems[name].ravel().astype(np.float64) for name in PROBES}
            for name in PROBES:
                heads[name]["max_correlation"] = max(
                    (abs(float(np.dot(flat[name], flat[other]))) /
                     max(1e-12, float(np.linalg.norm(flat[name]) * np.linalg.norm(flat[other]))), other)
                    for other in PROBES if other != name)
            rows.append({"song": folder.name, "active": sorted(active), "extract_seconds": extract_seconds,
                         "heads": heads})
            print(folder.name, {name: (row["present"], round(row["share"], 3)) for name, row in heads.items()},
                  flush=True)
    finally:
        backend.unload()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(options.output)


if __name__ == "__main__":
    main()
