import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import media


def quiet_lead(path: Path, index: int, samples: int) -> bool:
    if samples <= 0:
        return True
    raw = media.run("ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                    "-map", f"0:{index}", "-af", f"atrim=end_sample={samples}",
                    "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1")
    return bool(raw) and bool(np.max(abs(np.frombuffer(raw, dtype="<f4"))) <= .001)


def recipe(path: Path, track: dict, timestamps: list[float], delay: int) -> tuple[dict | None, str]:
    codec = track["codec_name"]
    index = track["index"]
    rate = int(track["sample_rate"])
    first = min(timestamps)
    # A raw output starts at zero. Include the incoming track's original placement.
    samples = round((first + delay / 1000) * rate)
    if not samples:
        return {"method": "timestamp", "delay_ms": delay, "input": str(path),
                "stream_index": index}, "The original donor track can be used."
    if codec in {"ac3", "eac3"}:
        if codec == "eac3" and samples > 0:
            return None, "Use a mux delay for E-AC-3 padding. The eac3to padding failed silence verification."
        if rate != 48000 or len(timestamps) < 3 or any(
            abs(step - .032) > .0011 for step in np.diff(sorted(timestamps))
        ):
            return None, "Whole-frame preparation needs a continuous 48 kHz stream with 32 ms packets."
        frames, remaining = divmod(abs(samples), 1536)
        if not frames or (samples < 0 and remaining):
            return None, "The advance is not a whole number of frames. Review the residual mux delay."
        shift = (1 if samples > 0 else -1) * frames * 1536
        if samples < 0 and (frames >= len(timestamps) or not quiet_lead(path, index, -shift)):
            return None, "The physical advance would remove audio content. Review the lead-in."
        if not all(shutil.which(tool) for tool in ("eac3to", "mkvmerge", "mkvextract")):
            return None, "Whole-frame preparation requires eac3to and MKVToolNix on PATH."
        return {"method": "eac3to", "extension": codec, "shift_ms": shift // 48,
                "residual_delay_ms": round((samples - shift) * 1000 / rate),
                "stream_index": index, "frames": shift // 1536}, "Verified whole-frame edit available."
    bits = int(track.get("bits_per_raw_sample") or track.get("bits_per_sample") or 0)
    if codec == "flac" or codec in {"pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_s24be"}:
        if not 0 < bits <= 24 or track["channels"] > 8:
            return None, "Review the source bit depth or channel layout before FLAC preparation."
        spans = sorted((float(p["pts_time"]), float(p["duration_time"]))
                       for p in media.packets(path, index) if "pts_time" in p and "duration_time" in p)
        if (len(spans) != len(timestamps)
                or any(abs(left + length - right) > .002
                       for (left, length), (right, _) in zip(spans, spans[1:]))):
            return None, "Review discontinuous timestamps before preparing FLAC."
        extent = round(sum(length for _, length in spans) * rate)
        if samples < 0 and (-samples >= extent or not quiet_lead(path, index, -samples)):
            return None, "The physical advance would remove audio content. Review the lead-in."
        return {"method": "flac", "extension": "flac", "shift_samples": samples,
                "residual_delay_ms": 0, "stream_index": index}, "Verified sample-accurate edit available."
    if codec == "aac":
        return None, "Use a timestamp delay if possible. For an exact physical edit, consider decoding to FLAC."
    return None, f"Physical preparation requires codec-specific review for {codec}."


def edit_filter(samples: int) -> list[str]:
    if samples > 0:
        return ["-af", f"adelay={samples}S:all=1"]
    return ["-af", f"atrim=start_sample={-samples},asetpts=PTS-STARTPTS"]


def pcm_hash(path: Path, stream: str, filters: list[str]) -> bytes:
    return media.run("ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                     "-map", stream, *filters, "-c:a", "pcm_s32le", "-f", "hash", "pipe:1")


def payloads(path: Path, index: int) -> list[str]:
    return [packet["data_hash"] for packet in media.packets(path, index, hashes=True)]


def prepare(report_path: Path, output: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    if report.get("version") != 1 or report.get("status") != "ready":
        raise ValueError("Expected a ready v1 analysis report")
    action = report.get("recommendation") or {}
    method = action.get("method")
    if method not in {"eac3to", "flac"}:
        raise ValueError("The report has no physical edit. Use the original donor and reported delay.")
    for source in report["sources"]:
        if media.source_id(Path(source["path"])) != source:
            raise ValueError("An input has changed since analysis")
    donor = Path(report["sources"][1]["path"])
    index = action["stream_index"]
    streams = media.probe(donor)["streams"]
    audio_tracks = [t for t in streams if t["codec_type"] == "audio"]
    track = next((t for t in audio_tracks if t["index"] == index), None)
    if track is None or track != report["track"]:
        raise ValueError("The donor stream no longer matches the report")
    stamps = [float(p["pts_time"]) for p in media.packets(donor, index)]
    if recipe(donor, track, stamps, report["candidate_delay_ms"])[0] != action:
        raise ValueError("The physical edit no longer matches the analysis")
    if output.suffix.lower() != "." + action["extension"]:
        raise ValueError(f"Output must use the .{action['extension']} extension")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    with tempfile.TemporaryDirectory(prefix="avsyncr-", dir=output.parent) as folder:
        root = Path(folder)
        edited = root / output.name
        if method == "eac3to":
            track_id = media.mkvmerge_audio_id(donor, audio_tracks, track)
            raw = root / f"original-track.{action['extension']}"
            if raw == edited:
                edited = root / f"edited-track.{action['extension']}"
            media.run("mkvextract", str(donor), "tracks", f"{track_id}:{raw}")
            original = payloads(donor, index)
            if payloads(raw, 0) != original:
                raise ValueError("Extracted audio packets differ from the selected donor")
            media.run("eac3to", str(raw), str(edited), f"{action['shift_ms']:+d}ms",
                      "-keepDialnorm", "-silence", cwd=root)
            frames = action["frames"]
            result = payloads(edited, 0)
            if len(result) != len(original) + frames:
                raise ValueError(f"eac3to produced {len(result)} packets, expected {len(original) + frames}")
            if result[max(0, frames):] != original[max(0, -frames):]:
                raise ValueError("eac3to changed retained audio packets")
            if frames > 0 and not quiet_lead(edited, 0, frames * 1536):
                raise ValueError("eac3to added non-silent audio")
        else:
            filters = edit_filter(action["shift_samples"])
            media.run("ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(donor),
                      "-map", f"0:{index}", *filters, "-c:a", "flac", str(edited))
            if pcm_hash(edited, "0:a:0", []) != pcm_hash(donor, f"0:{index}", filters):
                raise ValueError("FLAC output did not preserve the expected PCM samples")
        verification = verify_output(report, edited, action["residual_delay_ms"], track["channels"])
        if verification["status"] == "failed":
            raise ValueError(f"Prepared audio failed the test mux check: {verification['outliers']}")
        # Publish only after verification. Both operations fail if the output already exists.
        if os.name == "nt":
            edited.rename(output)
        else:
            os.link(edited, output)
    return {"status": "prepared", "output": str(output),
            "residual_delay_ms": action["residual_delay_ms"], "verification": verification}


def verify_output(report: dict, edited: Path, delay_ms: int, channels: int) -> dict:
    from .verify import verify

    comparison = report.get("comparison_tracks") or []
    if not comparison:
        return {"status": "skipped", "reason": "No reference comparison track."}
    channel = report.get("channel", 0)
    reference = Path(report["sources"][0]["path"])
    decoded = media.decode(reference, None, [comparison[0]], channel)
    return verify(decoded.audio.get(comparison[0]), edited, None, delay_ms, channel, channels)
