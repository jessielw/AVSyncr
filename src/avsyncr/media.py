import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from threading import Event, Thread

import numpy as np


def child_env() -> dict[str, str] | None:
    """Environment for external tools, without a frozen bundle's library path."""
    if not getattr(sys, "frozen", False):
        return None
    env = dict(os.environ)
    # PyInstaller points the loader at its bundled libraries and keeps the
    # original value; ffmpeg and mkvmerge must use the system libraries.
    for key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        original = env.pop(f"{key}_ORIG", None)
        if original is None:
            env.pop(key, None)
        else:
            env[key] = original
    return env


def run(*args: str, cwd: Path | None = None) -> bytes:
    if not shutil.which(args[0]):
        raise ValueError(f"{args[0]} was not found on PATH. Install it and try again.")
    result = subprocess.run(args, capture_output=True, cwd=cwd, env=child_env())
    if result.returncode:
        message = result.stderr or result.stdout
        raise ValueError(f"{args[0]}: {message.decode(errors='replace').strip()}")
    return result.stdout


def probe(path: Path) -> dict:
    info = json.loads(run("ffprobe", "-v", "error", "-show_streams",
                          "-show_format", "-of", "json", str(path)))
    if "matroska" not in info["format"]["format_name"].split(","):
        raise ValueError(f"Expected a Matroska file: {path}")
    return info


def source_id(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def packets(path: Path, index: int, *, hashes: bool = False) -> list[dict]:
    args = ["-show_data_hash", "sha256"] if hashes else []
    return json.loads(run(
        "ffprobe", "-v", "error", "-select_streams", str(index), "-show_packets",
        "-show_entries", "packet=pts_time,duration_time,data_hash", *args,
        "-of", "json", str(path),
    ))["packets"]


def first_packet_ms(path: Path, index: int) -> float | None:
    result = json.loads(run(
        "ffprobe", "-v", "error", "-select_streams", str(index), "-read_intervals", "%+#1",
        "-show_packets", "-show_entries", "packet=pts_time", "-of", "json", str(path),
    ))
    first = next(iter(result.get("packets", [])), {})
    return float(first["pts_time"]) * 1000 if "pts_time" in first else None


RATE = 12000
Audio = tuple[np.ndarray, float]
Video = tuple[np.ndarray, np.ndarray]


@dataclass
class Decoded:
    video: Video | None
    audio: dict[int, Audio]
    audio_issues: dict[int, str]


def mkvmerge_audio_id(path: Path, audio_tracks: list[dict], track: dict) -> int:
    ids = [t for t in json.loads(run("mkvmerge", "-J", str(path)))["tracks"] if t["type"] == "audio"]
    if len(ids) != len(audio_tracks):
        raise ValueError("FFprobe and MKVToolNix disagree on the donor track list")
    return ids[audio_tracks.index(track)]["id"]


def decode(path: Path, video_index: int | None, audio_indices: list[int], channel: int,
           progress: Callable[[float], None] | None = None, *, hwaccel: str = "none",
           interval: tuple[float, float] | None = None,
           source_start: float | None = None) -> Decoded:
    # Separate PCM outputs share the same input and original PTS as the frame pipe.
    with tempfile.TemporaryDirectory(prefix="avsyncr-decode-") as folder:
        if interval is not None:
            if source_start is None:
                source_start = float(probe(path)["format"].get("start_time", 0))
            start, end = interval
            interval = (max(0., start - source_start), end - start)
        return decode_outputs(path, video_index, audio_indices, channel, progress,
                              hwaccel, interval, Path(folder))


def decode_outputs(path: Path, video_index: int | None, indices: list[int], channel: int,
                   progress, hwaccel: str, interval: tuple[float, float] | None, root: Path) -> Decoded:
    if video_index is None and not indices:
        raise ValueError("Nothing to decode")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-copyts"]
    if video_index is not None:
        command += ["-hwaccel", hwaccel]
    if interval is not None:
        offset, duration = interval
        command += ["-ss", f"{offset:.6f}", "-t", f"{duration:.6f}"]
    command += ["-i", str(path.resolve())]
    if video_index is not None:
        command += ["-map", f"0:{video_index}",
                    "-vf", "scale=16:9:flags=area,format=gray", "-c:v", "rawvideo",
                    "-enc_time_base", "1:1000000", "-fps_mode", "passthrough", "-threads", "1",
                    "-f", "tee", "[f=rawvideo]pipe:1|[f=framecrc]video.crc"]
    for index in indices:
        command += ["-map", f"0:{index}", "-af",
                    f"pan=mono|c0=c{channel},aresample={RATE}",
                    "-c:a", "pcm_f32le", "-f", "tee",
                    f"[f=f32le]{index}.f32|[f=framecrc]{index}.crc"]
    # Every framecrc log holds one stream, so any of them can report progress.
    progress_log = root / ("video.crc" if video_index is not None else f"{indices[0]}.crc")
    stop = Event()
    reporter = Thread(target=decode_updates, args=(progress_log, progress, stop)) if progress else None
    if reporter:
        reporter.start()
    try:
        raw = run(*command, cwd=root)
    finally:
        stop.set()
        if reporter:
            reporter.join()
    frames = None
    if video_index is not None:
        time_base, video_packets = packet_log(progress_log)
        frames = read_frames(raw, [pts * time_base for pts, _ in video_packets], path)
        if progress:
            progress(float(frames[1][-1]))
    audio = {}
    issues = {}
    for index in indices:
        try:
            time_base, stamps = packet_log(root / f"{index}.crc")
            audio[index] = read_pcm((root / f"{index}.f32").read_bytes(), stamps, time_base)
        except ValueError as error:
            issues[index] = f"{path.name}, audio stream {index}: {error}"
    if frames is None and progress and audio:
        progress(max(start + len(samples) / RATE for samples, start in audio.values()))
    return Decoded(frames, audio, issues)


def packet_log(path: Path) -> tuple[Fraction, list[tuple[int, int]]]:
    time_base = None
    packets = []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("#tb "):
            time_base = Fraction(line.split(": ", 1)[1])
        elif line and not line.startswith("#"):
            columns = line.split(",")
            packets.append((int(columns[2]), int(columns[4])))
    if not packets or time_base is None:
        raise ValueError(f"No decoded timestamps in {path.name}")
    return time_base, packets


def decode_updates(path: Path, progress: Callable[[float], None], stop: Event) -> None:
    while not stop.wait(5):
        try:
            with path.open("rb") as log:
                prefix = log.read(256).splitlines()
                time_base = Fraction(next(line.split(b": ", 1)[1].decode()
                                          for line in prefix if line.startswith(b"#tb ")))
                end = log.seek(0, 2)
                log.seek(max(0, end - 512))
                for line in reversed(log.read().splitlines()[:-1]):
                    if line.startswith(b"0,"):
                        progress(float(int(line.split(b",")[2]) * time_base))
                        break
        except (OSError, StopIteration, ValueError, IndexError):
            continue


def read_pcm(raw: bytes, stamps: list, time_base: Fraction) -> Audio:
    pts, sizes = np.asarray(stamps, dtype=np.int64).T
    pts = np.rint(pts * float(time_base * RATE))
    sizes //= 4
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    samples = np.frombuffer(raw, dtype="<f4")
    if sizes.sum() != samples.size or np.max(np.abs(pts - pts[0] - starts)) > RATE * .010:
        raise ValueError("Discontinuous or inconsistent audio timestamps")
    return samples, float(pts[0] / RATE)


def read_frames(raw: bytes, stamps: list, path: Path) -> Video:
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144).astype(np.float32)
    times = np.asarray(stamps, dtype=np.float64)
    if len(frames) != len(times) or np.any(np.diff(times) < 0):
        raise ValueError(f"Inconsistent video timestamps in {path}")
    frames -= frames.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(frames, axis=1, keepdims=True)
    frames /= np.maximum(norms, 24)
    return frames, times
