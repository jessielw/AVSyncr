"""Closed-loop check: mux the result like MKVToolNix would, then measure it again."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import media

# Share of matched windows that must sit within the tolerance of the reference.
INLIER_SHARE = .8
SPACING = 10.


def mkvmerge(*args: str) -> None:
    # mkvmerge exits with 1 for warnings and 2 for errors.
    result = subprocess.run(["mkvmerge", *args], capture_output=True, env=media.child_env())
    if result.returncode > 1:
        message = (result.stdout or result.stderr).decode(errors="replace").strip()
        raise ValueError(f"mkvmerge: {message}")


def test_mux(source: Path, track_id: int | None, delay_ms: int, channel: int,
             channels: int) -> media.Audio | str:
    """Return the muxed track's audio, or the reason it could not be read."""
    with tempfile.TemporaryDirectory(prefix="avsyncr-verify-") as folder:
        output = Path(folder) / "verify.mka"
        tid = 0 if track_id is None else track_id
        selection = [] if track_id is None else ["--audio-tracks", str(track_id)]
        mkvmerge("-o", str(output), "--no-video", "--no-subtitles", "--no-chapters",
                 "--no-attachments", "--no-global-tags", *selection,
                 "--sync", f"{tid}:{delay_ms}", str(source))
        decoded = media.decode(output, None, [0], channel if channel < channels else 0)
    return decoded.audio.get(0) or "; ".join(decoded.audio_issues.values())


def measure(reference: media.Audio, synced: media.Audio, tolerance: float | None = None) -> dict:
    from .analysis import STABLE, audio_match, coverage

    tolerance = STABLE if tolerance is None else tolerance
    samples, origin = reference
    start, end = origin, origin + len(samples) / media.RATE
    duration = end - start
    if duration < 3:
        return {"status": "inconclusive", "reason": "The reference audio is too short to verify."}
    margin = min(4., duration / 6)
    centers = np.linspace(start + margin, end - margin, max(3, int(duration / SPACING) + 1))
    found = []
    for center in centers:
        # Shared effects carry the check between languages, so try nearby seconds too.
        best = None
        for offset in (0., -1., 1.):
            match = audio_match(reference, synced, center + offset, 1., search=.30, dub_check=True)
            if match is not None and (best is None or match[1] > best[1][1]):
                best = (center + offset, match)
        if best is not None:
            found.append((best[0], best[1][0]))
    result = {"checked_windows": len(centers), "matched_windows": len(found),
              "tolerance_ms": round(tolerance * 1000)}
    if not found:
        return {"status": "inconclusive", **result,
                "reason": "No shared sounds between the reference and the synced track."}
    times, lags = np.array(found).T
    inlier = abs(lags) <= tolerance
    result.update(inliers=int(inlier.sum()), median_residual_ms=round(float(np.median(lags)) * 1000, 2))
    if not coverage(times, start, end):
        return {"status": "inconclusive", **result,
                "reason": "Shared sounds do not cover the whole episode."}
    if inlier.mean() >= INLIER_SHARE and coverage(times[inlier], start, end):
        return {"status": "passed", **result}
    outliers = [{"reference_s": round(float(t), 3), "residual_ms": round(float(lag) * 1000, 1)}
                for t, lag in zip(times[~inlier], lags[~inlier])]
    return {"status": "failed", **result, "outliers": outliers[:12],
            "reason": "The synced track is off at some checked windows."}


def verify(reference: media.Audio | None, source: Path, track_id: int | None, delay_ms: int,
           channel: int, channels: int, tolerance: float | None = None) -> dict:
    if reference is None:
        return {"status": "skipped", "reason": "No reference comparison audio to measure against."}
    if not shutil.which("mkvmerge"):
        return {"status": "skipped", "reason": "mkvmerge is not on PATH."}
    try:
        synced = test_mux(source, track_id, delay_ms, channel, channels)
    except ValueError as error:
        return {"status": "error", "reason": str(error)}
    if isinstance(synced, str):
        return {"status": "error", "reason": synced or "The test mux has no decodable audio."}
    return {"delay_ms": delay_ms, **measure(reference, synced, tolerance)}
