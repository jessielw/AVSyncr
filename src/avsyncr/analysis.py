import os
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import correlate

from . import media

SEARCH = 30
STABLE = .010
# The dense dub scan needs this many matches, and this share of them on one lag.
DENSE_HITS = 30
DENSE_SHARE = .9
# Shifts inside the selected track up to this size are too small to notice.
MINOR_SHIFT = .025


def language(track: dict) -> str:
    lang = track.get("tags", {}).get("language", "und").lower().split("-")[0]
    return {"jpn": "ja", "eng": "en"}.get(lang, lang)


def pick(tracks: list[dict], index: int | None, role: str) -> dict:
    if index is not None:
        tracks = [track for track in tracks if track["index"] == index]
    if len(tracks) != 1:
        choices = ", ".join(f"{t['index']} ({language(t)})" for t in tracks)
        raise ValueError(f"Select the {role} stream explicitly. Candidates: {choices or 'none'}")
    return tracks[0]


def audio_match(reference, donor, center: float, width: float, *,
                search: float = SEARCH, expected: float = 0., dub_check: bool = False) -> tuple[float, float] | None:
    ref, start = reference
    dub, dub_start = donor
    rate = media.RATE
    left = max(0, round((center - width / 2 - start) * rate))
    size = round(width * rate)
    template = ref[left:left + size].astype(np.float64)
    if len(template) != size:
        return None
    template -= template.mean()
    norm = np.linalg.norm(template)
    if norm < .0002 * np.sqrt(size):
        return None
    time = start + left / rate
    first = max(0, round((time + expected - search - dub_start) * rate))
    last = min(len(dub), round((time + expected + search - dub_start) * rate) + size)
    if last - first < size:
        return None
    region = dub[first:last].astype(np.float64)
    cumulative = np.r_[0., np.cumsum(region)]
    squares = np.r_[0., np.cumsum(region * region)]
    sums = cumulative[size:] - cumulative[:-size]
    energy = squares[size:] - squares[:-size] - sums * sums / size
    scores = correlate(region, template, mode="valid", method="fft")
    scores /= norm * np.sqrt(np.maximum(energy, size * .0002**2))
    best = int(np.argmax(scores))
    score = float(scores[best])
    exclusion = round((.012 if dub_check else .040) * rate)
    second = max(np.max(scores[:max(0, best - exclusion)], initial=-1),
                 np.max(scores[best + exclusion:], initial=-1))
    if score < .55 or score - second < .06:
        return None
    return dub_start + (first + best) / rate - time, min(score, 1.)


ENVELOPE_RATE = 100


def onset_envelope(audio) -> tuple[np.ndarray, float]:
    samples, start = audio
    hop = media.RATE // ENVELOPE_RATE
    count = len(samples) // hop
    frames = samples[:count * hop].reshape(count, hop).astype(np.float64)
    energy = np.log10(np.mean(frames * frames, axis=1) + 1e-10)
    onset = np.maximum(np.diff(energy, prepend=energy[:1]), 0)
    onset -= onset.mean()
    return onset / max(np.linalg.norm(onset), 1e-12), start


def coarse_lag(reference, donor) -> float | None:
    """Whole-track lag at 10 ms precision, or None without a clear peak."""
    ref, ref_start = onset_envelope(reference)
    dub, dub_start = onset_envelope(donor)
    if len(ref) < 3 * ENVELOPE_RATE or len(dub) < 3 * ENVELOPE_RATE:
        return None
    scores = correlate(dub, ref, mode="full", method="fft")
    best = int(np.argmax(scores))
    exclusion = ENVELOPE_RATE
    second = max(np.max(scores[:max(0, best - exclusion)], initial=0),
                 np.max(scores[best + exclusion:], initial=0))
    if scores[best] < .1 or scores[best] < 1.5 * second:
        return None
    shift = best - (len(ref) - 1)
    return dub_start - ref_start + shift / ENVELOPE_RATE


def nearest(times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    right = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(times[left] - targets) <= abs(times[right] - targets), left, right)


def video_match(reference, donor, center: float, *, span: float = 5.,
                search: float = SEARCH, expected: float = 0.) -> tuple[float, float] | None:
    ref, times = reference
    dub, dub_times = donor
    offsets = np.linspace(-span / 2, span / 2, 17)
    anchors = nearest(times, center + offsets)
    middle = anchors[len(anchors) // 2]
    relative = times[anchors] - times[middle]
    candidates = dub_times[abs(dub_times - times[middle] - expected) <= search]
    if not len(candidates):
        return None
    targets = candidates[:, None] + relative
    indices = nearest(dub_times, targets)
    reference_frames = ref[anchors]
    donor_frames = dub[indices]
    spatial = np.einsum("cij,ij->c", donor_frames, reference_frames) / len(anchors)
    ref_motion = np.diff(reference_frames, axis=0)
    dub_motion = np.diff(donor_frames, axis=1)
    ref_motion /= np.maximum(np.linalg.norm(ref_motion, axis=-1, keepdims=True), .06)
    dub_motion /= np.maximum(np.linalg.norm(dub_motion, axis=-1, keepdims=True), .06)
    motion = np.einsum("cij,ij->c", dub_motion, ref_motion) / len(ref_motion)
    scores = .55 * spatial + .45 * motion
    scores[(targets[:, 0] < dub_times[0] - .001) | (targets[:, -1] > dub_times[-1] + .001)] = -1
    best = int(np.argmax(scores))
    score = float(scores[best])
    second = np.max(scores[abs(candidates - candidates[best]) > .035], initial=-1.)
    if spatial[best] < .88 or motion[best] < .25 or score - second < .025:
        return None
    return float(candidates[best] - times[middle]), min(score, 1.)


def coverage(times: np.ndarray, start: float, end: float) -> bool:
    thirds = np.linspace(start, end, 4)
    return (len(times) >= 3
            and all(np.any((times >= lo) & (times <= hi))
                    for lo, hi in zip(thirds[:-1], thirds[1:]))
            and np.max(np.diff(np.r_[start, times, end])) <= max(60, (end - start) / 3))


def classify(times: np.ndarray, lags: np.ndarray) -> tuple[str, dict]:
    median = float(np.median(lags))
    off = abs(lags - median) > STABLE
    if not off.any():
        return "constant", {"lag_ms": median * 1000}
    # A cut shifts every later window, so a lone stray window between two agreeing
    # neighbours is a false match. The first and last windows never count as stray.
    isolated = off & np.r_[False, ~off[:-1]] & np.r_[~off[1:], False]
    isolated[[0, -1]] = False
    if (off.sum() == isolated.sum() and off.sum() <= max(1, .1 * len(lags))
            and len(lags) - off.sum() >= 3):
        return "constant", {"lag_ms": float(np.median(lags[~off])) * 1000,
                            "ignored_windows_s": [float(t) for t in times[off]]}
    for split in range(2, len(lags) - 1):
        before, after = lags[:split], lags[split:]
        delta = np.median(after) - np.median(before)
        if np.ptp(before) <= STABLE and np.ptp(after) <= STABLE and abs(delta) > 2 * STABLE:
            return "timing_jumps", {"between_s": [float(times[split - 1]), float(times[split])],
                                    "lag_change_ms": float(delta * 1000),
                                    "before_lag_ms": float(np.median(before) * 1000),
                                    "after_lag_ms": float(np.median(after) * 1000)}
    slope, intercept = np.polyfit(times - times[0], lags, 1)
    if (abs(slope * (times[-1] - times[0])) > 2 * STABLE
            and np.max(abs(lags - (slope * (times - times[0]) + intercept))) <= STABLE):
        return "drift", {"donor_speed_factor": float(1 + slope)}
    return "ambiguous", {}


def dominant_lags(times: np.ndarray, lags: np.ndarray) -> list[dict]:
    """Group lags that agree within STABLE, largest group first."""
    groups = []
    left = np.ones(len(lags), dtype=bool)
    while left.any():
        near = left & (abs(lags[:, None] - lags[None, :]) <= STABLE)
        members = near[int(np.argmax(near.sum(axis=1)))]
        groups.append({"lag_ms": float(np.median(lags[members])) * 1000,
                       "share": float(members.mean()), "matches": int(members.sum()),
                       "times_s": [float(t) for t in times[members]]})
        left &= ~members
    return groups


def spread_times(times: list[float], count: int = 3) -> list[float]:
    """Pick a few times spread over the list, so examples are not all from one scene."""
    keep = np.unique(np.linspace(0, len(times) - 1, count, dtype=int))
    return [times[i] for i in keep]


def summarize_dense(times: np.ndarray, lags: np.ndarray, start: float, end: float) -> dict | None:
    """Classify a dense scan, or return None when it has too little evidence."""
    if len(times) < DENSE_HITS or not coverage(times, start, end):
        return None
    groups = dominant_lags(times, lags)
    main = groups[0]
    # Each part of the episode must agree, so a short shifted section cannot hide
    # behind a large overall majority.
    section = np.minimum(((times - start) / (end - start) * 12).astype(int), 11)
    center = main["lag_ms"] / 1000

    def steady(limit: float) -> bool:
        return all(abs(np.median(lags[section == part]) - center) <= limit
                   for part in range(12) if (section == part).sum() >= 3)

    constant = (main["share"] >= DENSE_SHARE and steady(STABLE)
                and coverage(np.array(main["times_s"]), start, end))
    # Single matches can be false, but a lag seen three times is a real shift.
    largest = max(abs(group["lag_ms"] / 1000 - center) for group in groups if group["matches"] >= 3)
    close = abs(lags - center) <= MINOR_SHIFT
    minor = (not constant and largest <= MINOR_SHIFT and close.mean() >= .95
             and steady(MINOR_SHIFT) and coverage(times[close], start, end))
    kind = "constant" if constant else "minor_shifts" if minor else "ambiguous"
    result = {"type": kind, "dense_matches": len(times),
              "lag_ms": main["lag_ms"], "share": round(main["share"], 3)}
    if minor:
        result["largest_shift_ms"] = round(largest * 1000, 1)
    others = [group for group in groups[1:] if group["share"] >= .05]
    if not constant and others:
        result["alternatives"] = [{"lag_ms": group["lag_ms"], "share": round(group["share"], 3),
                                   "donor_times_s": spread_times(group["times_s"])} for group in others[:3]]
    return result


def dense_dub_scan(shared, dub) -> dict | None:
    """Compare the donor's own two tracks every second instead of every 20."""
    samples, start = shared
    end = start + len(samples) / media.RATE
    centers = np.arange(start + 1, end - 1, 1.)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        found = list(pool.map(lambda at: audio_match(shared, dub, at, 1., search=.30, dub_check=True),
                              centers))
    hits = [(at, match[0]) for at, match in zip(centers, found) if match is not None]
    if not hits:
        return None
    return summarize_dense(*np.array(hits).T, start, end)


def estimate_review_delay(report: dict, rows: list[dict]) -> None:
    """Attach the best-supported delay to a result that needs review."""
    audio, dub = report["findings"]["audio"], report["findings"]["dub"]
    if "lag_ms" in audio:
        lag, share = audio["lag_ms"], 1.
    else:
        seen = [(row["reference_pts_s"], row["audio"]["lag_ms"] / 1000)
                for row in rows if row["audio"] is not None]
        if len(seen) < 3:
            return
        main = dominant_lags(*np.array(seen).T)[0]
        lag, share = main["lag_ms"], main["share"]
    if "lag_ms" not in dub and dub["type"] in {"timing_jumps", "drift", "ambiguous"}:
        seen = [(row["reference_pts_s"], row["dub"]["lag_ms"] / 1000)
                for row in rows if row["dub"] is not None]
        main = dominant_lags(*np.array(seen).T)[0]
        dub = {"lag_ms": main["lag_ms"], "share": main["share"]}
    report["candidate_delay_ms"] = round(-(lag + dub.get("lag_ms", 0.)))
    report["estimate"] = {"share": round(min(share, dub.get("share", 1.)), 3),
                          "dub_checked": "lag_ms" in dub,
                          "alternatives": [{"delay_ms": round(-(lag + other["lag_ms"])),
                                            "share": other["share"],
                                            "donor_times_s": other["donor_times_s"]}
                                           for other in dub.get("alternatives", [])]}


def decode_progress(label: str, info: dict, emit: Callable[[str], None] | None):
    if emit is None:
        return None
    emit(label)
    origin = float(info.get("start_time", 0))
    duration = float(info.get("duration", 0))

    def update(timestamp: float) -> None:
        elapsed = max(0, round(timestamp - origin))
        minutes, seconds = divmod(elapsed, 60)
        percent = f" ({min(100, round(100 * elapsed / duration))}%)" if duration > 0 else ""
        emit(f"{label}  {minutes:02d}:{seconds:02d} processed{percent}")

    return update


def check_lead_in(report: dict, donor: Path, emit: Callable[[str], None] | None) -> None:
    delay = report["candidate_delay_ms"]
    if emit is not None:
        emit("Checking the first donor audio packet")
    first = media.first_packet_ms(donor, report["track"]["index"])
    # A raw extracted track starts at zero, so it loses the container's start offset.
    report["extracted_delay_ms"] = None if first is None else round(delay + first)
    if delay >= 0:
        return
    shifted = None if first is None else round(first + delay, 6)
    lead = report["lead_in"] = {"first_packet_ms": first, "shifted_first_packet_ms": shifted}
    if shifted is not None and shifted < 0:
        from .prepare import quiet_lead
        if emit is not None:
            emit("Checking whether the dropped lead-in is silent")
        lead["dropped_ms"] = round(-shifted, 1)
        lead["quiet"] = quiet_lead(donor, report["track"]["index"],
                                   round(-shifted / 1000 * int(report["track"]["sample_rate"])))


def match_window(decoded: list[media.Decoded], center: float, width: float,
                 comparison: tuple[int, ...], target: int, **search_options) -> dict:
    ref, donor = decoded
    reference_audio = ref.audio.get(comparison[0]) if comparison else None
    shared = donor.audio.get(comparison[1]) if comparison else None
    audio = None
    if reference_audio is not None and shared is not None:
        audio = audio_match(reference_audio, shared, center, width, **search_options)
    picture = None
    if ref.video is not None and donor.video is not None:
        picture = video_match(ref.video, donor.video, center, **search_options)
    dub = donor.audio.get(target)
    checks = []
    if shared is not None and dub is not None and target != comparison[1] and audio is not None:
        for offset in (0., -1., 1.):
            at = center + audio[0] + offset
            match = audio_match(shared, dub, at, 1., search=.30, dub_check=True)
            if match is not None:
                checks.append((match, at))
    # A distinct broadband event must stand out even among nearby candidate lags.
    best = max(checks, key=lambda evidence: evidence[0][1], default=None)

    def evidence(match):
        return {"lag_ms": match[0] * 1000, "score": match[1]} if match else None

    return {"reference_pts_s": float(center), "audio": evidence(audio), "video": evidence(picture),
            "dub": {**evidence(best[0]), "donor_pts_s": float(best[1])} if best else None}


def spread_order(count: int) -> list[int]:
    """Indexes ordered so each prefix is spread across the range."""
    order, seen, parts = [], set(), 1
    while len(order) < count:
        for part in range(parts):
            index = min(count - 1, (2 * part + 1) * count // (2 * parts))
            if index not in seen:
                seen.add(index)
                order.append(index)
        parts *= 2
    return order


def sample_video(rows: list[dict], decode_source, expected: float, start: float, end: float, *,
                 per_third: int = 3, budget: int = 36, emit=None) -> None:
    """Add picture evidence with short seeks until each third of the episode has matches."""
    pool = [row for row in rows if row["audio"] is not None] or rows
    edges = np.linspace(start, end, 4)
    queues = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = [row for row in pool if lo <= row["reference_pts_s"] <= hi]
        queues.append([part[i] for i in spread_order(len(part))])
    found = [0, 0, 0]
    tried = 0
    while tried < budget and any(q and n < per_third for q, n in zip(queues, found)):
        for third, queue in enumerate(queues):
            if not queue or found[third] >= per_third or tried >= budget:
                continue
            row = queue.pop(0)
            tried += 1
            if emit is not None:
                emit(f"Checking picture {tried} (matched {sum(found)})")
            center = row["reference_pts_s"]
            lag = row["audio"]["lag_ms"] / 1000 if row["audio"] is not None else expected
            try:
                ref = decode_source(0, (center - 4, center + 4), audio=False)
                dub = decode_source(1, (center + lag - 5, center + lag + 5), audio=False)
                match = video_match(ref.video, dub.video, center, search=1., expected=lag)
            except ValueError:
                match = None
            row["video"] = {"lag_ms": match[0] * 1000, "score": match[1]} if match else None
            found[third] += match is not None


def run_verification(report: dict, reference_audio, source: Path, track_id: int | None,
                     channel: int, channels: int, emit, tolerance: float = STABLE) -> None:
    from .verify import verify

    if emit is not None:
        emit("Verifying with an MKVToolNix test mux")
    result = verify(reference_audio, source, track_id, report["candidate_delay_ms"],
                    channel, channels, tolerance)
    report["verification"] = result
    if result["status"] == "failed":
        message = ("The test mux is off from the reference at some windows. "
                   "Check the verification outliers before muxing.")
        earlier = report.get("reason") if report["status"] != "ready" else None
        report["reason"] = f"{earlier} {message}" if earlier else message
        report["status"] = "needs_review"
        report["recommendation"] = None


def refine_jump(finding: dict, match: Callable[[float], tuple[float, float] | None],
                width: float) -> None:
    lo, hi = finding["between_s"]
    before, after = [finding[key] / 1000 for key in ("before_lag_ms", "after_lag_ms")]
    for _ in range(8):
        if hi - lo <= width:
            break
        changed = False
        for fraction in (.5, .25, .75):
            center = lo + fraction * (hi - lo)
            evidence = match(center)
            if evidence is None:
                continue
            lag, _ = evidence
            if abs(lag - before) <= STABLE:
                lo = center
            elif abs(lag - after) <= STABLE:
                hi = center
            else:
                continue
            changed = True
            break
        if not changed:
            break
    finding["between_s"] = [lo, hi]
    finding["refinement_window_s"] = width


def identify_findings(rows: list[dict], start: float, end: float, *, quick: bool) -> dict:
    findings = {}
    for kind in ("audio", "video", "dub"):
        accepted = [row for row in rows if row[kind] is not None]
        times = np.array([row["reference_pts_s"] for row in accepted])
        lags = np.array([row[kind]["lag_ms"] / 1000 for row in accepted])
        sufficient = coverage(times, start, end)
        if quick and kind != "dub":
            sufficient = sufficient and len(accepted) == len(rows)
        name, detail = classify(times, lags) if sufficient else ("insufficient", {})
        findings[kind] = {"type": name, "matched_windows": len(accepted), **detail}
    return findings


def quick_scan(decode_source, infos: list[dict], comparison: tuple[int, ...],
               target: int, emit) -> tuple[list[dict], dict] | None:
    if not comparison:
        return None
    bounds = [(float(info["format"].get("start_time", 0)),
               float(info["format"].get("duration", 0))) for info in infos]
    start, duration = bounds[0]
    end = start + duration
    if min(item[1] for item in bounds) < 120:
        return None
    rows = []
    expected = 0.
    fractions = (.50, .08, .92, .22, .36, .64, .78)
    for index, fraction in enumerate(fractions):
        if emit is not None:
            emit(f"Quick scan window {index + 1}/{len(fractions)}")
        center = start + fraction * duration
        radius = SEARCH if index == 0 else .65
        donor_start, donor_duration = bounds[1]
        donor_center = center + expected
        lo = max(donor_start, donor_center - radius - 4)
        hi = min(donor_start + donor_duration, donor_center + radius + 4)
        if hi - lo < 6:
            return None
        decoded = [decode_source(0, (center - 4, center + 4)),
                   decode_source(1, (lo, hi))]
        row = match_window(decoded, center, 6., comparison, target, expected=expected, search=radius)
        if row["audio"] is None or row["video"] is None:
            return None
        rows.append(row)
        if index == 0:
            expected = row["video"]["lag_ms"] / 1000
    rows.sort(key=lambda row: row["reference_pts_s"])
    findings = identify_findings(rows, start, end, quick=True)
    audio, video, dub = (findings[k] for k in ("audio", "video", "dub"))
    if audio["type"] != "constant" or video["type"] != "constant":
        return None
    if dub["type"] not in {"constant", "insufficient"}:
        return None
    if abs(audio["lag_ms"] - video["lag_ms"]) > 20 and dub["type"] != "constant":
        return None
    return rows, findings


def analyze(reference: Path, donor: Path, args, emit: Callable[[str], None] | None = None) -> dict:
    clock = perf_counter()
    if emit is not None:
        emit("Inspecting reference and donor tracks")
    sources = [media.source_id(path) for path in (reference, donor)]
    paths = (reference, donor)
    labels = ("reference", "donor")
    infos = [media.probe(path) for path in paths]
    ref, dub = [info["streams"] for info in infos]
    ra, da = [[t for t in streams if t["codec_type"] == "audio"] for streams in (ref, dub)]
    target = pick(da if args.donor_track is not None else [t for t in da if language(t) == "en"],
                  args.donor_track, "donor audio")
    if (args.reference_sync_track is None) != (args.donor_sync_track is None):
        raise ValueError("Specify both comparison stream indexes when overriding the selection")
    if args.reference_sync_track is not None:
        pair = (pick(ra, args.reference_sync_track, "reference comparison"),
                pick(da, args.donor_sync_track, "donor comparison"))
    else:
        common = (set(map(language, ra)) & set(map(language, da))) - {"und"}
        if len(common) > 1:
            raise ValueError("Multiple shared audio languages. Specify both comparison stream indexes")
        pair = tuple(pick([t for t in tracks if language(t) in common], None, "comparison")
                     for tracks in (ra, da)) if common else ()
    tracks = [next((t for t in streams if t["codec_type"] == "video" and
                    not t.get("disposition", {}).get("attached_pic")), None) for streams in (ref, dub)]
    if None in tracks:
        raise ValueError("Both inputs need a video stream")
    comparison = tuple(t["index"] for t in pair)
    requested_accel = getattr(args, "hwaccel", "none")
    accelerators = [requested_accel, requested_accel]
    hardware_fallbacks = {}
    decode_seconds = perf_counter() - clock
    audio_issues = []

    def decode_source(side: int, interval=None, *, video: bool = True,
                      audio: bool = True) -> media.Decoded:
        nonlocal decode_seconds
        began = perf_counter()
        audio_tracks = list(pair[side:side + 1]) if audio else []
        if audio and side == 1 and pair and target["index"] != comparison[1]:
            audio_tracks.append(target)
        indices = [t["index"] for t in audio_tracks if args.channel < t["channels"]]
        parts = [name for name, wanted in (("video", video), ("audio", indices)) if wanted]
        label = f"Decoding {labels[side]} {' and '.join(parts)}"
        progress = decode_progress(label, infos[side]["format"], emit) if interval is None else None
        params = (paths[side], tracks[side]["index"] if video else None, indices, args.channel, progress)
        start_time = float(infos[side]["format"].get("start_time", 0))
        try:
            try:
                decoded = media.decode(*params, interval=interval, source_start=start_time,
                                       hwaccel=accelerators[side])
            except ValueError as error:
                if accelerators[side] == "none":
                    raise
                hardware_fallbacks[labels[side]] = str(error)
                accelerators[side] = "none"
                if emit is not None:
                    emit(f"Retrying {labels[side]} with software decoding")
                decoded = media.decode(*params, interval=interval, source_start=start_time)
            if interval is None:
                audio_issues.extend(decoded.audio_issues.values())
                audio_issues.extend(f"{labels[side]} stream {t['index']} has no channel {args.channel}"
                                    for t in audio_tracks if t["index"] not in indices)
            return decoded
        finally:
            decode_seconds += perf_counter() - began

    quick_requested = getattr(args, "quick", False)
    quick_result = None
    if quick_requested and not args.physical:
        try:
            quick_result = quick_scan(decode_source, infos, comparison, target["index"], emit)
        except ValueError:
            # An inaccurate or unseekable excerpt still gets the full sequential scan.
            pass
    if quick_result is not None:
        rows, findings = quick_result
    else:
        if quick_requested and emit is not None:
            emit("Using the full scan for coverage or physical preparation")
        audio_first = bool(pair) and not getattr(args, "full_video", False)
        anchors = [None, None]
        if audio_first:
            decoded = [decode_source(0, video=False), decode_source(1, video=False)]
            anchors = [item.audio.get(index) for item, index in zip(decoded, comparison)]
            if None in anchors:
                # Without both comparison tracks, the picture carries the analysis.
                audio_first = False
                audio_issues.clear()
        if audio_first:
            samples, origin = anchors[0]
            start, end = origin, origin + len(samples) / media.RATE
            video_mode = "sampled"
        else:
            decoded = [decode_source(0), decode_source(1)]
            anchors = [item.audio.get(index) for item, index in zip(decoded, comparison)]
            start, end = decoded[0].video[1][[0, -1]]
            video_mode = "full"
        coarse = coarse_lag(*anchors) if None not in anchors else None
        expected = coarse or 0.
        duration = end - start
        if duration < 3:
            raise ValueError("Reference video needs at least three seconds of content")
        margin = min(4., duration / 6)
        width = min(6., margin * 1.8)
        centers = np.linspace(start + margin, end - margin, max(3, int(duration / 20) + 1))
        rows = []
        last_update = perf_counter()
        if emit is not None:
            emit(f"Matching {len(centers)} time windows")
        for ordinal, center in enumerate(centers, 1):
            rows.append(match_window(decoded, center, width, comparison, target["index"],
                                     expected=expected))
            if emit is not None and (perf_counter() - last_update >= 5 or ordinal == len(centers)):
                emit(f"Checked {ordinal}/{len(centers)} time windows")
                last_update = perf_counter()
        if audio_first:
            sample_video(rows, decode_source, expected, start, end, emit=emit)
            findings = identify_findings(rows, start, end, quick=False)
            if findings["video"]["type"] == "insufficient":
                if emit is not None:
                    emit("Sampled pictures were inconclusive; decoding the full video")
                video_mode = "full"
                for side in (0, 1):
                    decoded[side].video = decode_source(side, audio=False).video
                for row in rows:
                    match = video_match(decoded[0].video, decoded[1].video, row["reference_pts_s"],
                                        expected=expected)
                    row["video"] = {"lag_ms": match[0] * 1000, "score": match[1]} if match else None
        findings = identify_findings(rows, start, end, quick=False)
        if (pair and target["index"] != comparison[1]
                and findings["dub"]["type"] in {"ambiguous", "insufficient"}):
            tracks_to_scan = [decoded[1].audio.get(index) for index in (comparison[1], target["index"])]
            if None not in tracks_to_scan:
                if emit is not None:
                    emit("Checking the selected track against the comparison track every second")
                dense = dense_dub_scan(*tracks_to_scan)
                if dense is not None:
                    findings["dub"] = {"matched_windows": findings["dub"]["matched_windows"], **dense}
        audio_finding, video_finding = (findings[k] for k in ("audio", "video"))
        if audio_finding["type"] == "timing_jumps":
            anchors = [item.audio[index] for item, index in zip(decoded, comparison)]
            refine_jump(audio_finding, lambda at: audio_match(*anchors, at, 1.), 1.)
        if video_finding["type"] == "timing_jumps" and decoded[0].video is not None:
            images = [item.video for item in decoded]
            refine_jump(video_finding, lambda at: video_match(*images, at, span=1.5), 1.5)
    if quick_result is not None:
        video_mode, coarse, anchors = "sampled", None, [None, None]
    report = {"version": 1, "sources": sources, "track": target, "channel": args.channel,
              "comparison_tracks": list(comparison), "windows": rows,
              "status": "needs_review", "recommendation": None, "findings": findings,
              "scan": {"mode": "quick" if quick_result is not None else "full",
                       "quick_requested": quick_requested, "quick_fallback": quick_requested and quick_result is None,
                       "video": video_mode, "coarse_lag_ms": None if coarse is None else coarse * 1000,
                       "hwaccel_requested": requested_accel, "hardware_fallbacks": hardware_fallbacks},
              "timing_s": {"decode": decode_seconds, "match": perf_counter() - clock - decode_seconds}}
    a, v, dub = [findings[k] for k in ("audio", "video", "dub")]
    verify_wanted = bool(pair) and not getattr(args, "skip_verify", False)
    verified_already = False

    def reference_anchor():
        if anchors[0] is not None:
            return anchors[0]
        return decode_source(0, video=False, audio=True).audio.get(comparison[0])

    def donor_track_id():
        return media.mkvmerge_audio_id(donor, da, target) if shutil.which("mkvmerge") else None

    if pair and target["index"] == comparison[1]:
        dub.update(type="comparison_track", lag_ms=0.)
    if audio_issues:
        report["audio_issues"] = audio_issues
    if a["type"] != "constant" or v["type"] != "constant":
        report["reason"] = ("; ".join(audio_issues) if a["type"] == "insufficient" and audio_issues
                            else "Review the window matches and reported timing changes.")
        if (pair and a["type"] == "insufficient" and not audio_issues and coarse is None
                and a["matched_windows"] < .1 * len(rows)):
            report["content_mismatch"] = True
            report["reason"] = ("The comparison audio barely matches anywhere. These look like "
                                "different episodes or different content.")
        if not pair and v["type"] == "constant":
            report["candidate_delay_ms"] = round(-v["lag_ms"])
            report["reason"] = "Picture-only candidate. Verify that the selected track follows the donor picture."
            check_lead_in(report, donor, emit)
        elif pair and not report.get("content_mismatch"):
            estimate_review_delay(report, rows)
            if "candidate_delay_ms" in report:
                check_lead_in(report, donor, emit)
        return report
    if dub["type"] in {"timing_jumps", "drift", "ambiguous", "minor_shifts"}:
        minor = dub["type"] == "minor_shifts"
        report["reason"] = "The selected track does not follow the comparison track by a constant offset."
        report["audio_lag_beyond_picture_ms"] = a["lag_ms"] - v["lag_ms"]
        estimate_review_delay(report, rows)
        check_lead_in(report, donor, emit)
        if verify_wanted:
            run_verification(report, reference_anchor(), donor, donor_track_id(), args.channel,
                             target["channels"], emit, MINOR_SHIFT if minor else STABLE)
        # A minor shift is only accepted with proof from the test mux.
        if minor and not args.physical and report.get("verification", {}).get("status") == "passed":
            lead = report.get("lead_in")
            if lead and lead["shifted_first_packet_ms"] is None:
                report["reason"] = "Could not determine the first donor audio packet timestamp."
                return report
            if lead and lead["shifted_first_packet_ms"] < 0:
                lead["accepted"] = "silent" if lead["quiet"] else "verified"
            del report["reason"]
            report["status"] = "ready"
            report["minor_shifts"] = {"largest_ms": dub["largest_shift_ms"],
                                      "share": round(1 - dub["share"], 3)}
            report["recommendation"] = {"method": "timestamp",
                                        "delay_ms": report["candidate_delay_ms"],
                                        "input": str(donor), "stream_index": target["index"]}
        return report
    delay = round(-(a["lag_ms"] + dub.get("lag_ms", 0.)))
    report["candidate_delay_ms"] = delay
    report["audio_lag_beyond_picture_ms"] = a["lag_ms"] - v["lag_ms"]
    check_lead_in(report, donor, emit)
    if abs(report["audio_lag_beyond_picture_ms"]) > 20 and dub["type"] not in {"constant", "comparison_track"}:
        good_audio = [row for row in rows if row["audio"] is not None]
        keep = np.linspace(0, len(good_audio) - 1, 3, dtype=int)
        report["donor_review_times_s"] = [
            round(good_audio[i]["reference_pts_s"] + good_audio[i]["audio"]["lag_ms"] / 1000, 3)
            for i in keep
        ]
        report["reason"] = ("Audio and picture disagree. In the donor MKV, compare the same "
                            "sound effects in the selected track and the comparison track.")
        estimate_review_delay(report, rows)
        return report
    if args.physical:
        from .prepare import recipe
        if emit is not None:
            emit("Checking donor packet timestamps for physical preparation")
        timestamps = [float(p["pts_time"]) for p in media.packets(donor, target["index"])
                      if "pts_time" in p]
        if not timestamps:
            report["reason"] = "Could not determine the donor audio packet timestamps."
            return report
        action, reason = recipe(donor, target, timestamps, delay)
        report["reason"] = reason
        report["recommendation"] = action
        if action:
            report["status"] = "ready"
            if action["method"] == "timestamp" and verify_wanted:
                run_verification(report, reference_anchor(), donor, donor_track_id(), args.channel,
                                 target["channels"], emit)
        return report
    if delay < 0:
        shifted = report["lead_in"]["shifted_first_packet_ms"]
        if shifted is None:
            report["reason"] = "Could not determine the first donor audio packet timestamp."
            return report
        if shifted < 0:
            # MKVToolNix drops whole packets that land before zero. That audio plays
            # before the reference starts, so losing it is fine when it is silent or
            # when the test mux confirms the rest lines up.
            lead = report["lead_in"]
            if verify_wanted:
                run_verification(report, reference_anchor(), donor, donor_track_id(), args.channel,
                                 target["channels"], emit)
                verified_already = True
                if report["verification"]["status"] == "failed":
                    return report
            if not lead["quiet"] and report.get("verification", {}).get("status") != "passed":
                report["reason"] = (f"Advancing the donor drops {lead['dropped_ms']:.0f} ms of audio that is "
                                    "not silent, and the result could not be verified. "
                                    "Review the lead-in before muxing.")
                return report
            lead["accepted"] = "silent" if lead["quiet"] else "verified"
    report["status"] = "ready"
    report["recommendation"] = {"method": "timestamp", "delay_ms": delay,
                                "input": str(donor), "stream_index": target["index"]}
    if verify_wanted and not verified_already:
        run_verification(report, reference_anchor(), donor, donor_track_id(), args.channel,
                         target["channels"], emit)
    return report
