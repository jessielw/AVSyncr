import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from rapidfuzz import fuzz

from . import media
from .analysis import analyze

# Tried in order; the first pattern that occurs in a name decides its episode.
PATTERNS = [
    re.compile(r"(?<![A-Z0-9])S(?P<season>\d{1,3})[ ._-]*E(?P<episode>\d{1,4})(?![0-9])", re.I),
    re.compile(r"(?<![A-Z0-9])(?P<season>\d{1,2})x(?P<episode>\d{2,4})(?![0-9])", re.I),
    re.compile(r"(?<![A-Z0-9])(?:E|EP|Episode)[ ._]?(?P<episode>\d{1,4})(?![0-9])", re.I),
    re.compile(r"(?<=\s)-\s(?P<episode>\d{1,4})(?=[\s\[(.v]|$)", re.I),
]
CONTINUATION = re.compile(r"^(?:[ ._-]*E\d|[ ._]*-\d)", re.I)
# A pick by name must beat the runner-up by this many similarity points.
MARGIN = 3.
# Durations further apart than this are not the same episode.
DURATION_SLACK = (90., .15)

Key = tuple[int | None, int]
Entry = tuple[Path, str]


def episode_of(stem: str) -> tuple[Key, str] | None:
    """Return the episode key and the name with its episode token masked."""
    for pattern in PATTERNS:
        matches = list(pattern.finditer(stem))
        if not matches:
            continue
        found = matches[0]
        if len(matches) != 1 or CONTINUATION.match(stem[found.end():]):
            return None
        groups = found.groupdict()
        season = int(groups["season"]) if groups.get("season") else None
        masked = stem[:found.start()] + " # " + stem[found.end():]
        return (season, int(groups["episode"])), re.sub(r"[ ._]+", " ", masked).lower().strip()
    return None


def index_episodes(folder: Path) -> tuple[dict[Key, list[Entry]], list[str]]:
    index = defaultdict(list)
    unknown = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".mkv":
            continue
        found = episode_of(path.stem)
        if found is None:
            unknown.append(str(path))
            continue
        key, template = found
        index[key].append((path, template))
    return index, unknown


def align_seasons(*indexes: dict[Key, list[Entry]]) -> None:
    """Give season-less names the season when both folders hold only one."""
    seasons = {season for index in indexes for season, _ in index if season is not None}
    if len(seasons) > 1:
        return
    season = seasons.pop() if seasons else 1
    for index in indexes:
        for key in [key for key in index if key[0] is None]:
            index[(season, key[1])].extend(index.pop(key))


def similarity(candidate: str, siblings: list[str]) -> float:
    return mean(fuzz.ratio(candidate, other) for other in siblings)


def choose(candidates: list[Entry], index: dict[Key, list[Entry]], key: Key,
           side: str, name: str, interactive: bool) -> tuple[Path | None, str, list[dict]]:
    """Pick one file among several for an episode: by name similarity, else by asking."""
    if len(candidates) == 1:
        return candidates[0][0], "only", []
    siblings = [entries[0][1] for other, entries in index.items() if other != key and len(entries) == 1]
    if not siblings:
        siblings = [template for other, entries in index.items() if other != key for _, template in entries]
    scored = sorted(((similarity(template, siblings) if siblings else 0., path)
                     for path, template in candidates), reverse=True)
    ranking = [{"path": str(path), "name_score": round(score, 1)} for score, path in scored]
    if siblings and scored[0][0] - scored[1][0] >= MARGIN:
        return scored[0][1], "name_similarity", ranking
    if interactive:
        picked = ask(name, side, [path for _, path in scored])
        if picked is not None:
            return picked, "interactive", ranking
    return None, "ambiguous", ranking


def ask(name: str, side: str, paths: list[Path]) -> Path | None:
    # Prompts go to stderr so JSON on stdout stays clean.
    print(f"\n{name}: several {side} files match.", file=sys.stderr)
    for number, path in enumerate(paths, 1):
        size = path.stat().st_size / 1e9
        print(f"  {number}. {path.name}  ({size:.1f} GB)", file=sys.stderr)
    while True:
        print(f"Pick 1-{len(paths)}, or press Enter to skip: ", end="", file=sys.stderr, flush=True)
        answer = sys.stdin.readline().strip()
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(paths):
            return paths[int(answer) - 1]


def duration_gap(reference: Path, donor: Path) -> str | None:
    durations = [float(media.probe(path)["format"].get("duration", 0)) for path in (reference, donor)]
    if not all(durations):
        return None
    seconds, share = DURATION_SLACK
    if abs(durations[0] - durations[1]) > max(seconds, share * max(durations)):
        return (f"Durations differ too much to be the same episode: "
                f"{durations[0] / 60:.1f} vs {durations[1] / 60:.1f} min.")
    return None


def batch(reference: Path, donor: Path, args, emit=None) -> dict:
    refs, unknown_ref = index_episodes(reference)
    donors, unknown_donor = index_episodes(donor)
    align_seasons(refs, donors)
    interactive = getattr(args, "interactive", False) and sys.stdin.isatty()
    episodes = []
    for season, number in sorted(refs.keys() | donors.keys()):
        key = (season, number)
        name = f"S{season:02d}E{number:02d}"
        ref, dub = refs.get(key, []), donors.get(key, [])
        entry = {"episode": name, "reference": [str(p) for p, _ in ref], "donor": [str(p) for p, _ in dub]}
        if not ref or not dub:
            entry.update(status="unpaired", reason=f"Found {len(ref)} reference and {len(dub)} donor MKVs.")
            episodes.append(entry)
            continue
        picks = {}
        for side, candidates, index in (("reference", ref, refs), ("donor", dub, donors)):
            path, method, ranking = choose(candidates, index, key, side, name, interactive)
            picks[side] = path
            if len(candidates) > 1:
                entry.setdefault("selection", {})[side] = {"method": method, "picked": str(path) if path else None,
                                                           "candidates": ranking}
        if None in picks.values():
            entry.update(status="unpaired",
                         reason="Several files look alike for this episode. Rerun with --interactive "
                                "in a terminal to choose, or move the extras out.")
            episodes.append(entry)
            continue
        try:
            gap = duration_gap(picks["reference"], picks["donor"])
            if gap:
                entry.update(status="mismatch", reason=gap)
            else:
                if emit is not None:
                    emit(f"Analyzing {name}")
                result = analyze(picks["reference"], picks["donor"], args, emit=emit)
                entry.update(status=result["status"], report=result)
        except (OSError, ValueError, KeyError) as error:
            entry.update(status="error", reason=str(error))
        episodes.append(entry)
    return {"version": 1, "episodes": episodes,
            "unrecognized": {"reference": unknown_ref, "donor": unknown_donor}}


def print_batch(result: dict) -> None:
    def ms(value):
        return f"{value:+.1f}" if value is not None else "-"

    print(f"{'Episode':<10} {'Status':<13} {'Scan':<6} {'Picture ms':>11} {'Extra audio ms':>15} "
          f"{'Delay ms':>9} {'Verify':<12}  Lead-in")
    for entry in result["episodes"]:
        report = entry.get("report", {})
        picture = report.get("findings", {}).get("video", {}).get("lag_ms")
        extra = report.get("audio_lag_beyond_picture_ms")
        scan = report.get("scan", {}).get("mode", "-")
        delay = report.get("candidate_delay_ms")
        lead = report.get("lead_in", {})
        shifted = lead.get("shifted_first_packet_ms")
        warning = ""
        if shifted is not None and shifted < 0:
            accepted = {"silent": "silent", "verified": "verified"}.get(lead.get("accepted"), "check opening")
            warning = f"drops {-shifted:.0f} ms ({accepted})"
        if lead and shifted is None:
            warning = "unknown"
        display = f"{delay:+d}" if delay is not None else "-"
        verified = report.get("verification", {}).get("status", "-")
        print(f"{entry['episode']:<10} {entry['status']:<13} {scan:<6} "
              f"{ms(picture):>11} {ms(extra):>15} {display:>9} {verified:<12}  {warning}")
        for side, choice in entry.get("selection", {}).items():
            if choice["picked"]:
                how = "chosen by you" if choice["method"] == "interactive" else "closest name to the season"
                print(f"  {side.capitalize()}: {Path(choice['picked']).name} ({how})")
            else:
                for candidate in choice["candidates"]:
                    print(f"  {side.capitalize()} candidate: {Path(candidate['path']).name} "
                          f"(name score {candidate['name_score']})")
        reason = entry.get("reason") or report.get("reason")
        if reason and entry["status"] != "ready":
            print(f"  {reason}")
    for side, items in result["unrecognized"].items():
        for path in items:
            print(f"Skipped {side} without a unique episode number: {path}")
