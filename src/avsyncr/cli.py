"""Command-line interface: analyze, batch, and prepare."""
import argparse
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .analysis import analyze
from .batch import batch, estimate_lines, print_batch
from .prepare import prepare


def print_verification(result: dict) -> None:
    status = result["status"]
    if status == "passed":
        print(f"Verified: test mux matches the reference in {result['inliers']}/"
              f"{result['matched_windows']} windows within {result['tolerance_ms']} ms "
              f"(median {result['median_residual_ms']:+.1f} ms)")
        return
    print(f"Verification {status.upper()}: {result.get('reason', '')}")
    for item in result.get("outliers", []):
        minutes, seconds = divmod(item["reference_s"], 60)
        print(f"  {int(minutes):02d}:{seconds:06.3f} off by {item['residual_ms']:+.1f} ms")


def package_version() -> str:
    try:
        return version("avsyncr")
    except PackageNotFoundError:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(prog="avsyncr", description="Measure, verify, and prepare audio sync between two releases.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_version()}")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("analyze", help="Compare two MKVs")
    inspect.add_argument("reference", type=Path)
    inspect.add_argument("donor", type=Path)
    season = commands.add_parser("batch", help="Analyze matching season/episode MKVs in two folders")
    season.add_argument("reference", type=Path)
    season.add_argument("donor", type=Path)
    for command in (inspect, season):
        command.add_argument("--donor-track", type=int, help="Donor audio FFprobe stream index")
        command.add_argument("--reference-sync-track", type=int)
        command.add_argument("--donor-sync-track", type=int)
        command.add_argument("--channel", type=int, default=0,
                             help="Zero-based comparison channel in both sources (default: 0)")
        command.add_argument("--physical", action="store_true", help="Request a standalone audio edit")
        command.add_argument("--quiet", action="store_true", help="Suppress live analysis progress")
        command.add_argument("--quick", action="store_true", help="Try sampled seeks before the full scan")
        command.add_argument("--full-video", action="store_true",
                             help="Decode the whole video instead of sampling pictures")
        command.add_argument("--skip-verify", action="store_true",
                             help="Skip the MKVToolNix test mux check")
        command.add_argument("--hwaccel", default="none",
                             help="FFmpeg hardware decoder, such as d3d11va or auto (default: none)")
    season.add_argument("--interactive", action="store_true",
                        help="Ask which file to use when several look alike (terminal only)")
    season.add_argument("--jobs", type=int, default=1, metavar="N",
                        help="Analyze N episodes at the same time (default: 1)")
    season.add_argument("--save", type=Path, metavar="FILE.json",
                        help="Also write the JSON report to a file, replacing an existing one")
    edit = commands.add_parser("prepare", help="Run a verified physical edit from a JSON report")
    edit.add_argument("report", type=Path)
    edit.add_argument("--output", type=Path, required=True)
    for command in (inspect, season, edit):
        command.add_argument("--json", action="store_true", help="Print a machine-readable result")
    args = parser.parse_args()
    try:
        if args.command in {"analyze", "batch"}:
            if args.channel < 0:
                raise ValueError("Channel must be nonnegative")
            if args.command == "batch":
                if args.jobs < 1:
                    raise ValueError("--jobs must be at least 1")
                # Checked first, so a long batch cannot end with nowhere to write.
                if args.save and (args.save.suffix.lower() != ".json" or not args.save.resolve().parent.is_dir()):
                    raise ValueError("--save needs a .json file in an existing folder")
            def progress(message: str) -> None:
                print(message, file=sys.stderr, flush=True)

            execute = analyze if args.command == "analyze" else batch
            result = execute(args.reference.resolve(), args.donor.resolve(), args,
                             emit=None if args.quiet else progress)
            if args.command == "batch" and args.save:
                args.save.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        else:
            result = prepare(args.report.resolve(), args.output.resolve())
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"avsyncr: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "prepare":
        print(f"Prepared {result['output']} (remaining delay {result['residual_delay_ms']:+d} ms)")
        print_verification(result["verification"])
    elif args.command == "batch":
        print_batch(result)
    else:
        print(result["status"].replace("_", " ").capitalize())
        for kind, finding in result["findings"].items():
            lag = f" ({finding['lag_ms']:+.1f} ms donor lag)" if "lag_ms" in finding else ""
            label = "Selected audio vs donor comparison" if kind == "dub" else kind.capitalize()
            print(f"{label}: {finding['type'].replace('_', ' ')}{lag}")
            if "between_s" in finding:
                start, end = finding["between_s"]
                print(f"  {finding['lag_change_ms']:+.1f} ms change between {start:.1f}s and {end:.1f}s")
                print(f"  Lag before {finding['before_lag_ms']:+.1f} ms, after {finding['after_lag_ms']:+.1f} ms")
            if "donor_speed_factor" in finding:
                print(f"  Suggested donor speed factor: {finding['donor_speed_factor']:.6f}")
        if "audio_lag_beyond_picture_ms" in result:
            print(f"Audio lag beyond picture: {result['audio_lag_beyond_picture_ms']:+.1f} ms")
        if result.get("recommendation"):
            print(json.dumps(result["recommendation"], indent=2))
        if result.get("reason"):
            print(result["reason"])
        if "donor_review_times_s" in result:
            spots = []
            for timestamp in result["donor_review_times_s"]:
                minutes, seconds = divmod(timestamp, 60)
                spots.append(f"{int(minutes):02d}:{seconds:06.3f}")
            print(f"Donor MKV review points: {', '.join(spots)}")
        if result["status"] == "needs_review" and "candidate_delay_ms" in result:
            print(f"Candidate MKVToolNix delay for the original donor: {result['candidate_delay_ms']:+d} ms")
            for line in estimate_lines(result):
                print(f"  {line}")
        if "minor_shifts" in result:
            shift = result["minor_shifts"]
            print(f"Minor shifts: {shift['share']:.0%} of matched sounds are up to {shift['largest_ms']:.0f} ms off")
        if result.get("extracted_delay_ms") is not None:
            print(f"Delay for the raw extracted donor track: {result['extracted_delay_ms']:+d} ms")
        method = (result.get("recommendation") or {}).get("method")
        if "lead_in" in result and method not in {"eac3to", "flac"}:
            shifted = result["lead_in"]["shifted_first_packet_ms"]
            if shifted is None:
                print("Lead-in check: first donor packet timestamp unavailable.")
            elif shifted < 0:
                lead = result["lead_in"]
                kind = {"silent": "silent", "verified": "not silent; plays before the reference starts"}
                detail = kind.get(lead.get("accepted"), "needs review")
                print(f"Lead-in: MKVToolNix drops the first {lead.get('dropped_ms', -shifted):.0f} ms "
                      f"of donor audio ({detail}).")
        if "verification" in result:
            print_verification(result["verification"])
        timing = result["timing_s"]
        scan = result["scan"]
        fallback = " (quick scan fell back)" if scan["quick_fallback"] else ""
        print(f"{scan['mode'].capitalize()} scan{fallback}, {scan['video']} video, decode {timing['decode']:.1f}s, "
              f"matching {timing['match']:.1f}s")
        if scan["hardware_fallbacks"]:
            print(f"Software decode fallback: {', '.join(scan['hardware_fallbacks'])}")
