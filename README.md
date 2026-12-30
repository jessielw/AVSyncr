# AVSyncr

Sync an audio track from one release of a video onto another.

A typical case: a Blu-ray remux has only Japanese audio, and a WEB-DL of the
same episode has an English dub. AVSyncr measures the offset between the two
releases, checks that the dub follows it, verifies the result with a test mux,
and tells you the delay to enter in MKVToolNix. For AC-3, E-AC-3, FLAC, and PCM
tracks it can also write an edited standalone audio file.

AVSyncr never muxes your final file. You do that in MKVToolNix with the reported
delay.

## Install

Download the bundle for your system from
[Releases](https://github.com/jessielw/AVSyncr/releases), extract it, and run
`avsyncr` from the extracted folder. No Python needed. On macOS, clear the
download quarantine first: `xattr -dr com.apple.quarantine avsyncr-*`.

The bundle does not include FFmpeg or MKVToolNix. Install them separately (see
below). Examples in this README use `uv run avsyncr`; with a bundle, run
`avsyncr` directly.

To run from source instead, install Python 3.13 and
[uv](https://docs.astral.sh/uv/), then run `uv sync`.

## Requirements

- FFmpeg and FFprobe 5.1 or newer on PATH
- MKVToolNix (`mkvmerge`) on PATH for verification
- eac3to and `mkvextract` on PATH only for physical AC-3/E-AC-3 edits

## Quick start

```powershell
uv run avsyncr analyze "remux.mkv" "web.mkv"
```

Example output (shortened):

```text
Ready
Audio: constant (+5047.7 ms donor lag)
Video: constant (+5006.0 ms donor lag)
Selected audio vs donor comparison: constant (+0.8 ms donor lag)
Lead-in: MKVToolNix drops the first 5049 ms of donor audio (silent).
Verified: test mux matches the reference in 60/61 windows (median -0.2 ms)
```

In MKVToolNix, add the reference remux, then add the donor MKV, keep only its
English audio track, and enter the recommended `delay_ms` (here -5049) in
the track's delay field.

If you extract the track to a raw file first (`.eac3`, `.ac3`, `.aac`), use the
extracted delay instead: `Extracted ms` in `batch`, `extracted_delay_ms` in JSON.
Extraction drops the track's start offset, so the two values can differ. It does
not apply to files written by `prepare`.

A positive delay makes the donor audio play later. A negative delay advances it.

## How it works

1. **Pick tracks.** The donor's only English audio track is the one to sync. A
   language present in both files (Japanese above) is the comparison track.
2. **Coarse alignment.** The comparison tracks are decoded to mono 12 kHz and
   cross-correlated as whole-track onset envelopes. This finds offsets of any
   size.
3. **Dense windows.** Every ~20 seconds, a 6-second window of the reference
   comparison audio is located in the donor. The lags are classified as
   `constant`, `timing_jumps` (a cut), `drift` (a speed change), or `ambiguous`.
   A single stray window between agreeing neighbours is ignored. The first and
   last windows never are.
4. **Dub check.** Short windows of the donor comparison track are matched in the
   donor dub using shared sound effects. This catches a dub that is timed
   differently from the donor's own original-language track. When these windows
   are too few or disagree, the two tracks are compared every second instead.
5. **Picture check.** Short video seeks spread across the episode confirm the
   offset against the picture. If they are inconclusive, the whole video is
   decoded.
6. **Verification.** The dub is test-muxed with `mkvmerge --sync`, exactly as
   MKVToolNix would apply the delay. The result is measured against the
   reference comparison track every 10 seconds.

Only an episode that passes all of these is marked `ready`. Anything else
is `needs_review`, with the reason and timestamps to check.

A dub that shifts slightly inside itself is `ready (minor shifts)` when every
repeated shift is within 25 ms and the test mux passes at that tolerance. In JSON
its status is `ready` and it has a `minor_shifts` entry. It is not accepted with
`--skip-verify` or `--physical`.

A `needs_review` result still gives an estimated delay when there is enough
evidence for one. `batch` marks it with `~`, as in `~-149`, and shows how many
matched sounds fit it, plus any other delay that fits a sizeable share. Use it as
a starting point and check it by ear.

### Verification results

| Status | Meaning |
|---|---|
| `passed` | At least 80% of matched windows sit within 10 ms (25 ms for minor shifts), spread across the episode |
| `failed` | Some windows are off. The result goes to review with the times listed |
| `inconclusive` | Too few shared sounds between the tracks to judge |
| `skipped` | `mkvmerge` missing, or `--skip-verify` given |

### Lead-in

A negative delay pushes the start of the donor audio before zero, and
MKVToolNix drops those packets. That audio plays before the reference starts.
It is accepted when it is silent or when verification passes. Otherwise the
result goes to review.

## Commands

### `analyze`

```powershell
uv run avsyncr analyze REFERENCE.mkv DONOR.mkv [options]
```

| Option | Effect |
|---|---|
| `--json` | Full machine-readable report on stdout |
| `--quiet` | No progress on stderr |
| `--quick` | Seek to 7 windows first, fall back to a full scan if unsure |
| `--full-video` | Decode the whole video instead of sampling pictures |
| `--skip-verify` | Skip the MKVToolNix test mux |
| `--hwaccel d3d11va` | Hardware video decoding, retried in software on failure |
| `--donor-track N` | Donor audio stream to sync (FFprobe stream index) |
| `--reference-sync-track N --donor-sync-track M` | Comparison streams |
| `--channel N` | Comparison channel in both sources (default 0) |
| `--physical` | Ask for a standalone edited audio file (see `prepare`) |

Stream indexes are absolute, as listed by
`ffprobe -v error -show_streams -of json FILE`.

### `batch`

```powershell
uv run avsyncr batch "blu-ray-season" "web-season"
```

Pairs the MKVs in two folders by episode number and analyzes each pair.

| Option | Effect |
|---|---|
| `--jobs N` | Analyze N episodes at the same time (default 1). Helps with files on a fast local disk. On a network drive it can save nothing, because the episodes share the same bandwidth |
| `--save FILE.json` | Also write the JSON report to a file, replacing an existing one |
| `--interactive` | Ask which file to use when several look alike |

The `analyze` options also work here.

| Column | Meaning |
|---|---|
| `Delay ms` | Delay for the track inside the donor MKV. Enter it in MKVToolNix |
| `Extracted ms` | Delay for the same track saved as its own raw file |
| `Verify` | Test mux result |

Picture and audio measurements for each episode are in the `--json` report.

- Reads `S01E02`, `1x02`, `E05`, `Episode 5`, and `Show - 05`. Season-less
  numbers take the season when both folders hold only one.
- When an episode has several files on one side, the one whose name best
  matches the rest of the season wins by a clear margin. Otherwise the episode
  is skipped. With `--interactive` in a terminal, you choose.
- Pairs whose durations differ by more than 90 seconds and 15% are reported as
  `mismatch` without analysis.
- An analysis whose comparison audio barely matches anywhere is flagged
  `content_mismatch`: the files are probably different episodes.

Track overrides apply to every episode, so use them only when all episodes
share the same track layout.

### `prepare`

For a physical edit, analyze with `--physical`, then run `prepare` on the
report:

```powershell
uv run avsyncr analyze "remux.mkv" "web.mkv" --physical --json |
    Set-Content -Encoding utf8 "report.json"
uv run avsyncr prepare "report.json" --output "english.ac3"
```

- **AC-3 / E-AC-3:** whole 32 ms frames are added or removed with eac3to. Every
  retained packet is checked to be byte-identical. Any leftover sub-frame
  offset is reported as a residual delay.
- **FLAC / PCM:** a sample-exact edit to FLAC, with the output samples checked
  against the source.
- **AAC:** no physical edit. MKVToolNix's timestamp delay already drops or
  keeps whole packets without re-encoding.

The edited file is verified with a test mux before it is written. Use the
extension named in the report.

## Exit codes

`0` for any completed analysis, including `needs_review`. Nonzero for tool,
input, or preparation errors.

## Limitations

- Only a single constant delay is applied. Cuts and drift are detected and
  reported for review, but not corrected.
- A dub produced from a different edit than the donor video can't be fixed
  with a delay.
- Full scans read each file completely. Speed is usually limited by the disk or
  network, not by the analysis.

## Spot-check frames

`tools/compare.vpy` shows the reference and donor side by side in vsview:

```powershell
uv sync --extra compare
$env:AVSYNCR_REFERENCE = "remux.mkv"; $env:AVSYNCR_DONOR = "web.mkv"
uv run vsview tools/compare.vpy
```

## Development

```powershell
uv run python -m unittest discover -s tests -v
```

The integration tests build small synthetic MKVs with FFmpeg. Tests that need
eac3to or MKVToolNix are skipped when those tools are missing.

Source layout (`src/avsyncr/`):

| Module | Role |
|---|---|
| `cli.py` | Argument parsing and text output |
| `analysis.py` | Track selection, matching, classification, recommendations |
| `media.py` | FFmpeg/FFprobe decoding and probing |
| `verify.py` | MKVToolNix test mux and re-measurement |
| `prepare.py` | Physical edits with eac3to or FLAC |
| `batch.py` | Season pairing and batch reports |

### Releasing

1. Bump `version` in `pyproject.toml`, run `uv lock`, and commit.
2. Tag and push: `git tag 0.2.0`, then `git push origin 0.2.0`.

The Release workflow runs the tests, builds Windows, Linux, and macOS bundles
with PyInstaller, and attaches them to the GitHub Release for that tag. It
fails if the tag does not match the `pyproject.toml` version. Run it by hand
from the Actions tab to build bundles without publishing.
