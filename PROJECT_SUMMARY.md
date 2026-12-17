# Audio Video Sync

## Goal

Add a missing dub or other audio track to a high-quality remux using a donor MKV. Determine whether the releases can be synced, measure the correction, and preserve the donor audio whenever possible. The user does the final mux in MKVToolNix.

## What we built

- A CLI that selects tracks by language or stream index and compares shared-language audio and video across an episode. It reports a constant delay, drift, possible cuts, or a result that needs review.
- A direct check for shared sounds in the selected dub. When the evidence is inconclusive, the report gives timestamps to check in the donor MKV.
- A signed MKVToolNix delay for straightforward cases, with a warning when an advance could drop leading packets. For supported physical edits, `prepare` writes verified standalone audio and reports any remaining delay.
- Single-pass decoding for full scans, a quick scan with full-scan fallback, optional hardware decoding, and season batch reports in text or JSON.

## What we verified

The **-43 ms** delay worked in the finished Takopi E01 remux. E02 measured a **-5048 ms** audio delay candidate, with about five seconds of picture offset and the same **41.7 ms** of extra audio lag seen in E01. This showed why each episode pair should be measured separately.

All 12 automated tests passed. The latest scan modes still need to be benchmarked on the real Takopi files and hardware.

See [README.md](README.md) for commands and examples.
