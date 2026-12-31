# Changelog

## [0.2.0] - 2026-12-30

### Added

- `batch --jobs N` analyzes several episodes at the same time.
- `batch --save FILE.json` writes the JSON report and still prints the table.
- `ready (minor shifts)`: a dub that shifts by no more than 25 ms inside itself is
  accepted when the test mux passes at that tolerance.
- `needs_review` results give an estimated delay when there is enough evidence,
  with the share of matched sounds that fit it and any other delay that fits.
- The delay for a track extracted to its own raw file: `Extracted ms` in `batch`,
  `extracted_delay_ms` in JSON.

### Changed

- When the dub check has too few matches or they disagree, the donor's two audio
  tracks are compared every second instead of every 20 seconds. Fewer episodes
  need review.
- The `batch` table shows the delays first and explains them below the table. The
  scan, picture, and extra audio columns are now only in the JSON report.

### Fixed

- `--json` crashed when the dropped lead-in was silent.
