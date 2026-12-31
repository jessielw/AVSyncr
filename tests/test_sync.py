import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from avsyncr import media
from avsyncr.analysis import analyze, classify, estimate_review_delay, refine_jump, summarize_dense
from avsyncr.batch import batch, choose, episode_of, index_episodes, print_batch
from avsyncr.prepare import prepare
from avsyncr.verify import verify


def ffmpeg(*args):
    media.run("ffmpeg", "-nostdin", "-v", "error", *map(str, args))


class EpisodeNameTests(unittest.TestCase):
    def test_numbering_styles(self):
        cases = {
            "Show.S01E02.1080p.BluRay-GRP": (1, 2),
            "Show 1x02 Title": (1, 2),
            "[Group] Show - 05 [1080p]": (None, 5),
            "Show.E05.1080p.WEB": (None, 5),
            "Show Episode 7 Title": (None, 7),
        }
        for stem, key in cases.items():
            self.assertEqual(episode_of(stem)[0], key, stem)
        self.assertIsNone(episode_of("Show.S01E03-E04.1080p"))
        self.assertIsNone(episode_of("Show.1080p.x264"))

    def test_extra_files_resolved_by_name(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = ["Show.S01E01.1080p.BluRay.REMUX-GRP", "Show.S01E01.1080p.BluRay.REMUX-GRP.synced",
                     "Show (2025) S01E01-testing", "Show.S01E02.1080p.BluRay.REMUX-GRP",
                     "Show.S01E03.1080p.BluRay.REMUX-GRP"]
            for name in names:
                (root / f"{name}.mkv").touch()
            index, _ = index_episodes(root)
            path, method, ranking = choose(index[(1, 1)], index, (1, 1), "reference", "S01E01", False)
            self.assertEqual(path.stem, names[0], ranking)
            self.assertEqual(method, "name_similarity")


class TimingTests(unittest.TestCase):
    def test_drift_and_cut(self):
        times = np.arange(7) * 30.0
        self.assertEqual(classify(times, times * .001)[0], "drift")
        kind, evidence = classify(times, np.array([0, 0, 0, .2, .2, .2, .2]))
        self.assertEqual(kind, "timing_jumps")
        self.assertEqual(evidence["between_s"], [60, 90])

    def test_lone_stray_window_is_ignored_but_not_at_the_edges(self):
        times = np.arange(12) * 20.0
        lags = np.full(12, .0017)
        lags[6] = .186
        kind, evidence = classify(times, lags)
        self.assertEqual(kind, "constant")
        self.assertAlmostEqual(evidence["lag_ms"], 1.7, places=3)
        self.assertEqual(evidence["ignored_windows_s"], [120.])
        lags[6], lags[-1] = .0017, .186
        self.assertNotEqual(classify(times, lags)[0], "constant")
        lags[-1], lags[3], lags[4] = .0017, .186, .186
        self.assertNotEqual(classify(times, lags)[0], "constant")

    def test_dense_scan_accepts_jitter_and_rejects_shifted_sections(self):
        times = np.arange(0, 1200, 10.)
        jitter = np.where(np.arange(120) % 3, .0058, .0005)
        steady = summarize_dense(times, jitter, 0., 1200.)
        self.assertEqual(steady["type"], "constant")
        self.assertAlmostEqual(steady["lag_ms"], 5.8, places=3)
        shifted = jitter.copy()
        shifted[-10:] += .2
        self.assertEqual(summarize_dense(times, shifted, 0., 1200.)["type"], "ambiguous")
        self.assertIsNone(summarize_dense(times[:20], jitter[:20], 0., 1200.))

    def test_dense_scan_limits_minor_shifts(self):
        times = np.arange(0, 1200, 10.)
        lags = np.where(np.arange(120) % 4, .230, .250)
        found = summarize_dense(times, lags, 0., 1200.)
        self.assertEqual(found["type"], "minor_shifts")
        self.assertAlmostEqual(found["largest_shift_ms"], 20, places=3)
        lags[50:53] = .300
        self.assertEqual(summarize_dense(times, lags, 0., 1200.)["type"], "ambiguous")

    def test_review_reports_the_dominant_delay(self):
        times = np.arange(0, 1200, 10.)
        lags = np.where(np.arange(120) % 4, .230, .270)
        dub = summarize_dense(times, lags, 0., 1200.)
        self.assertEqual(dub["type"], "ambiguous")
        report = {"findings": {"audio": {"type": "constant", "lag_ms": -81.3}, "dub": dub}}
        estimate_review_delay(report, [])
        self.assertEqual(report["candidate_delay_ms"], -149)
        self.assertEqual(report["estimate"]["share"], .75)
        self.assertEqual(report["estimate"]["alternatives"][0]["delay_ms"], -189)

    def test_refine_cut_between_windows(self):
        finding = {"between_s": [60., 90.], "before_lag_ms": 0., "after_lag_ms": 200.}
        refine_jump(finding, lambda at: (0. if at < 71.2 else .2, .9), 1.)
        lo, hi = finding["between_s"]
        self.assertLess(lo, 71.2)
        self.assertGreaterEqual(hi, 71.2)
        self.assertLessEqual(hi - lo, 1.)


def options(**overrides):
    defaults = dict(donor_track=None, reference_sync_track=None, donor_sync_track=None,
                    channel=0, physical=False, quick=False, hwaccel="none")
    return Namespace(**(defaults | overrides))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.base = cls.root / "reference.mkv"
        ffmpeg("-f", "lavfi", "-i",
               "testsrc2=s=160x90:r=24:d=15,noise=alls=100:allf=t+u:all_seed=11",
               "-f", "lavfi", "-i", "anoisesrc=sample_rate=48000:duration=15:seed=5",
               "-metadata:s:a:0", "language=jpn", "-c:v", "libx264", "-preset", "ultrafast",
               "-c:a", "flac", cls.base)

    def donor(self, name, *, offset=0, japanese_delay=False, codec="ac3", tail=False,
              lead_ms=64):
        out = self.root / f"{name}.mkv"
        args = ["-filter:a:0", "adelay=43:all=1"] if japanese_delay else []
        video = ["-vf", "tpad=stop_mode=add:stop_duration=1", "-c:v", "libx264",
                 "-preset", "ultrafast"] if tail else ["-c:v", "copy"]
        ffmpeg("-i", self.base, "-f", "lavfi", "-i",
               "anoisesrc=sample_rate=48000:duration=15:seed=19",
               "-map", "0:v", "-map", "0:a", "-map", "1:a", *video,
               "-c:a:0", "aac", "-c:a:1", codec, "-metadata:s:a:1", "language=eng",
               "-filter:a:1", f"asetpts=PTS+{lead_ms}/1000/TB+256/48000/TB", *args,
               "-output_ts_offset", offset, out)
        return out

    def analyze(self, reference, donor, **overrides):
        return analyze(reference, donor, options(**overrides))

    def test_constant_offsets_with_aac_and_tail(self):
        donor = self.donor("tail", tail=True)
        result = self.analyze(self.base, donor)
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(result["recommendation"]["delay_ms"], 0)
        late = self.donor("late", offset=.275)
        result = self.analyze(self.base, late)
        self.assertEqual(result["status"], "ready", result)
        self.assertAlmostEqual(result["recommendation"]["delay_ms"], -275, delta=2)
        self.assertAlmostEqual(result["extracted_delay_ms"], 64, delta=2)
        late_reference = self.root / "late-ref.mkv"
        ffmpeg("-i", self.base, "-map", "0", "-c", "copy", "-output_ts_offset", "0.275",
               late_reference)
        result = self.analyze(late_reference, donor)
        self.assertEqual(result["status"], "ready", result)
        self.assertAlmostEqual(result["recommendation"]["delay_ms"], 275, delta=2)
        self.assertAlmostEqual(result["extracted_delay_ms"], 339, delta=2)

    def test_disagreement_requires_review(self):
        donor = self.donor("conflict", offset=5.006, japanese_delay=True, lead_ms=0)
        result = self.analyze(self.base, donor)
        self.assertEqual(result["status"], "needs_review")
        self.assertAlmostEqual(result["candidate_delay_ms"], -5049, delta=2)
        self.assertAlmostEqual(result["audio_lag_beyond_picture_ms"], 43, delta=2)
        self.assertAlmostEqual(result["lead_in"]["shifted_first_packet_ms"], -43, delta=2)
        self.assertIn("disagree", result["reason"])
        self.assertIn("In the donor MKV", result["reason"])
        self.assertEqual(len(result["donor_review_times_s"]), 3)

    def test_direct_dub_check_resolves_different_track_timing(self):
        donor = self.root / "direct-dub.mkv"
        ffmpeg("-i", self.base, "-filter_complex",
               "[0:a]asplit=2[j][e];[j]adelay=43:all=1[jp];[e]volume=0.8[eng]",
               "-map", "0:v", "-map", "[jp]", "-map", "[eng]", "-c:v", "copy", "-c:a", "aac",
               "-metadata:s:a:0", "language=jpn", "-metadata:s:a:1", "language=eng", donor)
        result = self.analyze(self.base, donor)
        self.assertEqual(result["status"], "ready", result)
        self.assertAlmostEqual(result["audio_lag_beyond_picture_ms"], 43, delta=2)
        self.assertAlmostEqual(result["findings"]["dub"]["lag_ms"], -43, delta=2)
        self.assertAlmostEqual(result["recommendation"]["delay_ms"], 0, delta=1)
        self.assertEqual(result["scan"]["video"], "sampled")
        if shutil.which("mkvmerge"):
            self.assertEqual(result["verification"]["status"], "passed", result["verification"])
            reference = media.decode(self.base, None, [1], 0).audio[1]
            wrong = verify(reference, donor, 2, 120, 0, 1)
            self.assertEqual(wrong["status"], "failed", wrong)
            self.assertAlmostEqual(wrong["median_residual_ms"], 120, delta=2)

    def test_offset_beyond_local_search(self):
        result = self.analyze(self.base, self.donor("far", offset=45.006))
        self.assertEqual(result["status"], "ready", result)
        self.assertAlmostEqual(result["scan"]["coarse_lag_ms"], 45006, delta=15)
        self.assertAlmostEqual(result["recommendation"]["delay_ms"], -45006, delta=2)

    def test_quick_scan_and_exact_seek(self):
        reference = self.root / "long.mkv"
        donor = self.root / "long-donor.mkv"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x54:r=12:d=126,noise=alls=100:allf=t+u:all_seed=11",
               "-f", "lavfi", "-i", "anoisesrc=sample_rate=48000:duration=126:seed=5",
               "-metadata:s:a:0", "language=jpn", "-c:v", "libx264", "-preset", "ultrafast",
               "-g", 24, "-c:a", "flac", reference)
        ffmpeg("-i", reference, "-map", "0:v", "-map", "0:a", "-map", "0:a",
               "-c:v", "copy", "-c:a", "aac", "-metadata:s:a:1", "language=eng",
               "-output_ts_offset", "5.006", donor)
        excerpt = media.decode(donor, 0, [1, 2], 0, interval=(30., 38.))
        self.assertAlmostEqual(excerpt.video[1][0], 30., delta=.09)
        self.assertAlmostEqual(excerpt.video[1][-1], 38., delta=.2)
        self.assertAlmostEqual(excerpt.audio[1][1], 30., delta=.03)
        result = self.analyze(reference, donor, quick=True)
        self.assertEqual(result["scan"]["mode"], "quick", result)
        self.assertAlmostEqual(result["candidate_delay_ms"], -5006, delta=2)
        self.assertEqual(len(result["windows"]), 7)
        full = self.analyze(reference, donor)
        self.assertEqual(full["scan"]["mode"], "full")
        self.assertAlmostEqual(result["candidate_delay_ms"], full["candidate_delay_ms"], delta=1)

    @unittest.skipUnless(shutil.which("mkvmerge"), "MKVToolNix required")
    def test_minor_shifts_need_verification(self):
        reference = self.root / "minor-ref.mkv"
        donor = self.root / "minor-donor.mkv"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x54:r=12:d=126,noise=alls=100:allf=t+u:all_seed=11",
               "-f", "lavfi", "-i", "anoisesrc=sample_rate=48000:duration=126:seed=5",
               "-metadata:s:a:0", "language=jpn", "-c:v", "libx264", "-preset", "ultrafast",
               "-g", 24, "-c:a", "flac", reference)
        ffmpeg("-i", reference, "-filter_complex",
               "[0:a]asplit=3[a][b][c];[a]atrim=0:50,asetpts=PTS-STARTPTS[x];"
               "[b]atrim=49.98:89.98,asetpts=PTS-STARTPTS[y];[c]atrim=90:126,asetpts=PTS-STARTPTS[z];"
               "[x][y][z]concat=n=3:v=0:a=1[eng]",
               "-map", "0:v", "-map", "0:a", "-map", "[eng]", "-c:v", "copy", "-c:a", "flac",
               "-metadata:s:a:0", "language=jpn", "-metadata:s:a:1", "language=eng", donor)
        result = self.analyze(reference, donor)
        self.assertEqual(result["status"], "ready", result)
        self.assertAlmostEqual(result["minor_shifts"]["largest_ms"], 20, delta=1)
        self.assertAlmostEqual(result["recommendation"]["delay_ms"], 0, delta=1)
        self.assertEqual(result["verification"]["tolerance_ms"], 25)
        self.assertNotIn("reason", result)
        unverified = self.analyze(reference, donor, skip_verify=True)
        self.assertEqual(unverified["status"], "needs_review")
        self.assertAlmostEqual(unverified["candidate_delay_ms"], 0, delta=1)

    def test_batch_saves_report_and_checks_path_first(self):
        ref, dub = (self.root / name for name in ("save-ref", "save-donor"))
        ref.mkdir()
        dub.mkdir()
        shutil.copyfile(self.base, ref / "Show.S01E01.mkv")
        shutil.copyfile(self.donor("save"), dub / "Show.S01E01.mkv")
        command = [sys.executable, "-c", "from avsyncr import main; main()",
                   "batch", str(ref), str(dub), "--quiet", "--save"]
        output = self.root / "delays.json"
        done = subprocess.run([*command, str(output)], capture_output=True, text=True, check=True)
        self.assertIn("Extracted ms", done.stdout)
        saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(saved["episodes"][0]["report"]["candidate_delay_ms"], 0)
        for bad in (dub / "Show.S01E01.mkv", self.root / "missing" / "delays.json"):
            failed = subprocess.run([*command, str(bad)], capture_output=True, text=True)
            self.assertEqual(failed.returncode, 1)
            self.assertIn("--save needs", failed.stderr)

    def test_quick_falls_back_and_unsupported_hardware_retries(self):
        result = self.analyze(self.base, self.donor("fallback"), quick=True, hwaccel="invalid-test-backend")
        self.assertEqual(result["status"], "ready", result)
        self.assertTrue(result["scan"]["quick_fallback"])
        self.assertEqual(set(result["scan"]["hardware_fallbacks"]), {"reference", "donor"})

    def test_batch_reports_pairs_and_ambiguity(self):
        ref, dub = (self.root / name for name in ("season-ref", "season-donor"))
        ref.mkdir()
        dub.mkdir()
        shutil.copyfile(self.base, ref / "Show.S01E01.mkv")
        shutil.copyfile(self.donor("batch"), dub / "Show.S01E01.mkv")
        shutil.copyfile(self.base, ref / "Show.S01E05.mkv")
        shutil.copyfile(dub / "Show.S01E01.mkv", dub / "Show.S01E05.mkv")
        (ref / "Show.S01E02.mkv").touch()
        (dub / "Show.S01E02.A.mkv").touch()
        (dub / "Show.S01E02.B.mkv").touch()
        (dub / "Show.S01E03-E04.mkv").touch()
        messages = []
        report = batch(ref, dub, options(jobs=2), emit=messages.append)
        self.assertTrue(any(message.startswith("S01E05: ") for message in messages))
        self.assertEqual([item["status"] for item in report["episodes"]], ["ready", "unpaired", "ready"])
        self.assertEqual(report["episodes"][0]["report"]["candidate_delay_ms"], 0)
        self.assertEqual(len(report["unrecognized"]["donor"]), 1)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            print_batch(report)
        row = next(line for line in text.getvalue().splitlines() if line.startswith("S01E01"))
        self.assertEqual(row.split()[1:4], ["ready", "+0", "+64"])
        self.assertIn("2 ready, 1 unpaired", text.getvalue())

    def test_different_content_is_named(self):
        other = self.root / "other-episode.mkv"
        ffmpeg("-f", "lavfi", "-i", "testsrc=s=160x90:r=24:d=15",
               "-f", "lavfi", "-i", "anoisesrc=sample_rate=48000:duration=15:seed=77",
               "-f", "lavfi", "-i", "anoisesrc=sample_rate=48000:duration=15:seed=78",
               "-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-preset", "ultrafast",
               "-c:a", "aac", "-metadata:s:a:0", "language=jpn", "-metadata:s:a:1", "language=eng", other)
        result = self.analyze(self.base, other)
        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(result.get("content_mismatch"), result.get("reason"))

    def test_progress_keeps_json_stdout_clean(self):
        donor = self.donor("progress")
        command = [sys.executable, "-c", "from avsyncr import main; main()",
                   "analyze", str(self.base), str(donor), "--json"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["status"], "ready")
        self.assertIn("Decoding reference audio", result.stderr)
        self.assertIn("00:15 processed", result.stderr)
        self.assertIn("Checked 3/3 time windows", result.stderr)
        quiet = subprocess.run([*command, "--quiet"], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(quiet.stdout)["status"], "ready")
        self.assertEqual(quiet.stderr, "")

    @unittest.skipUnless(all(map(shutil.which, ("eac3to", "mkvmerge", "mkvextract"))),
                         "eac3to and MKVToolNix required")
    def test_prepare_preserves_ac3_packets(self):
        donor = self.donor("physical-ac3", lead_ms=75)
        result = self.analyze(self.base, donor, physical=True)
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(result["recommendation"]["shift_ms"], 64)
        path = self.root / "ac3.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        output = self.root / "prepared.ac3"
        manifest = prepare(path, output)
        self.assertEqual(manifest["residual_delay_ms"], 11)
        self.assertTrue(output.is_file())
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare(path, output)

    @unittest.skipUnless(all(map(shutil.which, ("eac3to", "mkvmerge", "mkvextract"))),
                         "eac3to and MKVToolNix required")
    def test_prepare_trims_quiet_eac3_packet_prefix(self):
        donor = self.root / "advance.mkv"
        ffmpeg("-itsoffset", "0.064", "-i", self.base, "-f", "lavfi", "-i",
               "anoisesrc=sample_rate=48000:duration=15:seed=19",
               "-map", "0:v", "-map", "0:a", "-map", "1:a", "-c:v", "copy",
               "-c:a:0", "aac", "-c:a:1", "eac3", "-metadata:s:a:1", "language=eng",
               "-filter:a:1", "adelay=96:all=1,asetpts=PTS+256/48000/TB", donor)
        timestamp = self.analyze(self.base, donor)
        self.assertEqual(timestamp["status"], "ready", timestamp)
        self.assertIs(timestamp["lead_in"]["quiet"], True)
        json.dumps(timestamp, allow_nan=False)
        self.assertEqual(timestamp["lead_in"]["accepted"], "silent")
        loud_donor = self.root / "loud-lead.mkv"
        ffmpeg("-itsoffset", "0.3", "-i", self.base, "-f", "lavfi", "-i",
               "anoisesrc=sample_rate=48000:duration=15:seed=19",
               "-map", "0:v", "-map", "0:a", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
               "-metadata:s:a:1", "language=eng", loud_donor)
        loud = self.analyze(self.base, loud_donor, skip_verify=True)
        self.assertEqual(loud["status"], "needs_review", loud)
        self.assertIn("not silent", loud["reason"])
        result = self.analyze(self.base, donor, physical=True)
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(result["recommendation"]["shift_ms"], -64)
        path = self.root / "eac3.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        self.assertEqual(prepare(path, self.root / "prepared.eac3")["residual_delay_ms"], 0)

    def test_prepare_flac(self):
        donor = self.donor("flac", codec="flac")
        result = self.analyze(self.base, donor, physical=True)
        self.assertEqual(result["status"], "ready", result)
        path = self.root / "flac.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        output = self.root / "prepared.flac"
        self.assertEqual(prepare(path, output)["residual_delay_ms"], 0)


if __name__ == "__main__":
    unittest.main()
