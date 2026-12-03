"""erase_mouth_offline.py with --debug, with and without --keep-audio.

Before, the debug images were saved through the same variable as the output video
(out_path), so --out was never written and the last frame_*.png was overwritten with
the MP4. With --keep-audio (what the GUI uses through auto_erase_mouth.py) the
low-quality warning and metrics.json were skipped, because they sat in the else branch.
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import erase_mouth_offline

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _head(path: str, size: int = 12) -> bytes:
    with open(path, "rb") as f:
        return f.read(size)


class EraseDebugOutputTests(unittest.TestCase):
    W, H, N = 160, 120, 130  # 130 frames: debug frames 0 and 120

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.video = os.path.join(self.dir, "clip.mp4")
        writer = cv2.VideoWriter(self.video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (self.W, self.H))
        self.assertTrue(writer.isOpened())
        for _ in range(self.N):
            frame = np.full((self.H, self.W, 3), (180, 200, 230), np.uint8)
            cv2.ellipse(frame, (80, 70), (18, 8), 0, 0, 360, (40, 40, 160), -1)
            writer.write(frame)
        writer.release()
        quad = np.array([[60, 60], [100, 60], [100, 80], [60, 80]], np.float32)
        valid = np.ones(self.N, np.uint8)
        valid[: int(self.N * 0.3)] = 0  # valid rate 0.70: below the 0.80 warning line
        self.track = os.path.join(self.dir, "mouth_track.npz")
        np.savez(self.track, quad=np.tile(quad, (self.N, 1, 1)), valid=valid,
                 w=np.int32(self.W), h=np.int32(self.H))

    def erase(self, *extra: str) -> tuple[int, str, str, str]:
        case = tempfile.mkdtemp(dir=self.dir)
        out = os.path.join(case, "out.mp4")
        debug = os.path.join(case, "debug")
        argv = ["erase_mouth_offline.py", "--video", self.video, "--track", self.track, "--out", out,
                "--debug", debug, "--coverage", "0.6", "--shading", "none", *extra]
        log = io.StringIO()
        with (
            mock.patch.object(erase_mouth_offline.sys, "argv", argv),
            # The test clip has no audio track; muxing fails and the silent video is kept.
            mock.patch.object(erase_mouth_offline, "mux_audio_ffmpeg", return_value=False),
            contextlib.redirect_stdout(log),
        ):
            rc = erase_mouth_offline.main()
        return rc, out, debug, log.getvalue()

    def test_debug_writes_the_video_and_keeps_the_debug_images(self):
        for extra in ((), ("--keep-audio",)):
            with self.subTest(extra=extra):
                rc, out, debug, log = self.erase(*extra)
                self.assertEqual(rc, 0, log)
                self.assertTrue(os.path.isfile(out), log)
                self.assertEqual(_head(out)[4:8], b"ftyp")
                for name in ("frame_000000.png", "frame_000120.png", "mask_ring.png", "ref_patch.png"):
                    self.assertEqual(_head(os.path.join(debug, name), 8), PNG_SIGNATURE, name)
                self.assertFalse([f for f in os.listdir(debug) if ".bak." in f])

    def test_warning_and_metrics_also_with_keep_audio(self):
        for extra in ((), ("--keep-audio",)):
            with self.subTest(extra=extra):
                rc, _out, debug, log = self.erase(*extra)
                self.assertEqual(rc, 0, log)
                self.assertIn("valid_rate is low (0.70)", log)
                self.assertTrue(os.path.isfile(os.path.join(debug, "metrics.json")))


class _ReadStopsAt:
    """cv2.VideoCapture that cannot read past frame ``stop`` (a damaged video)."""

    real = cv2.VideoCapture

    def __init__(self, stop: int):
        self.stop = stop

    def __call__(self, *args, **kwargs):
        outer = self
        cap = outer.real(*args, **kwargs)

        class Capture:
            def read(self):
                if cap.get(cv2.CAP_PROP_POS_FRAMES) >= outer.stop:
                    return False, None
                return cap.read()

            def __getattr__(self, name):
                return getattr(cap, name)

        return Capture()


class EraseOutputSafetyTests(unittest.TestCase):
    W, H, N = 96, 72, 40

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.video = os.path.join(self.dir, "clip.mp4")
        writer = cv2.VideoWriter(self.video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (self.W, self.H))
        for _ in range(self.N):
            frame = np.full((self.H, self.W, 3), (180, 200, 230), np.uint8)
            cv2.ellipse(frame, (48, 40), (12, 6), 0, 0, 360, (40, 40, 160), -1)
            writer.write(frame)
        writer.release()
        quad = np.array([[34, 32], [62, 32], [62, 48], [34, 48]], np.float32)
        self.track = os.path.join(self.dir, "mouth_track.npz")
        np.savez(self.track, quad=np.tile(quad, (self.N, 1, 1)), valid=np.ones(self.N, np.uint8),
                 w=np.int32(self.W), h=np.int32(self.H))

    def erase(self, out: str, *extra: str, mux=None, capture=None) -> tuple[int, str]:
        argv = ["erase_mouth_offline.py", "--video", self.video, "--track", self.track, "--out", out,
                "--coverage", "0.6", "--shading", "none", *extra]
        log = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(erase_mouth_offline.sys, "argv", argv))
            stack.enter_context(contextlib.redirect_stdout(log))
            stack.enter_context(mock.patch.object(
                erase_mouth_offline, "mux_audio_ffmpeg", side_effect=mux or (lambda *_a, **_k: False)))
            if capture is not None:
                stack.enter_context(mock.patch.object(erase_mouth_offline.cv2, "VideoCapture", capture))
            rc = erase_mouth_offline.main()
        return rc, log.getvalue()

    def test_in_place_with_keep_audio_takes_the_audio_before_the_backup(self):
        # Before, the input was renamed to *.bak.* first, so ffmpeg found no input to
        # take the audio from, and the silent video replaced it.
        seen = {}

        def fake_mux(video_no_audio, src_video, out_path, duration=None):
            seen["src_exists"] = os.path.isfile(src_video)
            seen["duration"] = duration
            seen["writes_input"] = os.path.abspath(out_path) == os.path.abspath(src_video)
            with open(video_no_audio, "rb") as f, open(out_path, "wb") as g:
                g.write(f.read() + b"AUDIO")
            return True

        rc, log = self.erase(self.video, "--keep-audio", mux=fake_mux)

        self.assertEqual(rc, 0, log)
        self.assertAlmostEqual(seen.pop("duration"), self.N / 30.0)  # the length of the written video
        self.assertEqual(seen, {"src_exists": True, "writes_input": False})
        with open(self.video, "rb") as f:
            self.assertTrue(f.read().endswith(b"AUDIO"), log)
        self.assertEqual(len([n for n in os.listdir(self.dir) if ".bak." in n]), 1)
        self.assertIn("wrote (with audio)", log)

    def test_unreadable_frames_fail_without_writing(self):
        # the video stops being readable at frame 25 of 40
        out = os.path.join(self.dir, "out.mp4")
        for extra in ((), ("--keep-audio",)):
            with self.subTest(extra=extra):
                rc, log = self.erase(out, *extra, capture=_ReadStopsAt(25))
                self.assertEqual(rc, 1, log)
                self.assertIn("could read only 25 of 40 frames", log)
                self.assertFalse(os.path.exists(out))

    def test_unreadable_frames_leave_the_input_alone_in_place(self):
        with open(self.video, "rb") as f:
            before = f.read()
        rc, log = self.erase(self.video, capture=_ReadStopsAt(25))
        self.assertEqual(rc, 1, log)
        with open(self.video, "rb") as f:
            self.assertEqual(f.read(), before)
        self.assertFalse([n for n in os.listdir(self.dir) if ".bak." in n])

    def test_old_track_with_no_positions_past_the_readable_frames_still_erases(self):
        # Older tracking made the track as long as the video header said and left the
        # frames it could not read without a mouth position (valid=0).  For a video whose
        # header says more frames than it has, the eraser wrote the frames it could read
        # and succeeded; it still does, and says why.
        quad = np.array([[34, 32], [62, 32], [62, 48], [34, 48]], np.float32)
        valid = np.ones(self.N, np.uint8)
        valid[32:] = 0
        np.savez(self.track, quad=np.tile(quad, (self.N, 1, 1)), valid=valid,
                 w=np.int32(self.W), h=np.int32(self.H))
        out = os.path.join(self.dir, "out.mp4")

        rc, log = self.erase(out, capture=_ReadStopsAt(32))

        self.assertEqual(rc, 0, log)
        self.assertIn("the video is taken to end there", log)
        cap = cv2.VideoCapture(out)
        try:
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 32)
        finally:
            cap.release()

        # mouth positions after the frames that can be read: still an error
        valid[30:] = 1
        np.savez(self.track, quad=np.tile(quad, (self.N, 1, 1)), valid=valid,
                 w=np.int32(self.W), h=np.int32(self.H))
        os.remove(out)
        rc, log = self.erase(out, capture=_ReadStopsAt(32))
        self.assertEqual(rc, 1, log)
        self.assertFalse(os.path.exists(out))



@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
class MuxAudioKeepsEveryFrameTests(unittest.TestCase):
    """With --keep-audio, the last frame of the video was dropped.

    The audio is re-encoded to AAC, which often ends a few milliseconds before the
    video; -shortest then cut the video as well, so a loop lost its last frame (a jump
    where it starts again).  The output now has the length of the written video.
    """

    FPS, N = 25, 50  # 2.0 s

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.video = os.path.join(self.dir, "no_audio.mp4")
        writer = cv2.VideoWriter(self.video, cv2.VideoWriter_fourcc(*"mp4v"), float(self.FPS), (64, 48))
        self.assertTrue(writer.isOpened())
        for i in range(self.N):
            writer.write(np.full((48, 64, 3), i * 4, np.uint8))
        writer.release()

    def source_with_audio(self, seconds: float) -> str:
        path = os.path.join(self.dir, f"source_{seconds}.mkv")
        subprocess.run(
            [shutil.which("ffmpeg"), "-v", "error", "-y",
             "-f", "lavfi", "-i", f"testsrc=size=64x48:rate={self.FPS}:duration=2",
             "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
             "-c:v", "mpeg4", "-c:a", "pcm_s16le", path],
            check=True, capture_output=True,
        )
        return path

    def mux(self, audio_seconds: float) -> str:
        out = os.path.join(self.dir, f"out_{audio_seconds}.mp4")
        ok = erase_mouth_offline.mux_audio_ffmpeg(
            self.video, self.source_with_audio(audio_seconds), out, duration=self.N / self.FPS,
        )
        self.assertTrue(ok)
        return out

    @staticmethod
    def frames(path: str) -> int:
        cap = cv2.VideoCapture(path)
        n = 0
        while cap.read()[0]:
            n += 1
        cap.release()
        return n

    def test_audio_a_little_shorter_than_the_video_keeps_the_last_frame(self):
        self.assertEqual(self.frames(self.mux(1.99)), self.N)

    def test_longer_audio_does_not_make_the_video_longer(self):
        out = self.mux(3.0)
        self.assertEqual(self.frames(out), self.N)
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out],
                check=True, capture_output=True, text=True,
            )
            self.assertLess(float(probe.stdout), self.N / self.FPS + 0.05)

if __name__ == "__main__":
    unittest.main()
