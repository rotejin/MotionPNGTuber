"""Does the track belong to the video it is used with?

Tracks are saved per folder (mouth_track.npz), so with two videos in one folder the
other video's track could be used without a word: the mouth went to the wrong place,
and the eraser cut the video to the shorter track.  Now there is a warning.
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import erase_mouth_offline
from motionpngtuber.track_check import track_video_mismatch_warning


def _video(path: str, frames: int, w: int = 96, h: int = 72) -> str:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    assert writer.isOpened()
    for _ in range(frames):
        frame = np.full((h, w, 3), (180, 200, 230), np.uint8)
        cv2.ellipse(frame, (w // 2, h // 2 + 4), (12, 6), 0, 0, 360, (40, 40, 160), -1)
        writer.write(frame)
    writer.release()
    return path


def _track(path: str, frames: int, w: int = 96, h: int = 72) -> str:
    quad = np.array([[34, 32], [62, 32], [62, 48], [34, 48]], np.float32)
    np.savez(path, quad=np.tile(quad, (frames, 1, 1)), valid=np.ones(frames, np.uint8),
             w=np.int32(w), h=np.int32(h))
    return path


class TrackVideoMismatchTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.video = _video(os.path.join(self.dir, "clip.mp4"), 40)

    def warning(self, frames: int, w: int = 96, h: int = 72):
        return track_video_mismatch_warning(_track(os.path.join(self.dir, "t.npz"), frames, w, h), self.video)

    def test_the_track_of_this_video(self):
        self.assertIsNone(self.warning(40))
        # the header can say a frame or two more than the video has, and the old
        # eraser dropped the last frame when it kept the audio
        self.assertIsNone(self.warning(38))
        self.assertIsNone(self.warning(42))
        # the same video at another size: the track is scaled
        self.assertIsNone(self.warning(40, 192, 144))

    def test_the_track_of_another_video(self):
        shorter = self.warning(25)
        self.assertIn("25 frames (the video has 40)", shorter)
        self.assertIn("run the tracking again", shorter)
        self.assertIn("120 frames", self.warning(120))
        self.assertIn("a 72x96 picture (the video is 96x72)", self.warning(40, 72, 96))

    def test_nothing_to_compare(self):
        self.assertIsNone(track_video_mismatch_warning(os.path.join(self.dir, "missing.npz"), self.video))
        track = _track(os.path.join(self.dir, "t.npz"), 25)
        self.assertIsNone(track_video_mismatch_warning(track, os.path.join(self.dir, "missing.mp4")))
        np.savez(track, quad=np.zeros((25, 4, 2), np.float32))  # no size: frames only
        self.assertIn("25 frames", track_video_mismatch_warning(track, self.video))


class EraserWarnsAboutAnotherVideosTrackTests(unittest.TestCase):
    def test_eraser_says_the_track_is_of_another_video(self):
        with tempfile.TemporaryDirectory() as d:
            video = _video(os.path.join(d, "clip.mp4"), 40)
            track = _track(os.path.join(d, "mouth_track.npz"), 25)
            argv = ["erase_mouth_offline.py", "--video", video, "--track", track,
                    "--out", os.path.join(d, "out.mp4"), "--coverage", "0.6", "--shading", "none"]
            log = io.StringIO()
            with mock.patch.object(erase_mouth_offline.sys, "argv", argv), contextlib.redirect_stdout(log):
                erase_mouth_offline.main()
            self.assertIn("[warn] the track does not match the video: mouth_track.npz has 25 frames",
                          log.getvalue())


if __name__ == "__main__":
    unittest.main()
