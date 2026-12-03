"""MouthSpriteExtractor: track lookup, unreadable frames and the position cluster."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import motionpngtuber.mouth_sprite_extractor as mse
from motionpngtuber.mouth_sprite_extractor import (
    MouthSpriteExtractor,
    MouthTypeSelection,
    find_stable_position_cluster,
)


def _brute_force_cluster(centers: np.ndarray, valid: np.ndarray, distance_threshold: float) -> np.ndarray:
    """The O(N^2) version this replaced: count the neighbours of every frame."""
    valid_indices = np.where(valid)[0]
    if len(valid_indices) < 5:
        return valid.copy()
    vc = centers[valid_indices]
    counts = [int(np.sum(np.linalg.norm(vc - c, axis=1) <= distance_threshold)) for c in vc]
    best = vc[int(np.argmax(counts))]
    mask = np.zeros(len(centers), dtype=bool)
    mask[valid_indices[np.linalg.norm(vc - best, axis=1) <= distance_threshold]] = True
    return mask


def _write_video(path: str, frames: int, size: tuple[int, int] = (64, 48)) -> None:
    w, h = size
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    try:
        for i in range(frames):
            writer.write(np.full((h, w, 3), (i * 20) % 255, np.uint8))
    finally:
        writer.release()


def _write_track(path: str, frames: int, size: tuple[int, int] = (64, 48)) -> None:
    w, h = size
    quad = np.array([[20, 15], [44, 15], [44, 33], [20, 33]], np.float32)
    np.savez(
        path,
        quad=np.repeat(quad[None], frames, axis=0),
        valid=np.ones(frames, np.uint8),
        w=np.int32(w),
        h=np.int32(h),
    )


class StablePositionClusterTests(unittest.TestCase):
    def test_same_cluster_as_counting_every_pair(self):
        rng = np.random.default_rng(0)
        for n, spread in ((300, 20.0), (2000, 20.0), (2000, 80.0)):
            centers = (rng.normal(0.0, spread, (n, 2)) + 500.0).astype(np.float32)
            valid = rng.random(n) > 0.1
            np.testing.assert_array_equal(
                find_stable_position_cluster(centers, valid, 50.0),
                _brute_force_cluster(centers, valid, 50.0),
            )

    def test_points_exactly_on_the_threshold_count(self):
        # (30, 40) apart is exactly 50
        grid = np.array([[x, y] for x in range(0, 200, 10) for y in range(0, 200, 10)], np.float32)
        valid = np.ones(len(grid), bool)
        np.testing.assert_array_equal(
            find_stable_position_cluster(grid, valid, 50.0),
            _brute_force_cluster(grid, valid, 50.0),
        )

    def test_few_valid_frames_are_all_used(self):
        centers = np.zeros((10, 2), np.float32)
        valid = np.zeros(10, bool)
        valid[[1, 4, 7]] = True
        np.testing.assert_array_equal(find_stable_position_cluster(centers, valid, 50.0), valid)


class ExtractorFileTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.video = os.path.join(self.dir, "clip.avi")
        _write_video(self.video, 12)

    def test_missing_explicit_track_is_an_error_not_a_fallback(self):
        # mouth_track.npz next to the video must not replace the one asked for
        _write_track(os.path.join(self.dir, "mouth_track.npz"), 12)
        ex = MouthSpriteExtractor(self.video, os.path.join(self.dir, "typo_track.npz"))
        with self.assertRaises(FileNotFoundError):
            ex.analyze()

    def test_track_next_to_the_video_is_found_when_none_is_given(self):
        _write_track(os.path.join(self.dir, "mouth_track.npz"), 12)
        calibrated = os.path.join(self.dir, "mouth_track_calibrated.npz")
        _write_track(calibrated, 12)
        self.assertEqual(MouthSpriteExtractor(self.video)._find_track_path(), calibrated)

    def test_unreadable_frame_is_an_error_and_writes_nothing(self):
        track = os.path.join(self.dir, "mouth_track.npz")
        _write_track(track, 12)
        ex = MouthSpriteExtractor(self.video, track)
        ex.analyze()
        # "u" points past the end of the 12-frame video, as when the track is
        # longer than what the video can give
        sel = ex.selection.as_dict()
        ex.selection = MouthTypeSelection(
            open_idx=sel["open"], closed_idx=sel["closed"], half_idx=sel["half"], e_idx=sel["e"], u_idx=40,
        )
        first = ex.mouth_frames[0]
        ex.mouth_frames.append(mse.MouthFrameInfo(
            frame_idx=40, quad=first.quad, center=first.center,
            width=first.width, height=first.height, confidence=1.0, valid=True,
        ))
        out_dir = os.path.join(self.dir, "mouth")
        with self.assertRaisesRegex(RuntimeError, r"u \(frame 40\)"):
            ex.extract_sprites(out_dir)
        self.assertFalse(os.path.exists(out_dir))

    def test_all_frames_readable_writes_five_sprites(self):
        track = os.path.join(self.dir, "mouth_track.npz")
        _write_track(track, 12)
        ex = MouthSpriteExtractor(self.video, track)
        ex.analyze()
        saved = ex.extract_sprites(os.path.join(self.dir, "mouth"))
        self.assertEqual(sorted(saved), ["closed", "e", "half", "open", "u"])

    def test_gui_analysis_skips_the_unused_mouth_selection(self):
        track = os.path.join(self.dir, "mouth_track.npz")
        _write_track(track, 12)
        ex = MouthSpriteExtractor(self.video, track)
        with mock.patch.object(mse, "find_stable_position_cluster") as cluster:
            ex.analyze(select_mouths=False)
        cluster.assert_not_called()
        self.assertEqual(len(ex.mouth_frames), 12)
        self.assertIsNone(ex.selection)


if __name__ == "__main__":
    unittest.main()
