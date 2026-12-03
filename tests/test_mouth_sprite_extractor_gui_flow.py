"""Mouth sprite extractor screen: switching videos while busy, and unreadable candidates."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

import mouth_sprite_extractor_gui as gui
from motionpngtuber.mouth_sprite_extractor import MouthFrameInfo

App = gui.MouthSpriteExtractorApp


class DummyVar:
    def __init__(self, value) -> None:
        self.value = value

    def get(self):
        return self.value

    def set(self, value) -> None:
        self.value = value


class SwitchVideoWhileBusyTests(unittest.TestCase):
    """解析・自動切り抜きの間に動画を選んだら、終わってから切り替える。

    前はすぐに切り替えていたので、動いているワーカーの解析結果が新しい動画に付いたり、
    （self.extractor を消されて）解析エラーになったりし、新しい動画の解析は
    「解析中」のため始まらなかった。
    """

    def make_app(self) -> mock.MagicMock:
        app = mock.MagicMock()
        app.is_analyzing = True
        app._pending_video_path = None
        app.video_path = "a.mp4"
        return app

    def test_switch_waits_for_the_running_work(self):
        app = self.make_app()

        App._set_video(app, "b.mp4")
        App._set_video(app, "c.mp4")  # the last choice wins

        self.assertEqual(app.video_path, "a.mp4")
        app._stop_player.assert_not_called()
        self.assertEqual(app._pending_video_path, "c.mp4")
        app.after.assert_called_once_with(200, app._apply_pending_video)

        App._apply_pending_video(app)  # still busy: look again later
        self.assertEqual(app.after.call_count, 2)
        app._set_video.assert_not_called()

        app.is_analyzing = False
        App._apply_pending_video(app)
        app._set_video.assert_called_once_with("c.mp4")

    def test_switch_when_idle_is_immediate(self):
        app = self.make_app()
        app.is_analyzing = False
        app.player_total_frames = 0

        App._set_video(app, "b.mp4")

        self.assertEqual(app.video_path, "b.mp4")
        self.assertIsNone(app._pending_video_path)
        app._stop_player.assert_called_once()


class UnreadableCandidateTests(unittest.TestCase):
    """割り当てた候補のフレームを読めない時は、出力できる状態にしない。

    前は読めない口形を黙って飛ばし、「プレビュー更新完了」にして出力ボタンを有効に
    していた。出力するとその口形の PNG が無いまま「出力完了」になった。
    """

    def make_app(self, readable: dict[int, bool]) -> mock.MagicMock:
        quad = np.array([[8, 8], [40, 8], [40, 32], [8, 32]], np.float32)
        frames = [
            MouthFrameInfo(
                frame_idx=idx, quad=quad, center=np.array([24, 20], np.float32),
                width=32.0, height=24.0, confidence=1.0, valid=True,
            )
            for idx in readable
        ]
        app = mock.MagicMock()
        app.candidate_frames = frames
        app.unified_size = (32, 24)
        app.preview_sprites = {}
        app.cand_vars = [DummyVar("open"), DummyVar("closed")]
        app.crop_vars = {k: DummyVar(0) for k in ("top", "bottom", "left", "right")}
        app.feather_var = DummyVar(0)
        frame = np.full((48, 64, 3), 128, np.uint8)
        order = list(readable)

        # main reads with VideoCapture.set/read; the frame-patch cache (PR #23)
        # reads with _candidate_patches.  Answer both ways.
        cap = mock.MagicMock()
        pos = {"idx": 0}
        cap.set.side_effect = lambda _prop, value: pos.update(idx=int(value))
        cap.read.side_effect = lambda: (True, frame.copy()) if readable[pos["idx"]] else (False, None)
        app._get_video_capture.return_value = cap
        app._candidate_patches.side_effect = lambda mfs: [
            np.full((24, 32, 3), 128, np.uint8) if readable[mf.frame_idx] else None for mf in mfs
        ]
        self.order = order
        return app

    def run_update(self, app):
        with (
            mock.patch.object(gui, "numpy_to_photoimage", return_value=None),
            mock.patch.object(gui.messagebox, "showwarning") as warn,
        ):
            App._on_update_preview(app)
        return warn

    def test_unreadable_candidate_keeps_output_disabled_and_says_which(self):
        app = self.make_app({10: True, 20: False})

        warn = self.run_update(app)

        warn.assert_called_once()
        self.assertIn("closed（候補2 / F:20）", warn.call_args.args[1])
        self.assertEqual(sorted(app.preview_sprites), ["open"])
        app.output_btn.configure.assert_not_called()
        app._set_preview_state_code.assert_called_with("dirty")

    def test_all_readable_enables_output(self):
        app = self.make_app({10: True, 20: True})

        warn = self.run_update(app)

        warn.assert_not_called()
        self.assertEqual(sorted(app.preview_sprites), ["closed", "open"])
        app.output_btn.configure.assert_called_with(state=gui.tk.NORMAL)
        app._set_preview_state_code.assert_called_with("ready")


if __name__ == "__main__":
    unittest.main()
