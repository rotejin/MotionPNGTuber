"""Focused regression tests for mouth_track_gui.app helper methods."""
from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from mouth_track_gui.app import App
from mouth_track_gui.actions import ActionPlan, ActionStep
from mouth_track_gui.runner import RunResult


class DummyVar:
    def __init__(self, value: str = "") -> None:
        self.value = value

    def get(self) -> str:
        return self.value

    def set(self, value: str) -> None:
        self.value = value


class DummyCombo:
    def __init__(self) -> None:
        self.values = ()
        self.bound = None

    def __setitem__(self, key: str, value) -> None:
        if key == "values":
            self.values = tuple(value)

    def bind(self, _event: str, callback) -> None:
        self.bound = callback


class AppHelperRegressionTests(unittest.TestCase):
    def test_resolve_mouth_root_autofill_uses_post_setter(self):
        fake = SimpleNamespace(
            mouth_dir_var=DummyVar(""),
            _guess_mouth_dir=lambda: "C:/tmp/mouth",
            _post_set_mouth_dir=mock.Mock(),
            _show_error=mock.Mock(),
        )

        with mock.patch("mouth_track_gui.app.validate_existing_dir", return_value=("C:/tmp/mouth", "")):
            path = App._resolve_mouth_root(fake, auto_fill=True)

        self.assertEqual(path, "C:/tmp/mouth")
        fake._post_set_mouth_dir.assert_called_once_with("C:/tmp/mouth")
        fake._show_error.assert_not_called()

    def test_resolve_character_for_action_posts_single_choice(self):
        fake = SimpleNamespace(
            mouth_dir_var=DummyVar("C:/tmp/mouth"),
            character_var=DummyVar(""),
            _post_set_character=mock.Mock(),
            _show_error=mock.Mock(),
        )

        with mock.patch("mouth_track_gui.app.is_emotion_level_mouth_root", return_value=False):
            with mock.patch("mouth_track_gui.app.list_character_dirs", return_value=["tomari"]):
                character = App._resolve_character_for_action(fake)

        self.assertEqual(character, "tomari")
        fake._post_set_character.assert_called_once_with("tomari", persist=True)
        fake._show_error.assert_not_called()

    def test_refresh_audio_devices_restores_audio_device_spec(self):
        fake = SimpleNamespace(
            audio_device_var=DummyVar(31),
            audio_device_spec_var=DummyVar("pa:alsa_input.test"),
            audio_device_menu_var=DummyVar(""),
            cmb_audio=DummyCombo(),
        )
        devices = [
            {"spec": "sd:3", "index": 3, "display": "3: USB Mic"},
            {"spec": "pa:alsa_input.test", "index": None, "display": "pa:alsa_input.test  (via pulse)"},
        ]
        with mock.patch("mouth_track_gui.app.list_input_devices", return_value=devices):
            App._refresh_audio_devices(fake, init=False)

        self.assertEqual(fake.audio_device_menu_var.get(), "pa:alsa_input.test  (via pulse)")
        self.assertEqual(fake.audio_device_spec_var.get(), "pa:alsa_input.test")

    def test_refresh_audio_devices_saves_audio_device_spec_on_select(self):
        fake = SimpleNamespace(
            audio_device_var=DummyVar(0),
            audio_device_spec_var=DummyVar(""),
            audio_device_menu_var=DummyVar(""),
            cmb_audio=DummyCombo(),
            _save_session=mock.Mock(),
        )
        devices = [
            {"spec": "sd:3", "index": 3, "display": "3: USB Mic"},
            {"spec": "pa:alsa_input.test", "index": None, "display": "pa:alsa_input.test  (via pulse)"},
        ]
        with mock.patch("mouth_track_gui.app.list_input_devices", return_value=devices):
            App._refresh_audio_devices(fake, init=False)
            fake.audio_device_menu_var.set("pa:alsa_input.test  (via pulse)")
            assert fake.cmb_audio.bound is not None
            fake.cmb_audio.bound()

        self.assertEqual(fake.audio_device_spec_var.get(), "pa:alsa_input.test")
        fake._save_session.assert_called_with({"audio_device_spec": "pa:alsa_input.test"})

    def test_save_session_logs_warning_when_persistence_fails(self):
        fake = SimpleNamespace(log=mock.Mock())

        with mock.patch("mouth_track_gui.app.save_session", return_value=False):
            ok = App._save_session(fake, {"video": "loop.mp4"})

        self.assertFalse(ok)
        fake.log.assert_called_once()
        self.assertIn("セッション保存に失敗", fake.log.call_args.args[0])

    def test_execute_plan_treats_stopped_result_as_non_error(self):
        fake = SimpleNamespace(
            _save_session=mock.Mock(return_value=True),
            _progress_begin=mock.Mock(),
            _progress_step=mock.Mock(),
            log=mock.Mock(),
            runner=SimpleNamespace(
                soft_requested=False,
                run_stream=mock.Mock(return_value=RunResult(returncode=130, was_stopped=True)),
            ),
            _show_error=mock.Mock(),
            _run_post_action=mock.Mock(),
            stop_mode="soft",
        )
        plan = ActionPlan(
            name="解析/キャリブ",
            steps=(ActionStep(cmd=["python"], label="解析", progress_label="解析"),),
            post_actions=(mock.Mock(),),
            completion_msg="完了",
        )

        rc = App._execute_plan(fake, plan)

        self.assertEqual(rc, 130)
        fake._show_error.assert_not_called()
        fake._run_post_action.assert_not_called()
        self.assertTrue(any("停止しました" in c.args[0] for c in fake.log.call_args_list))

    def test_execute_plan_late_stop_after_success_keeps_current_step_complete(self):
        fake = SimpleNamespace(
            _save_session=mock.Mock(return_value=True),
            _progress_begin=mock.Mock(),
            _progress_step=mock.Mock(),
            log=mock.Mock(),
            runner=SimpleNamespace(
                soft_requested=True,
                run_stream=mock.Mock(
                    return_value=RunResult(
                        returncode=0, was_stopped=False, stop_requested=True,
                    ),
                ),
            ),
            _show_error=mock.Mock(),
            _run_post_action=mock.Mock(),
            stop_mode="soft",
        )
        plan = ActionPlan(
            name="解析/キャリブ",
            steps=(
                ActionStep(cmd=["python"], label="解析", progress_label="解析"),
                ActionStep(
                    cmd=["python"], label="キャリブ", progress_label="キャリブ",
                    skip_on_stop=True,
                ),
            ),
            post_actions=(mock.Mock(),),
            completion_msg="完了",
        )

        rc = App._execute_plan(fake, plan)

        self.assertEqual(rc, 0)
        fake.runner.run_stream.assert_called_once()
        fake._show_error.assert_not_called()
        fake._run_post_action.assert_not_called()
        self.assertTrue(
            any(
                call.args == (1, "解析完了 (1/2)")
                for call in fake._progress_step.call_args_list
            ),
        )
        self.assertTrue(
            any("停止予約のため、キャリブ以降をスキップします。" in c.args[0] for c in fake.log.call_args_list),
        )
        self.assertFalse(
            any("停止しました。" in c.args[0] for c in fake.log.call_args_list),
        )

    def test_finalize_live_run_result_shows_error_on_nonzero_exit(self):
        fake = SimpleNamespace(
            log=mock.Mock(),
            _progress_step=mock.Mock(),
            _show_error=mock.Mock(),
            stop_mode="none",
        )

        App._finalize_live_run_result(fake, RunResult(returncode=42, was_stopped=False))

        fake._progress_step.assert_called_with(1, "ライブ異常終了")
        fake._show_error.assert_called_once()
        self.assertIn("rc=42", fake._show_error.call_args.args[1])

    def test_finalize_live_run_result_late_stop_after_success_keeps_live_finished(self):
        fake = SimpleNamespace(
            log=mock.Mock(),
            _progress_step=mock.Mock(),
            _show_error=mock.Mock(),
            stop_mode="soft",
        )

        App._finalize_live_run_result(
            fake,
            RunResult(returncode=0, was_stopped=False, stop_requested=True),
        )

        fake._progress_step.assert_called_with(1, "ライブ終了")
        fake._show_error.assert_not_called()

    def test_finalize_live_run_result_late_stop_after_failure_still_reports_error(self):
        fake = SimpleNamespace(
            log=mock.Mock(),
            _progress_step=mock.Mock(),
            _show_error=mock.Mock(),
            stop_mode="soft",
        )

        App._finalize_live_run_result(
            fake,
            RunResult(returncode=42, was_stopped=False, stop_requested=True),
        )

        fake._progress_step.assert_called_with(1, "ライブ異常終了")
        fake._show_error.assert_called_once()
        self.assertIn("rc=42", fake._show_error.call_args.args[1])

    def test_export_browser_assets_logs_json_only_when_ffmpeg_missing(self):
        with tempfile.TemporaryDirectory() as td:
            mouthless = os.path.join(td, "loop_mouthless.mp4")
            calib = os.path.join(td, "mouth_track_calibrated.npz")
            with open(mouthless, "wb") as f:
                f.write(b"video")
            import numpy as np
            np.savez_compressed(calib, fps=np.float32(30.0))

            fake = SimpleNamespace(log=mock.Mock(), _run_cmd_stream=mock.Mock(return_value=0))

            def fake_convert(_npz_path, out_dir):
                out_path = os.path.join(str(out_dir), "mouth_track.json")
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write("{}")
                return out_path

            with (
                mock.patch("mouth_track_gui.app.shutil.which", return_value=None),
                mock.patch("convert_npz_to_json.convert_npz_to_json", side_effect=fake_convert),
            ):
                App._export_browser_assets(fake, mouthless, calib)

        joined = "\n".join(call.args[0] for call in fake.log.call_args_list)
        self.assertIn("mouth_track.json", joined)
        self.assertIn("ffmpegが見つからないためH.264変換をスキップします", joined)
        self.assertIn("利用可能ファイル", joined)


class PickMouthDirSessionTests(unittest.TestCase):
    """mouth フォルダを選び直しても、背景の口消し動画（session の video）を元の動画に戻さない。

    戻すと ③ ライブ実行が口の残った元の動画で動き、口が二重になる。
    """

    def setUp(self) -> None:
        import mouth_track_gui.state as state

        self.state = state
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(state, "LAST_SESSION_FILE", os.path.join(self.tmp.name, "session.json"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.source = os.path.join(self.tmp.name, "clip.mp4")
        self.mouthless = os.path.join(self.tmp.name, "clip_mouthless.mp4")
        self.mouth_dir = os.path.join(self.tmp.name, "mouth")

    def pick_mouth_dir(self, video: str) -> dict:
        fake = SimpleNamespace(
            video_var=DummyVar(video),
            mouth_dir_var=DummyVar(""),
            coverage_var=DummyVar(0.6),
            pad_var=DummyVar(2.1),
            audio_device_var=DummyVar(3),
            audio_device_spec_var=DummyVar("sd:3"),
            character_var=DummyVar("Default"),
            emotion_preset_var=DummyVar("標準"),
            emotion_hud_var=DummyVar(False),
            _refresh_characters=mock.Mock(),
            log=mock.Mock(),
        )
        fake._save_session = lambda payload: App._save_session(fake, payload)
        with mock.patch("mouth_track_gui.app.filedialog.askdirectory", return_value=self.mouth_dir):
            App.on_pick_mouth_dir(fake)
        fake.log.assert_not_called()
        return self.state.load_session()

    def test_keeps_mouthless_background_after_erase_step(self):
        # ② 口消し動画生成の後の session（video=口消し動画、source_video=元の動画）
        self.state.save_session({"video": self.mouthless, "source_video": self.source})

        sess = self.pick_mouth_dir(self.source)

        self.assertEqual(sess["video"], self.mouthless)
        self.assertEqual(sess["source_video"], self.source)
        self.assertEqual(sess["mouth_dir"], self.mouth_dir)
        self.assertEqual(sess["character"], "Default")

    def test_new_video_typed_into_the_field_replaces_both(self):
        # 動画の欄を別の動画に書き換えた後は、前の動画の口消し動画を背景に残さない
        self.state.save_session({"video": self.mouthless, "source_video": self.source})
        other = os.path.join(self.tmp.name, "other.mp4")

        sess = self.pick_mouth_dir(other)

        self.assertEqual(sess["video"], other)
        self.assertEqual(sess["source_video"], other)
        self.assertEqual(sess["mouth_dir"], self.mouth_dir)

    def test_older_session_without_source_video_is_left_as_is(self):
        # source_video が無い古い session は、GUI も video を元の動画として表示している
        self.state.save_session({"video": self.source})

        sess = self.pick_mouth_dir(self.source)

        self.assertEqual(sess["video"], self.source)
        self.assertNotIn("source_video", sess)

    def test_empty_session_and_empty_video(self):
        sess = self.pick_mouth_dir("")

        self.assertEqual(sess["mouth_dir"], self.mouth_dir)
        self.assertNotIn("video", sess)

    def test_same_video_path(self):
        from mouth_track_gui.app import _same_video_path

        self.assertTrue(_same_video_path(self.source, os.path.abspath(self.source)))
        self.assertTrue(_same_video_path(f"  {self.source}  ", self.source))
        self.assertTrue(_same_video_path("", None))
        self.assertFalse(_same_video_path("", self.source))
        self.assertFalse(_same_video_path(self.source, self.mouthless))


class LiveBackgroundTests(unittest.TestCase):
    """③ ライブ実行の背景動画とトラックは、同じ動画（動画の欄）から決める。

    前は背景を session の video（前に ② をした動画の口消し動画）から、トラックを
    動画の欄の動画のフォルダから読んでいた。欄に別の動画を打ち込むと、別々の動画の
    背景とトラックで動き、口の位置が合わなかった。
    """

    def setUp(self) -> None:
        import mouth_track_gui.state as state

        self.state = state
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(state, "LAST_SESSION_FILE", os.path.join(tmp.name, "session.json"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = tmp.name
        self.a = self.make_video("a", "clip_a.mp4", mouthless=True)
        self.b = self.make_video("b", "clip_b.mp4", mouthless=False)
        self.mouth_dir = os.path.join(self.root, "mouth")
        os.mkdir(self.mouth_dir)

    def make_video(self, folder: str, name: str, *, mouthless: bool) -> str:
        d = os.path.join(self.root, folder)
        os.mkdir(d)
        paths = [os.path.join(d, name), os.path.join(d, "mouth_track.npz")]
        if mouthless:
            paths.append(os.path.join(d, name.replace(".mp4", "_mouthless.mp4")))
        for path in paths:
            with open(path, "wb") as f:
                f.write(b"x")
        return paths[0]

    @staticmethod
    def mouthless(video: str) -> str:
        return video.replace(".mp4", "_mouthless.mp4")

    def test_resolve_live_background(self):
        from mouth_track_gui.app import _resolve_live_background

        after_erase = {"video": self.mouthless(self.a), "source_video": self.a}
        # 同じ動画: session の背景（② の口消し動画）
        self.assertEqual(_resolve_live_background(after_erase, self.a), (self.mouthless(self.a), True))
        # 欄が別の動画で、その口消し動画が無い: その動画そのもの（前の動画の口消し動画は使わない）
        self.assertEqual(_resolve_live_background(after_erase, self.b), (self.b, False))
        # 欄が別の動画で、その口消し動画がある: その口消し動画
        self.assertEqual(
            _resolve_live_background({"video": self.b, "source_video": self.b}, self.a),
            (self.mouthless(self.a), False),
        )
        # source_video が無い古い session
        self.assertEqual(_resolve_live_background({"video": self.a}, self.a), (self.a, True))
        self.assertEqual(_resolve_live_background({}, self.b), (self.b, False))

    def run_live(self, field_video: str) -> tuple[dict, mock.Mock]:
        fake = mock.MagicMock()
        fake.video_var = DummyVar(field_video)
        fake.mouth_dir_var = DummyVar(self.mouth_dir)
        fake.character_var = DummyVar("")
        fake.audio_device_var = DummyVar(0)
        fake.audio_device_spec_var = DummyVar("")
        fake.emotion_preset_var = DummyVar("標準")
        fake.emotion_hud_var = DummyVar(False)
        fake._start_worker = lambda fn: fn()
        fake._resolve_workflow_paths = lambda **kw: App._resolve_workflow_paths(fake, **kw)
        fake._resolve_loop_video = lambda v: App._resolve_loop_video(fake, v)
        fake._resolve_mouth_root_value = lambda v: v
        fake._resolve_character_for_action_value = lambda *_a: "Default"
        fake._save_session = lambda payload: App._save_session(fake, payload)
        fake._run_cmd_stream_result.return_value = RunResult(returncode=0, was_stopped=False)
        plan = SimpleNamespace(
            session_init={"character": "Default"},
            steps=[SimpleNamespace(label="ライブ実行", cmd=["python"], cwd=self.root, allow_soft_stop=True)],
        )
        with (
            mock.patch("mouth_track_gui.app.plan_live", return_value=plan) as plan_live,
            mock.patch("mouth_track_gui.app.resolve_runtime_script", return_value="runtime.py"),
            mock.patch("mouth_track_gui.app.script_contains", return_value=True),
            mock.patch("mouth_track_gui.app.create_live_ipc_session"),
        ):
            App.on_live_run(fake)
        fake._show_error.assert_not_called()
        plan_live.assert_called_once()
        return plan_live.call_args.kwargs, fake

    def test_same_video_uses_the_mouthless_video_from_erase(self):
        self.state.save_session({"video": self.mouthless(self.a), "source_video": self.a})

        kw, _fake = self.run_live(self.a)

        self.assertEqual(kw["loop_video"], self.mouthless(self.a))
        self.assertEqual(kw["track_npz"], os.path.join(os.path.dirname(self.a), "mouth_track.npz"))

    def test_other_video_typed_into_the_field_uses_its_own_background_and_track(self):
        self.state.save_session({"video": self.mouthless(self.a), "source_video": self.a})

        kw, fake = self.run_live(self.b)

        self.assertEqual(kw["loop_video"], self.b)
        self.assertEqual(kw["track_npz"], os.path.join(os.path.dirname(self.b), "mouth_track.npz"))
        logs = " / ".join(str(c.args[0]) for c in fake.log.call_args_list)
        self.assertIn("背景が口消し前の動画です", logs)
        # 次の ③ や mouth フォルダの選び直しでも、この動画のままにする
        sess = self.state.load_session()
        self.assertEqual((sess["video"], sess["source_video"]), (self.b, self.b))
        self.assertEqual(sess["character"], "Default")

    def test_pick_video_with_an_existing_mouthless_video_keeps_it_as_background(self):
        fake = mock.MagicMock()
        fake.video_var = DummyVar("")
        fake.mouth_dir_var = DummyVar(self.mouth_dir)
        fake.coverage_var = DummyVar(0.6)
        fake.pad_var = DummyVar(2.1)
        fake.audio_device_var = DummyVar(0)
        fake.audio_device_spec_var = DummyVar("")
        fake.character_var = DummyVar("Default")
        fake.emotion_preset_var = DummyVar("標準")
        fake.emotion_hud_var = DummyVar(False)
        fake._save_session = lambda payload: App._save_session(fake, payload)
        for video, background in ((self.a, self.mouthless(self.a)), (self.b, self.b)):
            with mock.patch("mouth_track_gui.app.filedialog.askopenfilename", return_value=video):
                App.on_pick_video(fake)
            sess = self.state.load_session()
            self.assertEqual((sess["video"], sess["source_video"]), (background, video))


class CloseWindowTests(unittest.TestCase):
    """Closing the window (×) stops the running step and removes the live temp folder.

    Before, the window closed at once: the worker (a daemon thread) vanished without its
    finally block, the live window and microphone stayed for minutes and the IPC
    folder stayed in %TEMP% for good.
    """

    def make_app(self, *, running: bool):
        import threading

        worker = mock.Mock()
        worker.is_alive.return_value = running
        scheduled = []
        fake = SimpleNamespace(
            _closing=False,
            worker_thread=worker,
            stop_flag=threading.Event(),
            runner=mock.Mock(),
            withdraw=mock.Mock(),
            destroy=mock.Mock(),
            _cancel_auto_color_poll=mock.Mock(),
            _cleanup_live_ipc_session=mock.Mock(),
            after=lambda _ms, callback: scheduled.append(callback),
        )
        fake._close_when_worker_done = lambda deadline: App._close_when_worker_done(fake, deadline)
        return fake, worker, scheduled

    def close(self, fake, *, answer: bool = True):
        with mock.patch("mouth_track_gui.app.messagebox.askyesno", return_value=answer) as ask:
            App._on_close_window(fake)
        return ask

    def test_closes_at_once_when_nothing_runs(self):
        fake, _worker, scheduled = self.make_app(running=False)
        ask = self.close(fake)
        ask.assert_not_called()
        fake._cleanup_live_ipc_session.assert_called_once()
        fake.destroy.assert_called_once()
        self.assertEqual(scheduled, [])

    def test_answering_no_keeps_everything_running(self):
        fake, _worker, _scheduled = self.make_app(running=True)
        ask = self.close(fake, answer=False)
        ask.assert_called_once()
        self.assertFalse(fake.stop_flag.is_set())
        fake.runner.force_stop.assert_not_called()
        fake.withdraw.assert_not_called()
        fake.destroy.assert_not_called()
        self.assertFalse(fake._closing)

    def test_stops_the_child_and_waits_for_the_worker(self):
        fake, worker, scheduled = self.make_app(running=True)
        self.close(fake)
        self.assertTrue(fake.stop_flag.is_set())
        fake.runner.force_stop.assert_called()
        fake.withdraw.assert_called_once()
        fake._cancel_auto_color_poll.assert_called_once()
        # The worker is still running its finally block: wait with after(), not join().
        fake.destroy.assert_not_called()
        self.assertEqual(len(scheduled), 1)

        worker.is_alive.return_value = False
        scheduled.pop()()
        fake._cleanup_live_ipc_session.assert_called_once()
        fake.destroy.assert_called_once()

    def test_closes_after_the_deadline_even_if_the_worker_hangs(self):
        fake, _worker, scheduled = self.make_app(running=True)
        with mock.patch("mouth_track_gui.app.time.monotonic", return_value=100.0):
            self.close(fake)
        self.assertEqual(len(scheduled), 1)
        with mock.patch("mouth_track_gui.app.time.monotonic", return_value=103.5):
            scheduled.pop()()
        fake._cleanup_live_ipc_session.assert_called_once()
        fake.destroy.assert_called_once()

    def test_second_close_is_ignored(self):
        fake, _worker, _scheduled = self.make_app(running=True)
        fake._closing = True
        ask = self.close(fake)
        ask.assert_not_called()
        fake.destroy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
