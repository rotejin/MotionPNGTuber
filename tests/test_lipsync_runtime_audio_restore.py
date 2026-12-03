"""The live runtime gives back the system's default microphone even when start-up fails."""
from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import loop_lipsync_runtime_patched_emotion_auto as rt


class AudioDeviceRestoreTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        video = os.path.join(tmp.name, "loop.mp4")
        with open(video, "wb") as f:
            f.write(b"not opened in this test")
        mouth_dir = os.path.join(tmp.name, "mouth")
        os.mkdir(mouth_dir)
        self.args = SimpleNamespace(
            loop_video=video,
            mouth_dir=mouth_dir,
            full_w=1440,
            full_h=2560,
            preview_scale=1.0,
            use_virtual_cam=False,
            device=0,
            audio_device_spec="pa:usb_mic",
            linux_allow_default_source_switch=True,
        )
        self.resolution = {"resolved_index": 0, "strategy": "set_default_source", "pulse_source": "usb_mic"}
        self.state = {"default_source_switched": True, "original_default_source": "built_in_mic"}

    def test_restored_when_start_up_fails_after_the_switch(self):
        registered = []
        with (
            mock.patch.object(rt, "probe_video_size", return_value=(640, 360)),
            mock.patch.object(rt, "resolve_audio_device_spec", return_value=self.resolution),
            mock.patch.object(rt, "apply_audio_resolution_for_current_process", return_value=self.state),
            mock.patch.object(
                rt.sd, "query_devices",
                return_value={"name": "USB mic", "default_samplerate": 48000, "max_input_channels": 1},
            ),
            # the next step after choosing the microphone: opening the video fails
            mock.patch.object(rt, "BgVideo", side_effect=RuntimeError("cannot open video")),
            mock.patch.object(rt, "cleanup_audio_device_resolution") as cleanup,
            mock.patch.object(rt.atexit, "register", side_effect=registered.append),
        ):
            with self.assertRaises(RuntimeError):
                rt.run(self.args)
            # run() did not reach its finally; the handler registered for
            # interpreter exit gives the microphone back, once
            self.assertEqual(len(registered), 1)
            registered[0]()
            registered[0]()

        cleanup.assert_called_once_with(self.resolution, self.state)


if __name__ == "__main__":
    unittest.main()
