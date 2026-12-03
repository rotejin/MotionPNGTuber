from __future__ import annotations

import os
import unittest

import numpy as np

from loop_lipsync_runtime_patched_emotion_auto import (
    EMOTION_MIN_CONF_DEFAULT,
    EMOTION_PRESET_PARAMS,
    EmotionAudioWindow,
    classify_mouth_level_with_hysteresis,
    resolve_emotion_auto_target,
)
from motionpngtuber.realtime_emotion_audio import RealtimeEmotionAnalyzer
from mouth_track_gui.actions import build_live_cmd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME = os.path.join(REPO, "loop_lipsync_runtime_patched_emotion_auto.py")


class MouthLevelHysteresisTests(unittest.TestCase):
    def test_closed_state_waits_for_deadband_before_opening(self):
        self.assertEqual(
            classify_mouth_level_with_hysteresis(0.33, 0.30, 0.52, "closed"),
            "closed",
        )
        self.assertEqual(
            classify_mouth_level_with_hysteresis(0.34, 0.30, 0.52, "closed"),
            "half",
        )

    def test_half_state_waits_for_open_deadband(self):
        self.assertEqual(
            classify_mouth_level_with_hysteresis(0.55, 0.30, 0.52, "half"),
            "half",
        )
        self.assertEqual(
            classify_mouth_level_with_hysteresis(0.56, 0.30, 0.52, "half"),
            "open",
        )

    def test_open_state_needs_margin_before_falling_back(self):
        self.assertEqual(
            classify_mouth_level_with_hysteresis(0.49, 0.30, 0.52, "open"),
            "open",
        )
        self.assertEqual(
            classify_mouth_level_with_hysteresis(0.47, 0.30, 0.52, "open"),
            "half",
        )


class EmotionAutoTargetResolutionTests(unittest.TestCase):
    def test_silence_has_priority_over_confidence_and_voicing(self):
        label, target, reason = resolve_emotion_auto_target(
            "happy",
            {"rms_db": -80.0, "confidence": 0.99, "voiced": 1.0},
            ["Neutral", "Happy"],
            "Neutral",
            silence_db=-65.0,
            min_conf=0.45,
        )
        self.assertEqual((label, target, reason), ("neutral", "Neutral", "silence"))

    def test_unvoiced_holds_current_even_when_label_exists(self):
        label, target, reason = resolve_emotion_auto_target(
            "happy",
            {"rms_db": -20.0, "confidence": 0.99, "voiced": 0.0},
            ["Neutral", "Happy"],
            "Neutral",
            silence_db=-65.0,
            min_conf=0.45,
        )
        self.assertEqual((label, target, reason), (None, None, "unvoiced"))

    def test_low_confidence_holds_current(self):
        label, target, reason = resolve_emotion_auto_target(
            "happy",
            {"rms_db": -20.0, "confidence": 0.20, "voiced": 1.0},
            ["Neutral", "Happy"],
            "Neutral",
            silence_db=-65.0,
            min_conf=0.45,
        )
        self.assertEqual((label, target, reason), (None, None, "low_conf"))

    def test_confident_voiced_label_maps_to_matching_set(self):
        label, target, reason = resolve_emotion_auto_target(
            "happy",
            {"rms_db": -20.0, "confidence": 0.80, "voiced": 1.0},
            ["Neutral", "Happy"],
            "Neutral",
            silence_db=-65.0,
            min_conf=0.45,
        )
        self.assertEqual((label, target, reason), ("happy", "Happy", "label"))


class EmotionAutoEndToEndTests(unittest.TestCase):
    """The real analyzer, fed as the live runtime feeds it, through its thresholds.

    The tests above give resolve_emotion_auto_target made-up confidences such
    as 0.80.  The analyzer itself stays at or below 0.1188 while voiced, so the
    old thresholds (0.45, and 0.12 from the GUI) held every label back.
    """

    SR = 48000
    CHUNK = SR // 100  # the audio callback's block at the default --audio-hz 100
    RENDER_FPS = 30    # the default --render-fps
    SETS = ["Neutral", "Happy", "Angry", "Sad", "Excited"]

    def expressive_voice(self, seconds: float) -> np.ndarray:
        """Loud, bright and high: 300 Hz with strong harmonics up to about 4 kHz."""
        t = np.arange(int(self.SR * seconds)) / self.SR
        x = sum(np.sin(2 * np.pi * 300.0 * k * t) for k in range(1, 14))
        return (0.05 * x).astype(np.float32)

    def run_live(self, min_conf: float, preset: str = "standard", seconds: float = 4.0):
        """Return the switches as (seconds of audio heard, mouth set), and the analyzer."""
        an = RealtimeEmotionAnalyzer(sr=self.SR, **EMOTION_PRESET_PARAMS[preset])
        window = EmotionAudioWindow(self.SR)
        audio = self.expressive_voice(seconds)
        sent = 0
        current = "Neutral"
        switches = []
        for frame in range(1, int(seconds * self.RENDER_FPS) + 1):
            now = frame / self.RENDER_FPS
            while sent + self.CHUNK <= min(audio.size, int(now * self.SR)):
                window.append(audio[sent:sent + self.CHUNK])
                sent += self.CHUNK
            result = window.estimate(an, now)
            if result is None:
                continue
            lab, info = result
            # the analyzer's clock follows the audio it has heard
            self.assertAlmostEqual(an._t, sent / self.SR, places=6)
            _label, target, _reason = resolve_emotion_auto_target(
                lab, info, self.SETS, "Neutral", silence_db=-65.0, min_conf=min_conf,
            )
            if target is not None and target != current:
                current = target
                switches.append((sent / self.SR, target))
        return switches, an

    def gui_min_conf(self) -> float:
        cmd = build_live_cmd("/b", RUNTIME, "loop.mp4", "/mouth", "t.npz", "c.npz", 0)
        return float(cmd[cmd.index("--emotion-min-conf") + 1])

    def test_expressive_voice_switches_with_the_runtime_and_gui_thresholds(self):
        for min_conf in (EMOTION_MIN_CONF_DEFAULT, self.gui_min_conf()):
            with self.subTest(min_conf=min_conf):
                switches, _an = self.run_live(min_conf)
                self.assertTrue(switches, "emotion-auto never left Neutral")
                self.assertNotEqual(switches[0][1], "Neutral")

    def test_hold_times_follow_the_audio_for_every_preset(self):
        for preset, params in EMOTION_PRESET_PARAMS.items():
            with self.subTest(preset=preset):
                switches, an = self.run_live(EMOTION_MIN_CONF_DEFAULT, preset=preset)
                self.assertTrue(switches)
                self.assertGreaterEqual(
                    switches[0][0] + 1e-9, params["min_hold_sec"] + params["cand_stable_sec"],
                )
                for (t0, _), (t1, _) in zip(switches, switches[1:]):
                    self.assertGreaterEqual(t1 - t0 + 1e-9, params["min_hold_sec"])
                self.assertAlmostEqual(an._t, 4.0, delta=0.1)

    def test_window_is_the_last_quarter_second_ten_times_a_second(self):
        window = EmotionAudioWindow(self.SR)
        self.assertIsNone(window.take(0.0))  # nothing heard yet
        audio = np.arange(self.SR, dtype=np.float32)
        for i in range(0, self.SR, self.CHUNK):
            window.append(audio[i:i + self.CHUNK])
        x, advance = window.take(1.0)
        np.testing.assert_array_equal(x, audio[-int(self.SR * 0.25):])
        self.assertAlmostEqual(advance, 1.0)
        self.assertIsNone(window.take(1.05))  # not due before 0.1 s
        window.append(np.zeros(self.CHUNK, np.float32))
        x, advance = window.take(1.10)
        self.assertEqual(x.size, int(self.SR * 0.25))
        self.assertAlmostEqual(advance, 0.01)

    def test_analyzer_failure_is_reported_as_no_label(self):
        class Broken:
            def update(self, x, advance_sec=None):
                raise RuntimeError("boom")

        window = EmotionAudioWindow(self.SR)
        window.append(np.zeros(self.SR, np.float32))
        self.assertEqual(window.estimate(Broken(), 1.0), (None, {}))


if __name__ == "__main__":
    unittest.main()
