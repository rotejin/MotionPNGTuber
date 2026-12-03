"""Tests for motionpngtuber.realtime_emotion_audio."""
from __future__ import annotations

import unittest

import numpy as np

from motionpngtuber.realtime_emotion_audio import RealtimeEmotionAnalyzer, _acf_pitch_hz

SR = 48000


def _direct_acf_pitch_hz(x: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 400.0) -> float:
    """The estimator as it was before the FFT: np.correlate over the whole window."""
    x = x.astype(np.float32)
    x = x - float(np.mean(x))
    if float(np.sqrt(np.mean(x * x) + 1e-12)) < 1e-4:
        return 0.0
    acf = np.correlate(x, x, mode="full")[x.size - 1:]
    acf = acf / float(acf[0] + 1e-12)
    lag_min = int(sr / float(fmax))
    lag_max = int(sr / float(fmin))
    seg = acf[lag_min:lag_max]
    idx = int(np.argmax(seg))
    if float(seg[idx]) < 0.25:
        return 0.0
    return float(sr / (lag_min + idx))


def _voice(f0: float, seconds: float, amp: float = 0.05, harmonics: int = 10, seed: int = 0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    x = sum(amp / k * np.sin(2 * np.pi * f0 * k * t) for k in range(1, harmonics + 1))
    rng = np.random.default_rng(seed)
    return (x + 0.002 * rng.standard_normal(t.size)).astype(np.float32)


class AcfPitchTests(unittest.TestCase):
    def test_same_pitch_as_the_direct_autocorrelation(self):
        # the live runtime's window: 0.25 s
        rng = np.random.default_rng(3)
        signals = [_voice(f0, 0.25, seed=i) for i, f0 in enumerate((85.0, 120.0, 200.0, 280.0, 390.0))]
        signals.append((0.1 * rng.standard_normal(int(SR * 0.25))).astype(np.float32))  # noise: no pitch
        signals.append(np.zeros(int(SR * 0.25), np.float32))  # silence
        for x in signals:
            self.assertEqual(_acf_pitch_hz(x, SR), _direct_acf_pitch_hz(x, SR))

    def test_finds_the_pitch_of_a_voice_like_tone(self):
        self.assertAlmostEqual(_acf_pitch_hz(_voice(200.0, 0.25), SR), 200.0, delta=2.0)
        self.assertEqual(_acf_pitch_hz(np.zeros(int(SR * 0.25), np.float32), SR), 0.0)


class AnalyzerClockTests(unittest.TestCase):
    def test_clock_moves_by_the_chunk_length_by_default(self):
        an = RealtimeEmotionAnalyzer(sr=SR)
        an.update(np.zeros(int(SR * 0.05), np.float32))
        an.update(np.zeros(int(SR * 0.05), np.float32))
        self.assertAlmostEqual(an._t, 0.10)

    def test_clock_moves_by_advance_sec_for_overlapping_windows(self):
        an = RealtimeEmotionAnalyzer(sr=SR)
        for _ in range(5):
            an.update(np.zeros(int(SR * 0.25), np.float32), advance_sec=0.1)
        self.assertAlmostEqual(an._t, 0.5)


if __name__ == "__main__":
    unittest.main()
