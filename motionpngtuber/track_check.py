"""口の位置のデータ（トラック）が、組み合わせる動画の物かを確かめる。

トラックは動画のフォルダごとに mouth_track.npz（キャリブ後は mouth_track_calibrated.npz）
という名前で保存するので、同じフォルダに動画が 2 つあると、もう一方の動画のトラックを
使ってしまうことがある（もう一方の動画で「① 解析→キャリブ」をした後など）。そのまま
使うと、口の位置が黙ってずれる（口消しでは、短い方に合わせて動画も短くなる）。

フレーム数と縦横比だけを見るので、長さも縦横比も同じ別の動画は見分けられない。
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

# 動画のヘッダのフレーム数は、実際に読める数より 1〜2 多いことがある。前の版の口消しは、
# 音声を付けると最後の 1 フレームを落としていた（その口消し動画とトラックは 1 違う）。
FRAME_TOLERANCE = 2
# 縦横比の違いの許し（大きさだけ違う同じ動画は、トラックを伸び縮みさせて使える）
ASPECT_TOLERANCE = 0.02


def track_video_mismatch_warning(track_path: str, video_path: str) -> Optional[str]:
    """トラックが動画と合わない時は、その警告の文を返す（合う時・調べられない時は None）。"""
    try:
        with np.load(track_path, allow_pickle=False) as npz:
            track_frames = int(npz["quad"].shape[0])
            track_w = int(npz["w"]) if "w" in npz.files else 0
            track_h = int(npz["h"]) if "h" in npz.files else 0
    except Exception:
        return None
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return None
        video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    problems = []
    if video_frames > 0 and abs(video_frames - track_frames) > FRAME_TOLERANCE:
        problems.append(f"{track_frames} frames (the video has {video_frames})")
    if min(track_w, track_h, video_w, video_h) > 0:
        video_aspect = video_w / video_h
        if abs(track_w / track_h - video_aspect) > ASPECT_TOLERANCE * video_aspect:
            problems.append(f"a {track_w}x{track_h} picture (the video is {video_w}x{video_h})")
    if not problems:
        return None
    return (
        f"[warn] the track does not match the video: {os.path.basename(track_path)} has "
        + " and ".join(problems)
        + ". It may be the track of another video in the same folder (tracks are saved per "
        "folder as mouth_track.npz); run the tracking again for this video."
    )
