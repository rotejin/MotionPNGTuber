#!/usr/bin/env python3
"""
npz → JSON 変換ツール
mouth_track_calibrated.npz をブラウザで読み込めるJSONに変換します。
使い方:
    python convert_npz_to_json.py <npzファイル> [出力先]

例:
    python convert_npz_to_json.py assets/asmr_tomari/mouth_track_calibrated.npz ./data/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def convert_npz_to_json(npz_path: Path, output_dir: Path) -> Path:
    """npzファイルをJSONに変換"""
    with np.load(npz_path, allow_pickle=False) as data:
        required = {
            "fps", "w", "h",
            "ref_sprite_w", "ref_sprite_h",
            "calib_offset", "calib_scale", "calib_rotation",
            "quad", "valid",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"missing keys: {sorted(missing)}")
        # メタデータ
        result = {
            "fps": float(data["fps"]),
            "width": int(data["w"]),
            "height": int(data["h"]),
            "refSpriteSize": [int(data["ref_sprite_w"]), int(data["ref_sprite_h"])],
            "calibration": {
                "offset": data["calib_offset"].tolist(),
                "scale": float(data["calib_scale"]),
                "rotation": float(data["calib_rotation"]),
            },
            # quad は calibrate_mouth_track.py がキャリブ（offset/scale/rotation）を
            # もう当てた後の値で、calibration はその記録。ブラウザの Player
            # （MotionPNGTuber_Player の lipsync.js、applyCalibrationToQuad）は、
            # calibrationApplied が true の時だけ、読み込んだ quad に calibration を
            # もう一度重ねる（「適用済み」ではなく「適用せよ」の意味）。ここで true に
            # すると、口が二重にずれる・大きくなる・回るので、false のままにする。
            "calibrationApplied": False,
            "frames": [],
        }

        # フレームデータ
        quads = data["quad"]
        valids = data["valid"]

        for i in range(len(quads)):
            frame = {
                "quad": quads[i].tolist(),  # [[x,y], [x,y], [x,y], [x,y]]
                "valid": bool(valids[i]),
            }
            result["frames"].append(frame)

    # 出力
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "mouth_track.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"変換完了: {output_path}")
    print(f"  フレーム数: {len(result['frames'])}")
    print(f"  FPS: {result['fps']}")
    print(f"  動画サイズ: {result['width']}x{result['height']}")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="npz → JSON 変換ツール")
    parser.add_argument("npz_file", type=Path, help="入力npzファイル")
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path("."), help="出力ディレクトリ (デフォルト: カレント)")

    args = parser.parse_args()

    if not args.npz_file.exists():
        print(f"エラー: ファイルが見つかりません: {args.npz_file}", file=sys.stderr)
        sys.exit(1)

    convert_npz_to_json(args.npz_file, args.output_dir)


if __name__ == "__main__":
    main()
