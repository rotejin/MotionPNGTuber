# 変更履歴 / Changelog

このリポジトリの主な変更を記録します。それより前の細かい更新は、README の「更新情報」を見てください。
Notable changes are recorded here. For earlier updates, see the update table at the top of the README.

## Unreleased

### セキュリティ / Security

- キャリブレーションと「見た目確認（軽量）」も、口の画像を PNG としてだけ読むようにした。今までは OpenCV が中身から形式を選んでいて、`.png` という名前の TIFF・JPEG・WebP などもそのまま読んでいた（ライブ実行は v0.1.2 から PNG だけ）。グレースケール・パレット・16-bit の PNG は、どの画面でも同じ 8-bit の色で読む（16-bit のグレースケールは、今まで真っ白になっていた）。
- [SECURITY.md](.github/SECURITY.md) の「ほかに起動する物」に、Windows の `taskkill`（停止の時）と、口消し動画の確認に OS の既定のアプリで開くことを書き足した。
- 依存の脆弱性の検査（`tools/audit.py`。CI で毎週と変更のたびに走る）が、torch の新しい報告と、Pillow・setuptools の「直る版がまだ無い」報告を、読まずに除いていた。今は、影響を確かめた報告の ID（今の 70 件・106 の ID。`uv audit` の内容を 1 件ずつ読み、このアプリの使い方では届かないことを確かめた）だけを除き、新しい報告は確かめて ID を足すまで失敗する。直る版を入れられるようになった報告も失敗する。
- [SECURITY.md](.github/SECURITY.md) に、`opencv-python` が NumPy 2 の制約で 4.11 のままであることと、OpenCV・Pillow が中に持つライブラリ（FFmpeg・libpng など）の穴は `uv audit` では見えないことを書いた。

The calibration and the lightweight preview now read mouth images with the PNG decoder only, as the live runtime does since v0.1.2; before, OpenCV picked the decoder from the contents and also read TIFF, JPEG, WebP and other files named `.png`. Grayscale, palette and 16-bit PNGs are read with the same 8-bit colours everywhere (16-bit grayscale used to become white). SECURITY.md now also lists `taskkill` on Windows and opening the finished video with the default app.

The dependency check (`tools/audit.py`, run by CI every week and on every change) left out every new torch advisory and every Pillow or setuptools advisory without a fixed version, without anybody reading them. It now leaves out only the advisories whose impact has been checked (70 advisories, 106 ids, each read and found unreachable in this app); a new advisory fails the check until it is reviewed and added, and so does an advisory whose fix becomes installable. SECURITY.md now also explains that opencv-python stays at 4.11 because of NumPy 2, and that `uv audit` cannot see vulnerabilities in the libraries bundled inside OpenCV and Pillow.

### 修正 / Fixed

- `erase_mouth_offline.py` に `--debug` を付けると（CLI だけ。GUI は使わない）、口消し動画が `--out` に書かれず、最後のデバッグ画像（`frame_*.png`）が動画で上書きされていた。`--keep-audio`（GUI が使う）の時は、トラッキングの有効率が低い時の警告と `metrics.json` が出ていなかった。
- 顔の追跡（`face_track_anime_detector.py`）が、動画のヘッダのフレーム数をそのまま使っていた。ヘッダの数が 0 だと空のトラックを保存して正常に終わり、多いと末尾に空の位置が付き、少ないと残りを解析せず、生の H.264 などの壊れた値では落ちていた。今は、実際に読めたフレームの数でトラックを作り、1 枚も読めなければエラーにする（普通の MP4・MKV・WebM では、ヘッダの数は正しかった）。
- 「口消し範囲」のスライダーを動かしても保存されず、「キャリブのみ」や「③ ライブ実行」だけをして閉じると、次に開いた時に値が戻っていた。今は、ほかのスライダーと同じく、動かすたびに保存する。
- ライブのランタイムを直接動かす時に、`--loop-video=clip.mp4` のように `=` で書く（または `--loop-vid` のように省いて書く）と、パスを渡していないとみなして前回の GUI のセッションを読み、渡した動画を置き換えていた（GUI からの起動には関係しない）。
- ライブ実行中の「色なじみ自動補正」を、少し時間をおいてもう一度押すと、ライブの画面が止まり（見本の 1080p の動画で、60 秒後なら約 10 秒）、GUI は 5 秒で失敗と出していた。間の全部のフレームを順に読んでいたため。今は、プレビューに出ているフレームへ 1 回シークして読む（約 0.1 秒）。1 回目も、プレビューと違う先頭のフレームで推定していたのを、出ているフレームにした。
- 「色なじみ自動補正」を押すたびに、補正の値が揺れていた（補正済みの口の色から推定し、その値を補正前の口に当て直していたため）。今は補正前の口の色から推定するので、同じ場面なら何度押しても同じ値になる。
- 実行中（ライブ・解析など）にメインの窓を「×」で閉じると、子のプロセス（ライブの窓とマイク・解析など）が数分残り、ライブ用の一時フォルダが `%TEMP%` に残っていた。今は、実行中なら「止めて終了しますか？」と聞き、止めて一時フォルダを消してから閉じる。② の後の確認の再生（OpenCV の窓）も、そのとき止まる。
- Windows で「① 解析→キャリブ」をするたびに、`%TEMP%\auto_mouth_track_*` に解析の候補のファイルが残っていた（開いたままのファイルは消せないため）。
- 口PNG素材を作る画面で、「候補に口形を自動割当」・候補のサムネイル・プレビューの更新・自動切り抜きが、それぞれ候補のフレームを 1 枚ずつシークして読み直していたため、キーフレームの少ない大きな動画で画面が止まっていた（2160×3900 の動画の 20 候補で 13 秒ずつ）。今は、フレームの順にまとめて読み（近いフレームへは前へ読み進める）、読んだ口の画像を使い回す（同じ動画で 1.3 秒、2 回目からは待ち無し）。
- 口PNG素材を作る画面で、顔検出が失敗した時の案内（重みの取り直しの方法など）が表示されず、「Face detector failed:」だけになっていた（顔検出は案内を stdout に出すのに、stderr だけを見ていたため）。今は両方の最後の行を出し、子の出力を UTF-8 にそろえる。
- 「② 口消し動画生成」の後に「mouthフォルダを選択」で口の素材を選び直すと、背景の動画が口消し動画から元の動画に戻り、「③ ライブ実行」で口が二重になっていた。今は、口のフォルダを選んでも背景の口消し動画はそのまま残る（動画の欄を別の動画に書き換えていた時だけ、新しい動画として扱う）。
- 「③ ライブ実行」の感情の自動切替が、無音で neutral に戻る時のほかは、切り替わっていなかった（2026-04-10 の更新から。リリースでは v0.1.2）。感情の推定の確信度（1 位と 2 位の確率の差）は、声の間は 0.1188 までしか上がらないのに、0.12（GUI）・0.45（ランタイムの既定）より低い推定を捨てていた。v1.1 より前と同じく確信度では捨てず、推定の側の切り替えの幅と保持時間で決める（`--emotion-min-conf` の既定は 0）。
- 感情の保持時間（同じ感情を保つ時間・次の感情が続くのを待つ時間）が、実際の 2〜2.5 倍の速さで過ぎていた。0.1 秒ごとに直前 0.25 秒の音を見て、そのたびに 0.25 秒進めていた。今は、新しく届いた音の分だけ進める。声の高さの計算も、推定のたびに描画のスレッドで約 10 ms かかっていたのを、同じ結果のまま約 2 ms にした。
- 動画の欄に別の動画を書き込んで「③ ライブ実行」を押すと、背景は前の動画の口消し動画、口の位置（トラック）は欄の動画の物になり、口の位置が合わなかった。今は、背景もトラックも欄の動画から決める（その動画の口消し動画があればそれ、無ければ元の動画を使い、口が二重に見えることをログに出す）。動画を選び直した時も、その動画の口消し動画がもうあれば背景に使う。
- 「② 口消し動画生成」で動画が途中から読めないと、そこまでの短い口消し動画を書いて正常に終わっていた（`erase_mouth_offline.py`）。今は何も書かずにエラーにする（前の版の追跡で作ったトラックのように、読めない所に口の位置が 1 つも無い時は、前と同じく読めた所までで書き終える）。コマンドラインで `--out` を `--video` と同じにして `--keep-audio` を付けると、元の動画を退避した後に音声を取ろうとして、無音の動画で置き換えていた。
- 「② 口消し動画生成」で作る口消し動画（音声付き）は、最後の 1 フレームが欠けていた。音声を AAC にすると動画より数ミリ秒短くなり、ffmpeg の `-shortest` が動画も短い方に合わせて切っていたため、ループのつなぎ目で 1 フレーム飛んでいた。今は書いた動画の長さに合わせる（作り直すと直る）。
- 口の位置のデータ（トラック）は動画のフォルダごとに `mouth_track.npz` という名前で保存するので、同じフォルダの別の動画のトラックを黙って使うことがあった（口の位置がずれ、口消しは短い方に合わせて動画も短くなる）。フレーム数か縦横比が動画と合わない時は、口消しとライブのログで警告する。
- 口PNG素材を作る画面で、解析中・自動切り抜き中に動画を選び直すと、前の動画の解析結果が新しい動画に付いたり解析エラーになったりし、新しい動画の解析は始まらなかった。今は、終わってから切り替える。割り当てた候補のフレームを読めない時は、その口形を黙って外したまま出力できていた（コマンドラインの `mouth_sprite_extractor.py` も、その PNG が無いまま正常に終わっていた）。今は、読めなかった口形を示して止める。
- `mouth_sprite_extractor.py` で `--track` に指定したファイルが無いと、動画の隣の別のトラックを黙って使っていた。今はエラーにする。口の位置のまとまりを探す処理が全部のフレームの組を比べていて、30fps の 20 分の動画で約 20 秒かかっていた。口PNG素材を作る画面はその結果を使わないので省き、コマンドラインでは k-d 木で数える（結果は同じで約 1.6 秒）。
- 口の画像が四角いっぱいまで不透明な時（全面が不透明な PNG や、ライブで口の四角がほとんど傾いていない時）、「色なじみ自動補正」が色を取れずに失敗し、縁を優先する補正も効いていなかった。今は、画像の外を透明として扱い、背景の色は口の画像の四角の外まで取る。口PNG素材の画面で既定のぼかし（15px）のまま書き出した口の画像は、端まで薄く不透明なため、縁として扱われるのが四隅の辺りだけだった。今は全周が縁になる。
- Linux で隠しオプションの `--linux-allow-default-source-switch`（GUI は使わない）を付けてライブを動かすと、既定の入力を切り替えた後、動画の読み込みなど起動の途中で失敗した時に、元の入力に戻していなかった。
- README のコマンドラインの例で、キャリブレーションに必須の `--out` が抜けていた。

With `--debug` (command line only; the GUI does not use it), `erase_mouth_offline.py` did not write the video to `--out` and overwrote the last debug image with it; with `--keep-audio` (as the GUI runs it) the low-tracking-quality warning and `metrics.json` were skipped. The face tracker used the frame count in the video header: 0 saved an empty track and succeeded, a larger number left empty positions at the end, a smaller one left frames unanalysed, and the garbage value of a raw H.264 stream crashed it. It now uses the frames actually read, and fails if none can be read (the header was right for ordinary MP4, MKV and WebM files).

Moving the coverage slider (口消し範囲) did not save it, so the value was lost after only calibrating or running live; it is saved like the other sliders now. When the live runtime is started by hand, a path given as `--loop-video=clip.mp4` (or an abbreviation such as `--loop-vid`) was not noticed, and the last GUI session replaced it (starting from the GUI was not affected). The runtime also creates its temporary result file with `mkstemp`, as the GUI does.

Pressing the live "auto mouth colour" button again after a while froze the live window (about 10 seconds a minute later, with the bundled 1080p sample) and the GUI gave up after 5 seconds: every frame in between was decoded. It now seeks to the frame shown in the preview (about 0.1 s), which the first press also uses instead of the first frame of the video. The result also changed every time the button was pressed, because the colour was measured on the already adjusted mouth and then applied to the original one; it is now measured on the original mouth, so the same scene gives the same values.

Closing the main window (×) while something was running left the child process (the live window and microphone, the analysis, ...) running for minutes and the live temp folder in `%TEMP%`; it now asks whether to stop, stops it and removes the folder before closing (the playback after ② stops too). On Windows every analysis also left a candidate track in `%TEMP%\auto_mouth_track_*`, because the file was still open when the folder was removed.

In the mouth sprite tool, auto assign, the candidate thumbnails, the preview and auto crop each seeked to every candidate frame again, which froze the window on large clips with few key frames (13 s each for 20 candidates on a 2160x3900 clip); the frames are now read in order, reading forward between nearby ones, and the mouth patches are shared (1.3 s, then no wait). When the face detector failed, the tool only showed "Face detector failed:", because the detector prints its advice (such as how to get the weights again) to stdout and only stderr was shown; both are shown now, and the child's output is UTF-8.

Choosing the mouth folder again after "② 口消し動画生成" switched the background back from the mouthless video to the original one, so "③ ライブ実行" showed two mouths. Choosing the mouth folder now keeps the mouthless background (unless the video field was changed to a different video).

Emotion auto switching in "③ ライブ実行" only ever went back to neutral on silence (since the 2026-04-10 update; in releases, v0.1.2): the analyzer's confidence (the gap between its two most likely labels) stays at or below 0.1188 while someone speaks, but estimates under 0.12 (from the GUI) or 0.45 (the runtime default) were dropped. As before v1.1, confidence no longer drops them (`--emotion-min-conf` defaults to 0); the analyzer's switch margin and hold times decide. Those hold times ran 2 to 2.5 times as fast as real time, because every estimate (a 0.25 s window every 0.1 s) moved the analyzer's clock by the whole window; it now moves by the audio that arrived. The pitch estimate uses an FFT autocorrelation: about 2 ms instead of 10 ms per estimate on the render thread, with the same result.

Typing another video into the video field and pressing "③ ライブ実行" took the background from the previous video's mouthless video and the mouth positions from the new one. Both now come from the video in the field: its mouthless video if there is one, otherwise the video itself, with a note in the log that the mouth will show twice. Choosing a video that already has a mouthless video now uses it as the background.

`erase_mouth_offline.py` wrote a shortened video and succeeded when the video stopped being readable partway; it now writes nothing and fails, unless the track has no mouth positions where the video cannot be read (as tracks from older versions have when the video header overstates the frame count): then it ends at the last readable frame, as before. With `--out` equal to `--video` and `--keep-audio` (command line only), it moved the input to its backup before taking the audio from it, and replaced it with a silent video.

The mouthless video made by "② 口消し動画生成" (with audio) lacked its last frame: the audio re-encoded to AAC ends a few milliseconds before the video, and ffmpeg's `-shortest` cut the video to it, so the loop skipped a frame where it starts again. The output now has the length of the written video (make the mouthless video again to fix an existing one). Tracks are saved per folder as `mouth_track.npz`, so with two videos in one folder the other video's track could be used without a word (the mouth went to the wrong place, and the eraser cut the video to the shorter track). The eraser and the live runtime now warn in the log when the track's frame count or aspect ratio does not match the video.

In the mouth sprite tool, choosing another video during analysis or auto crop could attach the old video's results to the new one or end in an analysis error, and the new video was not analysed; the switch now waits until the work is done. A candidate whose frame could not be read was silently left out of the output (`mouth_sprite_extractor.py` also succeeded without that PNG); both now stop and name the mouth shapes. `mouth_sprite_extractor.py --track` with a missing file silently used another track next to the video; it is an error now. The position clustering compared every pair of frames (about 20 s for 20 minutes at 30 fps); the tool skips it, since it does not use the result, and the command line counts with a k-d tree (same result, about 1.6 s).

With a mouth image that is opaque up to its border (a fully opaque PNG, or a live mouth quad with almost no tilt), the live "auto mouth colour" button could not sample any colour and failed, and the edge priority had no effect. Outside the image now counts as transparent, and the background colour is also sampled beyond the image's rectangle. Sprites from the mouth sprite tool with the default feather (15 px) stay faintly opaque up to their border, so only the areas near their corners counted as edge; the edge now runs all the way round.

On Linux with the hidden `--linux-allow-default-source-switch` (the GUI does not use it), a start-up failure after switching the default input left it switched. The README's command-line example for calibration lacked the required `--out`.

### そのほか / Other

- README と [SECURITY.md](.github/SECURITY.md) に、Python 3.10 のサポートが 2026 年 10 月に終わったことと、顔検出のために 3.10 から上げられないので 3.10 の一番新しい版を使うこと（Windows では `uv python install 3.10`。python.org の Windows 用のインストーラーは 3.10.11 が最後）を書いた。

The README and SECURITY.md now say that Python 3.10 reached its end of life in October 2026, and that the newest 3.10 release should be used because the face detector cannot move to a newer Python (on Windows `uv python install 3.10`, as python.org's last 3.10 installer for Windows is 3.10.11).

## v0.1.2 - 2026-11-28

### セキュリティ / Security

- 依存の脆弱性を直した: Pillow 12.3.0・urllib3 2.8.0・requests 2.34.2・certifi・idna・pip・Pygments。
- 口の画像は PNG としてだけ読むようにした（`.png` を装った別の形式のファイルで、Pillow のほかの読み込み処理の穴に届かないように）。
- 顔検出の重み（anime-face-detector が初回に取ってくる物）を、`torch.load` で読む前に SHA-256 で確かめるようにした。公開されている物と違えば止める。
- 直せない既知の脆弱性（torch 1.13.1・Pillow 12.3.0・setuptools 69.5.1）と、その理由・影響を [SECURITY.md](.github/SECURITY.md) に書いた。
- README の、ブラウザで開くためのローカルサーバーを `--bind 127.0.0.1` で起動するようにした。

### そのほか / Other

- 同梱のサンプル（妹尾トマリ）が MIT License の対象外であることと、その利用条件を [ASSETS.md](ASSETS.md) に書いた。
- e2e のテストが、リポジトリに無いサンプルを見ていて、ずっと飛ばされていたのを直した。
- 改行を LF にそろえた（`.gitattributes`・`.editorconfig`）。
- セキュリティポリシー・サポートの案内・開発への参加の案内・Issue と Pull Request のテンプレート・CI（Windows と Ubuntu でのテスト、依存の脆弱性の検査、依存が変わった時の全部入りの検査。テストと脆弱性の検査は毎週も走る）・Dependabot（GitHub Actions の更新）を足した。Python の依存は、Dependabot が mmcv-full の配布物を取りに行けず更新できないため、毎週の CI で調べる。

Fixed the vulnerable dependencies (Pillow 12.3.0, urllib3 2.8.0, requests 2.34.2, certifi, idna, pip, Pygments). Mouth images are decoded as PNG only, and the face detector weights are checked by SHA-256 before `torch.load` reads them. The known vulnerabilities that cannot be fixed here (torch 1.13.1, Pillow 12.3.0, setuptools 69.5.1) are explained in SECURITY.md. The README starts its local web server with `--bind 127.0.0.1`. The bundled sample character (Tomari) is not covered by the MIT License; see ASSETS.md. Fixed the e2e tests that were always skipped, normalized line endings to LF, and added the security policy, support and contributing guides, issue and pull request templates, CI (also run every week) and Dependabot for GitHub Actions. Dependabot cannot update the Python dependencies here (it cannot fetch the mmcv-full wheel), so the weekly CI checks them instead.

## v0.1.1 - 2026-04-10

- サンプルを `assets/asmr_tomari/` にまとめた（動画の差し替え、口の画像・口の位置のデータの追加）。古いサンプル（`assets01`・`assets03`）を消した。 / Moved the sample to `assets/asmr_tomari/` and removed the old samples.

## v0.1.0 - 2026-04-10

- 最初のリリース（開発者版のスナップショット）。 / First release (developer preview snapshot).
