"""Narration + captions + assembly spike.
1) Kokoro TTS per caption line (voice af_heart), each line anchored at a start time.
2) SRT generated from the actual synthesized audio durations (captions always in sync).
3) ffmpeg: concat video segments, mix narration, burn captions (libass) AND add a soft mov_text track.
usage: python assemble.py <kokoro_dir> <out.mp4>
"""
import subprocess, sys, json
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro

kdir, out = sys.argv[1], sys.argv[2]
SEGMENTS = ["seg_sim.mp4", "seg_dash.mp4"]
LINES = [  # (start_s, text)
    (0.3, "Three scouts sweep their sectors. At one hundred seconds, scout two fails."),
    (5.2, "The coordinator detects the lost heartbeat and splits the sector between the survivors."),
]
SR = 24000
k = Kokoro(f"{kdir}/kokoro-v1.0.int8.onnx", f"{kdir}/voices-v1.0.bin")
total = 10.0
track = np.zeros(int(total * SR), np.float32)
srt = []


def ts(x):
    h, r = divmod(x, 3600); m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


for i, (st, text) in enumerate(LINES, 1):
    a, sr = k.create(text, voice="af_heart", speed=1.05, lang="en-us")
    assert sr == SR
    dur = len(a) / sr
    nxt = LINES[i][0] if i < len(LINES) else total
    if st + dur > nxt:
        print(f"WARNING line {i} overruns its slot by {st + dur - nxt:.2f}s")
    s0 = int(st * SR); track[s0:s0 + len(a)] += a[: len(track) - s0]
    srt.append(f"{i}\n{ts(st)} --> {ts(min(st + dur + 0.2, nxt))}\n{text}\n")
    print(f"line {i}: {dur:.2f}s")
sf.write("narration.wav", np.clip(track, -1, 1), SR)
open("captions.srt", "w").write("\n".join(srt))

with open("concat.txt", "w") as f:
    f.writelines(f"file '{s}'\n" for s in SEGMENTS)
cmd = ["ffmpeg", "-y", "-loglevel", "error",
       "-f", "concat", "-safe", "0", "-i", "concat.txt",
       "-i", "narration.wav", "-i", "captions.srt",
       "-filter_complex",
       "[0:v]subtitles=captions.srt:force_style='FontName=DejaVu Sans,FontSize=12,PrimaryColour=&H00FFFFFF,"
       "BorderStyle=3,OutlineColour=&H90000000,Outline=1,Shadow=0,MarginV=14'[v]",
       "-map", "[v]", "-map", "1:a", "-map", "2:s",
       "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30",
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
       "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
       "-movflags", "+faststart", "-shortest", out]
print(" ".join(cmd))
subprocess.run(cmd, check=True)
print("wrote", out)
