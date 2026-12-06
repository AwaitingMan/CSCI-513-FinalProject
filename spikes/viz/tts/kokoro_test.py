import sys, time, soundfile as sf
from kokoro_onnx import Kokoro
d = sys.argv[1]
t=time.time()
k = Kokoro(f"{d}/kokoro-v1.0.int8.onnx", f"{d}/voices-v1.0.bin")
print("voices sample:", sorted(k.get_voices())[:60])
samples, sr = k.create("Three scout drones search the disaster zone while the coordinator merges victim tags.", voice="af_heart", speed=1.0, lang="en-us")
sf.write("kokoro_test.wav", samples, sr)
print("sr", sr, "dur", len(samples)/sr, "elapsed", time.time()-t)
