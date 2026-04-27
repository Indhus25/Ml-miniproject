import sounddevice as sd
import soundfile as sf

def record_audio(filename="sample.wav", duration=5, fs=44100, device=5):
    print(f"🎙️ Recording {filename} for {duration} seconds...")
    audio = sd.rec(int(duration * fs),
                   samplerate=fs,
                   channels=1,
                   dtype='float32',
                   device=device)
    sd.wait()
    sf.write(filename, audio, fs)
    print("✅ Recording finished and saved as", filename)

if __name__ == "__main__":
    # Try with device=5 first (DirectSound)
    record_audio("confident1.wav", duration=5, fs=44100, device=5)


