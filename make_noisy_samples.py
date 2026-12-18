import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    clean_rms = np.sqrt(np.mean(clean ** 2)) + 1e-8
    noise_rms = np.sqrt(np.mean(noise ** 2)) + 1e-8
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    mixed = clean + noise * (target_noise_rms / noise_rms)
    return np.clip(mixed, -1.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description="Create noisy test dataset at a controlled SNR (dB)")
    ap.add_argument("--in-dir", type=Path, default=Path("data/audio/baseline"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/audio/e1_noise_10db"))
    ap.add_argument("--snr", type=float, default=10.0, help="Target Signal-to-Noise Ratio in dB (e.g. 10 or 5)")
    ap.add_argument("--noise-wav", type=Path, default=None, help="Optional real background noise .wav file")
    args = ap.parse_args()

    wavs = sorted(args.in_dir.glob("*.wav"))
    if not wavs:
        print(f"No .wav files found in {args.in_dir}. Run record_samples.py first!")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    ext_noise = None
    if args.noise_wav and args.noise_wav.exists():
        sr_n, raw_n = wavfile.read(str(args.noise_wav))
        if raw_n.ndim > 1:
            raw_n = raw_n.mean(axis=1)
        ext_noise = raw_n.astype(np.float32) / (32768.0 if raw_n.dtype == np.int16 else 1.0)

    # Band-pass filter (150-3500 Hz) for realistic room/ambient babble noise when no external wav is given
    bp = butter(2, [150, 3500], btype="bandpass", fs=16000, output="sos")

    for w in wavs:
        sr, data = wavfile.read(str(w))
        clean = data.astype(np.float32) / 32768.0 if data.dtype == np.int16 else data.astype(np.float32)

        if ext_noise is not None and len(ext_noise) >= len(clean):
            start = int(rng.integers(0, len(ext_noise) - len(clean) + 1))
            noise = ext_noise[start:start + len(clean)]
        else:
            white = rng.standard_normal(len(clean)).astype(np.float32)
            noise = sosfilt(bp, white).astype(np.float32)

        noisy = mix_at_snr(clean, noise, args.snr)
        pcm16 = np.clip(noisy * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(str(args.out_dir / w.name), sr, pcm16)

    print(f"Generated {len(wavs)} noisy files at SNR={args.snr} dB in: {args.out_dir}")
    print(f"Evaluate with: python evaluate.py --audio-dir {args.out_dir} --out results_{args.out_dir.name}.csv")


if __name__ == "__main__":
    main()
