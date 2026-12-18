import argparse
import csv
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

SAMPLE_RATE = 16000


def record_until_enter() -> np.ndarray:
    chunks = []

    def callback(indata, frames, time_info, status):
        chunks.append(indata[:, 0].copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        input("   [REC] Recording... Speak now, then press ENTER to stop! ")

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


def main():
    ap = argparse.ArgumentParser(description="Interactive 16kHz WAV recorder for ground_truth.csv")
    ap.add_argument("--gt", type=Path, default=Path("data/ground_truth.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/audio/baseline"),
                    help="Output folder (e.g. data/audio/baseline or data/audio/speaker2)")
    ap.add_argument("--overwrite", action="store_true", help="Re-record even if file already exists")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.gt, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("=" * 60)
    print(f"Target folder : {args.out}")
    print(f"Total samples : {len(rows)}")
    print("Instructions  : Press ENTER -> speak the phrase -> press ENTER.")
    print("=" * 60)

    idx = 0
    while idx < len(rows):
        row = rows[idx]
        wav_path = args.out / row["filename"]

        if wav_path.exists() and not args.overwrite:
            print(f"[{idx + 1}/{len(rows)}] {row['filename']} already exists, skipping (use --overwrite to redo).")
            idx += 1
            continue

        print(f"\n[{idx + 1}/{len(rows)}] File: {row['filename']}  ({row['category']})")
        print(f"   SAY THIS  >>>   {row['reference_text']}   <<<")
        cmd = input("   Press ENTER to start recording ('s' to skip, 'q' to quit): ").strip().lower()

        if cmd == "q":
            print("Stopped early. You can run the script again anytime to continue where you left off!")
            break
        if cmd == "s":
            idx += 1
            continue

        audio = record_until_enter()
        duration = len(audio) / SAMPLE_RATE
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0

        if duration < 0.25 or peak < 0.005:
            print(f"   [WARNING] Audio too short ({duration:.2f}s) or mic silent (peak={peak:.4f}). Let's try again!")
            continue

        # Save as standard 16-bit 16kHz Mono PCM WAV
        pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(str(wav_path), SAMPLE_RATE, pcm16)

        nxt = input(f"   Saved ({duration:.2f}s, peak={peak:.2f}). Press ENTER for next, or 'r' to redo: ").strip().lower()
        if nxt == "r":
            if wav_path.exists():
                wav_path.unlink()
            continue

        idx += 1

    print("\nDone! Run evaluation with:")
    print(f"  python evaluate.py --audio-dir {args.out} --out results_{args.out.name}.csv")


if __name__ == "__main__":
    main()
