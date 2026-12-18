"""
Technical Evaluation Script for Voice Chess (Chapter 5).
Computes WER, S/D/I, Average Latency (ms), RTF, and SAN Move Accuracy
against data/ground_truth.csv.

Usage:
    python evaluate.py --audio-dir data/audio/baseline --out results_baseline.csv
    python evaluate.py --audio-dir data/audio/e1_noise --out results_e1.csv

Optional: add a `fen` column to ground_truth.csv (position BEFORE the move). Then the evaluation also
uses legal-move context (prompt biasing + recovery) exactly like the live app.
"""

import argparse
import csv
from pathlib import Path

from jiwer import process_words

from asr_engine import LocalStreamingASR
import chess
from chess_parser import (normalize_chess_text, normalize_for_wer, parse_chess_command,
                          resolve_move_on_board, legal_moves_prompt)


def evaluate_folder(audio_dir: Path, gt_csv: Path, out_csv: Path, model_size: str):
    asr = LocalStreamingASR(model_size=model_size)

    with open(gt_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    refs_all, hyps_all = [], []
    latencies, rtfs = [], []
    san_matches = 0
    evaluated_count = 0

    for row in rows:
        wav_path = audio_dir / row["filename"]
        if not wav_path.exists():
            print(f"[SKIP] Missing audio file: {wav_path}")
            continue

        evaluated_count += 1
        fen = (row.get("fen") or "").strip()
        board = chess.Board(fen) if fen else None
        asr.context_provider = (lambda b=board: legal_moves_prompt(b)) if board else None
        out = asr.transcribe_file(str(wav_path))
        raw_hyp = out["text"]

        raw_ref, raw_hyp_n = normalize_chess_text(row["reference_text"]), normalize_chess_text(raw_hyp)
        wer_raw = process_words(raw_ref, raw_hyp_n if raw_hyp_n else "<empty>").wer
        norm_ref = normalize_for_wer(row["reference_text"])   # 'E4.' == 'e four'
        norm_hyp = normalize_for_wer(raw_hyp)

        refs_all.append(norm_ref)
        hyps_all.append(norm_hyp)
        latencies.append(out["latency_ms"])
        rtfs.append(out["rtf"])

        w_out = process_words(norm_ref, norm_hyp if norm_hyp else "<empty>")
        parsed = resolve_move_on_board(raw_hyp, board) if board else parse_chess_command(raw_hyp)

        exp = row["expected_san"]
        if exp.startswith("CMD_"):
            got = f"CMD_{parsed.get('command')}" if parsed.get("type") == "command" else None
        else:
            got = parsed.get("san")

        san_ok = (got == exp)
        if san_ok:
            san_matches += 1

        results.append({
            "filename": row["filename"],
            "category": row["category"],
            "reference": norm_ref,
            "hypothesis": norm_hyp,
            "expected_san": exp,
            "predicted_san": got or "",
            "san_exact_match": san_ok,
            "wer": round(w_out.wer, 4),
            "wer_raw": round(wer_raw, 4),
            "substitutions": w_out.substitutions,
            "deletions": w_out.deletions,
            "insertions": w_out.insertions,
            "latency_ms": out["latency_ms"],
            "rtf": out["rtf"],
        })

    if evaluated_count == 0:
        print(f"No .wav files found in {audio_dir}. Record your test samples first!")
        return

    overall = process_words(refs_all, [h if h else "<empty>" for h in hyps_all])
    avg_lat = sum(latencies) / len(latencies)
    avg_rtf = sum(rtfs) / len(rtfs)
    san_acc = (san_matches / evaluated_count) * 100.0

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Samples Evaluated : {evaluated_count}")
    print(f"Overall WER (chess-normalised) : {overall.wer * 100:.2f}% (S={overall.substitutions}, D={overall.deletions}, I={overall.insertions})")
    print(f"Avg Latency       : {avg_lat:.1f} ms")
    print(f"Avg RTF           : {avg_rtf:.3f} (< 1.0 = real-time)")
    print(f"SAN Move Accuracy : {san_acc:.1f}% ({san_matches}/{evaluated_count})")
    print(f"Detailed CSV saved: {out_csv}")
    print("====================================================\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, required=True, help="Folder containing sample_01.wav..sample_25.wav")
    ap.add_argument("--gt", type=Path, default=Path("data/ground_truth.csv"))
    ap.add_argument("--out", type=Path, default=Path("evaluation_results.csv"))
    ap.add_argument("--model", type=str, default=None, help="default: env ASR_MODEL or base.en (same as the app)")
    args = ap.parse_args()

    evaluate_folder(args.audio_dir, args.gt, args.out, args.model)
