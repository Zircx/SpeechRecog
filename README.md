# Real-Time Voice Chess (100% Local ASR)

Final Project starter for **COMP6822001 — Speech Recognition** (BINUS University).
100% local real-time streaming Speech Recognition (`faster-whisper`) + `python-chess` rule validation + Legal-Move Phonetic Disambiguation + offline interactive chessboard UI.

## Project Structure
- `asr_engine.py` — Continuous 16 kHz mic capture + energy VAD + local `faster-whisper` streaming (`partial` → `updated` → `final`) with Latency & RTF telemetry.
- `chess_parser.py` — Speech-to-SAN parser with homophone handling (`night` → `knight`, `see` → `c`, `be` → `b`) and E-set phonetic legal-move disambiguation (`board.legal_moves`).
- `app.py` — Local FastAPI + WebSocket backend (`python-chess`), supporting **Free Analysis** mode and **Vs Local Bot** mode.
- `static/index.html` — 100% offline interactive 8×8 chessboard UI + live partial transcript, latency, RTF, and move history.
- `evaluate.py` — Automated WER, S/D/I, Latency, RTF, and SAN Accuracy evaluation script for Chapter 5.
- `data/ground_truth.csv` — 25 chess test utterances (including E-set confusable files `b, c, d, e, g`).

## Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Real-Time Application
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser and click **Start Listening**.

Optional environment variables:
- `$env:ASR_MODEL = "tiny.en"` (fastest on CPU) or `"base.en"` (default)
- `$env:ASR_DEVICE = "cuda"` and `$env:ASR_COMPUTE_TYPE = "float16"` (if using NVIDIA GPU)

## Run Technical Evaluation (Chapter 5)
Put your recorded `.wav` files (`sample_01.wav`..`sample_25.wav`) into `data/audio/baseline/` (or `e1_noise/`), then run:
```powershell
python evaluate.py --audio-dir data/audio/baseline --out results_baseline.csv
```

## Academic Integrity Reminder (Section 21)
Document your use of AI tools in the **AI Usage Log** of your Technical Report, verify all code and metrics empirically on your own machine, and conduct user testing with at least **5 real target users**.

## Accuracy improvements (v2)
- **Legal-move matching** (`chess_parser.py`): every legal move is scored with a phonetic-weighted cost (E-set b/c/d/e/g, a/h, dropped or extra "takes", missing piece word). Auto-plays only if the best move is clearly better than the runner-up; otherwise shows *"Did you mean Nbd2 or Nfd2?"* / closest legal moves instead of guessing.
- **Contextual prompt biasing** (`asr_engine.py`): Whisper's prompt contains the legal moves of the current position.
- **Audio preprocessing**: DC removal, 80 Hz high-pass, capped gain normalisation, tail padding.
- **Adaptive VAD**: threshold follows the background noise floor, with hysteresis.
- **Greedy for partials, beam-5 for final**, plus hallucination / prompt-echo / low-confidence guards.
- `evaluate.py` reports raw WER and chess-normalised WER (`E4.` == `e four`) and supports an optional `fen` column.
- `python test_chess_parser.py` runs parser tests on clean text, realistic Whisper output and board-aware recovery.
- Better model: `$env:ASR_MODEL = "small.en"` (more accurate; check latency on your laptop).
