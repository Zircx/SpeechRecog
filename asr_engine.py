import os
import queue
import re
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 16000
BLOCK_DURATION = 0.05
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

BASE_PROMPT = "Chess game. Knight to F3. Bishop takes C4. E4. D5. Castle kingside."
HIGHPASS_FILTER = butter(2, 80, btype="highpass", fs=SAMPLE_RATE, output="sos")
IGNORED_PHRASES = {"thank you", "thanks for watching", "you", "bye", "thank you for watching"}


def preprocess_audio(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio

    # Remove DC offset and low-frequency rumble (< 80 Hz)
    audio = audio - float(np.mean(audio))
    audio = sosfilt(HIGHPASS_FILTER, audio).astype(np.float32)

    # Normalize volume with a gain cap so background noise isn't amplified too much
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        gain = min(0.7 / peak, 8.0)
        if gain > 1.0:
            audio = audio * gain

    pad = np.zeros(int(0.2 * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([pad, audio, pad]).astype(np.float32)


class LocalStreamingASR:
    def __init__(
        self,
        model_size: str = None,
        device: str = None,
        compute_type: str = None,
        vad_threshold: float = 0.015,
        partial_interval: float = 0.45,
        silence_duration: float = 0.95,
        max_utterance_sec: float = 8.0,
        context_provider=None,
    ):
        self.model_size = model_size or os.getenv("ASR_MODEL", "base.en")
        self.device = device or os.getenv("ASR_DEVICE", "cpu")
        self.compute_type = compute_type or os.getenv("ASR_COMPUTE_TYPE", "int8")

        self.vad_threshold = vad_threshold
        self.partial_interval = partial_interval
        self.silence_duration = silence_duration
        self.max_utterance_sec = max_utterance_sec
        self.context_provider = context_provider

        print(f"[ASR] Loading faster-whisper '{self.model_size}' on {self.device} ({self.compute_type})...")
        t0 = time.perf_counter()
        self.model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        print(f"[ASR] Ready in {time.perf_counter() - t0:.2f}s.")

        self._audio_queue = queue.Queue()
        self._running = False
        self._stream = None
        self._worker_thread = None
        self._callback = None
        self.last_confidence = 0.0

    def _build_prompt(self) -> str:
        if self.context_provider is None:
            return BASE_PROMPT
        try:
            return f"{BASE_PROMPT} {self.context_provider()}"
        except Exception:
            return BASE_PROMPT

    def _transcribe_array(self, audio: np.ndarray, final: bool = True):
        audio_duration = len(audio) / SAMPLE_RATE
        prompt = self._build_prompt()
        processed = preprocess_audio(audio)

        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(
            processed,
            language="en",
            beam_size=5 if final else 1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            without_timestamps=True,
            no_speech_threshold=0.6,
            vad_filter=False,
        )

        parts = []
        logprobs = []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            parts.append(seg.text.strip())
            logprobs.append(seg.avg_logprob)

        text = " ".join(parts).strip()
        elapsed = time.perf_counter() - t0

        # Filter common Whisper hallucinations or echoed prompt text
        cleaned = re.sub(r"[^\w\s]", "", text.lower()).strip()
        if cleaned in IGNORED_PHRASES:
            text = ""
        else:
            words = cleaned.split()
            prompt_words = set(re.sub(r"[^\w\s]", " ", prompt.lower()).split())
            if len(words) >= 8 and sum(w in prompt_words for w in words) / len(words) >= 0.8:
                text = ""

        self.last_confidence = float(np.exp(np.mean(logprobs))) if logprobs else 0.0
        latency_ms = elapsed * 1000.0
        rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
        return text, latency_ms, rtf

    def transcribe_file(self, wav_path: str) -> dict:
        sr, data = wavfile.read(wav_path)
        if data.ndim > 1:
            data = data.mean(axis=1)

        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        else:
            audio = data.astype(np.float32)

        if sr != SAMPLE_RATE:
            target_len = int((len(audio) / sr) * SAMPLE_RATE)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, target_len),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)

        text, latency_ms, rtf = self._transcribe_array(audio, final=True)
        return {
            "text": text,
            "latency_ms": round(latency_ms, 1),
            "rtf": round(rtf, 3),
            "audio_duration_s": round(len(audio) / SAMPLE_RATE, 2),
        }

    def start(self, on_event):
        if self._running:
            return
        self._callback = on_event
        self._running = True

        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

        def audio_callback(indata, frames, time_info, status):
            if self._running:
                self._audio_queue.put(indata[:, 0].copy())

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            callback=audio_callback,
        )
        self._stream.start()

        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()
        self._emit({"event": "status", "status": "listening"})

    def stop(self):
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

        self._emit({"event": "status", "status": "stopped"})

    def _emit(self, payload: dict):
        if self._callback:
            self._callback(payload)

    def _process_loop(self):
        pre_speech_blocks = int(0.25 / BLOCK_DURATION)
        pre_buffer = deque(maxlen=pre_speech_blocks)

        utterance_chunks = []
        in_speech = False
        silence_blocks = 0
        silence_limit = int(self.silence_duration / BLOCK_DURATION)
        max_blocks = int(self.max_utterance_sec / BLOCK_DURATION)

        last_partial_time = 0.0
        last_level_time = 0.0
        noise_floor = None

        while self._running:
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            rms = float(np.sqrt(np.mean(chunk ** 2))) #mengkur keras lembut suara
            now = time.perf_counter()

            if now - last_level_time >= 0.10:
                self._emit({"event": "level", "rms": round(min(rms * 10.0, 1.0), 3)})
                last_level_time = now

            if noise_floor is None:
                noise_floor = rms

            threshold = max(self.vad_threshold, noise_floor * 3.0)
            active_threshold = threshold * 0.7 if in_speech else threshold
            is_speech = rms >= active_threshold

            if not in_speech and not is_speech:
                noise_floor = 0.97 * noise_floor + 0.03 * rms

            if not in_speech:
                pre_buffer.append(chunk)
                if is_speech:
                    in_speech = True
                    silence_blocks = 0
                    utterance_chunks = list(pre_buffer)
                    last_partial_time = now
                    self._emit({"event": "status", "status": "speaking"})
            else:
                utterance_chunks.append(chunk)
                if is_speech:
                    silence_blocks = 0
                else:
                    silence_blocks += 1

                # Stream partial update while user is speaking
                if (now - last_partial_time >= self.partial_interval) and len(utterance_chunks) >= 5:
                    audio_np = np.concatenate(utterance_chunks)
                    text, latency_ms, rtf = self._transcribe_array(audio_np, final=False)
                    if text:
                        self._emit({
                            "event": "partial",
                            "text": text,
                            "latency_ms": round(latency_ms, 1),
                            "rtf": round(rtf, 3),
                        })
                    last_partial_time = time.perf_counter()

                # Commit final transcript when user stops speaking
                if silence_blocks >= silence_limit or len(utterance_chunks) >= max_blocks:
                    audio_np = np.concatenate(utterance_chunks)
                    if len(audio_np) >= int(0.30 * SAMPLE_RATE):
                        text, latency_ms, rtf = self._transcribe_array(audio_np, final=True)
                        if text:
                            self._emit({
                                "event": "final",
                                "confidence": round(self.last_confidence, 3),
                                "text": text,
                                "latency_ms": round(latency_ms, 1),
                                "rtf": round(rtf, 3),
                            })

                    in_speech = False
                    silence_blocks = 0
                    utterance_chunks = []
                    pre_buffer.clear()
                    self._emit({"event": "status", "status": "listening"})
