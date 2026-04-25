import json
import tempfile
import numpy as np
import requests
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal


class TranscriptionWorker(QThread):
    segment_ready = pyqtSignal(str, float, float)
    progress_updated = pyqtSignal(int, str)
    transcription_done = pyqtSignal(str)
    # List of (speaker_label, text, start, end) once diarization finishes.
    # Empty when diarization was disabled.
    diarized_ready = pyqtSignal(list)
    error_occurred = pyqtSignal(str)

    def __init__(self, file_path: str, model_size: str, device: str,
                 compute_type: str, diarize: bool = False):
        super().__init__()
        self.file_path = file_path
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.diarize = diarize
        self._active = True

    def stop(self):
        self._active = False

    def run(self):
        try:
            from faster_whisper import WhisperModel

            self.progress_updated.emit(5, f"Loading Whisper '{self.model_size}' on {self.device.upper()}…")
            model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )

            self.progress_updated.emit(25, "Transcribing…")
            segments, info = model.transcribe(
                self.file_path,
                beam_size=5,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )

            parts = []
            collected = []  # (text, start, end) for diarization
            seg_count = 0
            for segment in segments:
                if not self._active:
                    break
                text = segment.text.strip()
                if text:
                    self.segment_ready.emit(text, segment.start, segment.end)
                    parts.append(text)
                    collected.append((text, float(segment.start), float(segment.end)))
                    seg_count += 1
                    pct = min(25 + seg_count * 2, 95)
                    self.progress_updated.emit(pct, f"Segment {seg_count} — {segment.start:.1f}s")

            self.progress_updated.emit(100, "Transcription complete")
            self.transcription_done.emit(" ".join(parts))

            if self._active and self.diarize and collected:
                try:
                    self._run_diarization(collected)
                except Exception as exc:
                    # Diarization is optional — fail soft.
                    self.error_occurred.emit(f"Diarization failed: {exc}")

        except Exception as exc:
            self.error_occurred.emit(f"Transcription error: {exc}")

    # ---------------- diarization ----------------------------------------

    def _run_diarization(self, segments: list) -> None:
        """segments: list of (text, start_sec, end_sec). Computes a speaker
        embedding per segment with Resemblyzer, clusters with agglomerative
        cosine distance, and emits diarized_ready with speaker-labeled rows.
        """
        # Keep torch off CUDA — CTranslate2 has already preloaded a cuBLAS
        # via ctypes for Whisper, and torch initializing CUDA on top of
        # that segfaults inside Qt. Resemblyzer is plenty fast on CPU.
        import os
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        import torch  # noqa: F401  — imported here so the env var takes effect

        import numpy as np
        from faster_whisper.audio import decode_audio
        from resemblyzer import VoiceEncoder, preprocess_wav
        from sklearn.cluster import AgglomerativeClustering

        sr = 16_000
        self.progress_updated.emit(0, "Identifying speakers — loading audio…")
        audio = decode_audio(self.file_path, sampling_rate=sr)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        self.progress_updated.emit(10, "Identifying speakers — loading encoder…")
        encoder = VoiceEncoder(device="cpu", verbose=False)

        embeds = []
        kept = []  # indices of segments long enough to embed
        for i, (_text, s, e) in enumerate(segments):
            if not self._active:
                return
            a = int(max(0.0, s) * sr)
            b = int(min(len(audio) / sr, e) * sr)
            slice_ = audio[a:b]
            # Resemblyzer needs ~0.4s minimum after its internal VAD trim;
            # be generous here.
            if len(slice_) < int(0.6 * sr):
                continue
            try:
                wav = preprocess_wav(slice_, source_sr=sr)
            except Exception:
                continue
            if len(wav) < int(0.4 * sr):
                continue
            embeds.append(encoder.embed_utterance(wav))
            kept.append(i)
            self.progress_updated.emit(
                10 + int(80 * (i + 1) / len(segments)),
                f"Embedding speaker {i + 1}/{len(segments)}…",
            )

        labeled = [None] * len(segments)
        if not embeds:
            # Couldn't embed anything — label all as Speaker 1.
            for i in range(len(segments)):
                t, s, e = segments[i]
                labeled[i] = ("Speaker 1", t, s, e)
            self.diarized_ready.emit(labeled)
            return

        X = np.vstack(embeds)
        if len(embeds) == 1:
            cluster_ids = np.array([0])
        else:
            clusterer = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=0.75,
                metric="cosine",
                linkage="average",
            )
            cluster_ids = clusterer.fit_predict(X)

        # Renumber clusters by first-appearance order so label "Speaker 1"
        # is whoever talks first.
        order = {}
        for cid in cluster_ids:
            if cid not in order:
                order[cid] = len(order) + 1
        labels_by_kept = [f"Speaker {order[c]}" for c in cluster_ids]

        # Assign labels to segments. For too-short segments, inherit the
        # previous segment's label (or the next one if at the start).
        last_label = None
        kept_iter = iter(zip(kept, labels_by_kept))
        next_kept = next(kept_iter, None)
        for i, (text, s, e) in enumerate(segments):
            if next_kept is not None and i == next_kept[0]:
                last_label = next_kept[1]
                next_kept = next(kept_iter, None)
            labeled[i] = (last_label or "Speaker 1", text, s, e)

        self.progress_updated.emit(100, f"Identified {len(order)} speaker(s)")
        self.diarized_ready.emit(labeled)


class LLMWorker(QThread):
    token_ready = pyqtSignal(str)
    llm_done = pyqtSignal()
    error_occurred = pyqtSignal(str)

    PROMPTS = {
        "Concise": (
            "Write a concise 2–3 sentence summary of the following transcript:\n\n"
        ),
        "Detailed": (
            "Write a detailed, comprehensive summary of the following transcript, "
            "covering all key topics and points discussed:\n\n"
        ),
        "Bullet Points": (
            "Summarize the following transcript as a clear bulleted list of key points:\n\n"
        ),
        "Action Items": (
            "Extract all action items, tasks, decisions, and next steps from the following "
            "transcript. Format as a numbered list:\n\n"
        ),
    }

    def __init__(
        self,
        transcript: str,
        model_name: str,
        style: str,
        base_url: str = "http://localhost:11434",
        custom_prompt: str | None = None,
    ):
        super().__init__()
        self.transcript = transcript
        self.model_name = model_name
        self.style = style
        self.custom_prompt = custom_prompt
        self.base_url = base_url.rstrip("/")
        self._active = True

    def stop(self):
        self._active = False

    def run(self):
        try:
            if self.custom_prompt:
                # User-supplied instruction; append the transcript so the model
                # has the source material to work with.
                prompt = (
                    f"{self.custom_prompt.strip()}\n\nTranscript:\n{self.transcript}"
                )
            else:
                prefix = self.PROMPTS.get(self.style, self.PROMPTS["Concise"])
                prompt = prefix + self.transcript

            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": True,
                    # Skip <think> phase on reasoning models (qwen3, deepseek-r1,
                    # etc.) — the user wants the summary, not the chain-of-thought.
                    # Ignored by non-reasoning models.
                    "think": False,
                },
                stream=True,
                timeout=120,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if not self._active:
                    break
                if line:
                    data = json.loads(line)
                    token = data.get("response", "")
                    # Defensive: if a reasoning model still emits thinking
                    # content (some servers ignore think:false), surface it
                    # so the UI never appears frozen.
                    if not token:
                        token = data.get("thinking", "")
                    if token:
                        self.token_ready.emit(token)
                    if data.get("done", False):
                        break

            self.llm_done.emit()

        except requests.ConnectionError:
            self.error_occurred.emit(
                f"Cannot connect to Ollama at {self.base_url}. Is it running?"
            )
        except requests.HTTPError as exc:
            self.error_occurred.emit(f"Ollama HTTP error: {exc}")
        except Exception as exc:
            self.error_occurred.emit(f"LLM error: {exc}")


class RecordingWorker(QThread):
    recording_stopped = pyqtSignal(str)   # temp WAV file path
    level_updated = pyqtSignal(float)     # 0.0–1.0 for VU meter
    error_occurred = pyqtSignal(str)

    SAMPLE_RATE = 16_000

    def __init__(self):
        super().__init__()
        self._recording = True
        self._chunks: list[np.ndarray] = []

    def stop(self):
        self._recording = False

    def run(self):
        try:
            import sounddevice as sd
            import scipy.io.wavfile as wav

            def callback(indata, frames, time_info, status):
                if self._recording:
                    self._chunks.append(indata.copy())
                    level = float(np.abs(indata).mean())
                    self.level_updated.emit(min(level * 12.0, 1.0))

            with sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=callback,
                blocksize=int(self.SAMPLE_RATE * 0.1),
            ):
                while self._recording:
                    self.msleep(50)

            if not self._chunks:
                self.error_occurred.emit("No audio was captured.")
                return

            audio = np.concatenate(self._chunks).flatten()
            audio_int16 = (audio * 32_767).astype(np.int16)

            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            wav.write(tmp.name, self.SAMPLE_RATE, audio_int16)
            self.recording_stopped.emit(tmp.name)

        except ImportError:
            self.error_occurred.emit(
                "sounddevice / scipy not installed — run: pip install sounddevice scipy"
            )
        except OSError as exc:
            msg = str(exc)
            if "PortAudio" in msg:
                self.error_occurred.emit(
                    "PortAudio not installed. Linux/WSL: sudo apt install libportaudio2. "
                    "macOS: brew install portaudio. "
                    "(WSL also needs microphone access — see README.)"
                )
            elif "default input device" in msg.lower() or "no input" in msg.lower():
                self.error_occurred.emit(
                    "No microphone detected. On WSL, enable mic sharing in Windows 11 "
                    "settings and restart WSL (wsl --shutdown)."
                )
            else:
                self.error_occurred.emit(f"Recording error: {exc}")
        except Exception as exc:
            self.error_occurred.emit(f"Recording error: {exc}")
