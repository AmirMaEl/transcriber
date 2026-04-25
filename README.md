# Transcriber

A desktop app that turns any audio recording into a written transcript and a
plain-language summary — entirely on your own machine. Drop in a file (or
record from your microphone), and the app:

1. **Transcribes** the audio with [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
   (a GPU-accelerated build of OpenAI's Whisper).
2. **Identifies who said what** — optional speaker diarization labels each
   line `Speaker 1:`, `Speaker 2:`, …
3. **Summarizes** the transcript with a local LLM running through
   [Ollama](https://ollama.com) (Llama 3, Mistral, Qwen, …).

Nothing is uploaded. No API keys. No cloud. Audio, transcripts, and summaries
never leave your computer.

---

## What it's for

- Turning meeting / call / lecture / interview / podcast recordings into
  searchable text.
- Getting a one-paragraph (or bulleted, or action-item) summary of *everything
  that was said* in a recording, without listening to it again.
- Doing the above on **sensitive material** that you cannot send to a
  cloud transcription service.

---

## Features

- Drag-and-drop or browse for audio files (`mp3`, `wav`, `m4a`, `mp4`, `flac`, `ogg`).
- Live microphone recording with a VU meter.
- **Streaming** transcription — segments appear in the panel as Whisper
  produces them; you don't wait for the whole file.
- **Speaker diarization** (optional) — groups consecutive lines by speaker
  using Resemblyzer voice embeddings + agglomerative clustering. Speakers are
  numbered by first appearance.
- **GPU auto-detection** — uses CUDA `float16` when an NVIDIA GPU is
  available, falls back to CPU `int8` cleanly.
- **Local LLM summarization** with streaming tokens. Built-in styles:
  Concise · Detailed · Bullet Points · Action Items.
- **Custom prompt** field — type your own instruction (e.g. *"Translate to
  French and list decisions"*) and it overrides the preset style.
- One-click copy on both the transcript and summary panels.

---

## How it works

```
audio file / mic ─► faster-whisper ─► segments ─► (optional) Resemblyzer
                                          │              + clustering
                                          ▼                    │
                                 transcript panel ◄────────────┘
                                          │
                                          ▼
                                Ollama (local) ─► summary panel
```

Each stage runs in its own QThread so the UI stays responsive. The Whisper
model weights are cached at `~/.cache/huggingface/hub/` after the first run;
the LLM weights live wherever Ollama keeps them (`~/.ollama/models/`).

---

## Setup

### 1. Python environment (conda — recommended)

```bash
conda env create -f environment.yml
conda activate transcriber
```

Installs Python 3.12, PyQt6, native PortAudio, sounddevice, numpy/scipy,
faster-whisper, Resemblyzer, scikit-learn, and the CUDA-12 runtime wheels for
NVIDIA GPUs (Linux x86_64). No `sudo apt` required.

#### Linux/WSL microphone setup

Conda's PortAudio talks ALSA only, so on WSL/PulseAudio mics you need a
one-time bridge. Drop this into `~/.asoundrc`:

```
pcm.!default { type pulse  server "unix:/mnt/wslg/PulseServer" }
ctl.!default { type pulse  server "unix:/mnt/wslg/PulseServer" }
```

On a regular Linux desktop, omit the `server` lines. Verify with:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

You should see a `default` device with `max_input_channels > 0`.

Alternative (pip / venv):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Linux/WSL also need:
sudo apt install -y libportaudio2 libasound2-plugins
```

### 2. CUDA (optional but recommended)

GPU detection uses CTranslate2 (shipped with `faster-whisper`) — no PyTorch
needed for transcription. The env pins `nvidia-cublas-cu12` and
`nvidia-cudnn-cu12` so the CUDA runtime libraries are installed via pip; the
app preloads them at startup, so `LD_LIBRARY_PATH` doesn't need to be set.

If `nvidia-smi` works in your terminal, the app will show the GPU name in the
sidebar and run Whisper in `float16`. Without CUDA it falls back to CPU
`int8` quantization — slower but functional.

> Whisper model weights download on first use (large-v3 ≈ 3 GB).
> Diarization uses Resemblyzer's tiny encoder (~17 MB, bundled with the pip
> package) and always runs on CPU.

### 3. Ollama

Install Ollama from <https://ollama.com> and pull at least one model:

```bash
ollama pull llama3          # ~4.7 GB, good general-purpose default
ollama pull mistral         # smaller alternative
ollama pull qwen3           # reasoning model — also works
ollama serve                # API on http://localhost:11434
```

The app probes `http://localhost:11434/api/tags` at startup and pre-fills the
*Ollama Model* field with the first model it finds.

### 4. Run

```bash
conda activate transcriber
python main.py
```

#### Windows shortcut

If you're on Windows + WSL, you can put a clickable Desktop shortcut that
launches the WSL app via WSLg with one PowerShell command:

```powershell
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\Transcriber.lnk")
$lnk.TargetPath = "$env:SystemRoot\System32\wsl.exe"
$lnk.Arguments  = '-d Ubuntu -- bash -lc "source ~/anaconda3/etc/profile.d/conda.sh && conda activate transcriber && cd ~/projects/transcriber && python main.py"'
$lnk.IconLocation = "$env:SystemRoot\System32\imageres.dll,-94"
$lnk.WindowStyle  = 7
$lnk.Save()
```

Adjust the conda path / distro / project path to match your setup.

---

## Usage

1. **Load audio** — drag a file onto the drop area, click *Browse File…*, or
   click *● Record Microphone* and *■ Stop* when done.
2. **Choose model** — pick a Whisper size; confirm the Ollama model name.
3. **(Optional) Tick "Identify speakers"** if the recording has more than one
   voice and you want labels.
4. **Transcribe** — click *▶ Transcribe*. Segments stream into the left panel
   in real time. If diarization is enabled, the panel re-renders with
   `Speaker N:` prefixes once embedding/clustering finishes (~10–30 s of
   extra CPU work).
5. **Summarize** — once transcription is done, click *✦ Summarize*. Tokens
   stream into the right panel.
   - Pick a preset style, **or** type your own instruction in the *Custom
     prompt* box (it overrides the style if non-empty).
6. **Copy** — *Copy* button above each panel.

---

## Whisper model size guide

| Model     | VRAM   | Speed (GPU) | Notes                      |
|-----------|--------|-------------|----------------------------|
| tiny      | ~1 GB  | very fast   | Low accuracy               |
| base      | ~1 GB  | fast        | Good for clear speech      |
| small     | ~2 GB  | fast        | Balanced                   |
| medium    | ~5 GB  | moderate    | High accuracy              |
| large-v2  | ~10 GB | slower      | Best accuracy (older)      |
| large-v3  | ~10 GB | slower      | Best accuracy (latest)     |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot connect to Ollama` | Run `ollama serve` in a separate terminal |
| App hangs at "Transcribing…" on first run | Whisper model is downloading — wait for it to finish |
| `libcublas.so.12 is not found` | `pip install -r requirements.txt` (pulls the CUDA wheels); ensure `nvidia-smi` works |
| CUDA not detected | `python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"` should print `≥ 1` |
| No microphone input | `python -c "import sounddevice; print(sounddevice.query_devices())"`; on WSL check `~/.asoundrc` |
| Summary never appears | The Ollama model name in the sidebar must match a model you've pulled; check `ollama list` |
| Diarization labels look off | Lower `distance_threshold` in `workers.py` (`0.75` → `0.65`) for stricter speaker splitting |

---

## Stack

PyQt6 · faster-whisper / CTranslate2 · Resemblyzer · scikit-learn · Ollama

## License

MIT.
