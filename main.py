import sys
from pathlib import Path


def _preload_cuda_libs() -> None:
    """Load NVIDIA CUDA .so's bundled in nvidia-* pip packages so CTranslate2
    can find libcublas / libcudnn without the user setting LD_LIBRARY_PATH.

    No-op on Windows/macOS and when the pip wheels aren't installed.
    """
    if sys.platform != "linux":
        return
    import ctypes
    import site
    candidates: list[Path] = []
    for base in site.getsitepackages() + [site.getusersitepackages()]:
        base_path = Path(base) / "nvidia"
        if not base_path.is_dir():
            continue
        # Only the cuBLAS-12 + cuDNN-9 dirs CTranslate2 actually needs.
        # Skip everything else (libnvblas etc. would intercept CPU BLAS
        # process-wide and break torch / numpy when diarization runs).
        for sub in ("cublas/lib", "cudnn/lib"):
            p = base_path / sub
            if p.is_dir():
                candidates.append(p)
    order = {"cublas": 0, "cudnn": 1}
    candidates.sort(key=lambda p: order.get(p.parent.name, 99))
    for libdir in candidates:
        for so in sorted(libdir.glob("lib*.so*")):
            # Hard-skip NVBLAS: it's a host-side BLAS interceptor that
            # routes calls to GPU. Loading it RTLD_GLOBAL hijacks every
            # BLAS call in-process and crashes CPU paths (torch, numpy).
            if "nvblas" in so.name.lower():
                continue
            try:
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass  # Loader may reject stubs/duplicates; ignore.


_preload_cuda_libs()


from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QLineEdit,
    QTextEdit,
    QProgressBar,
    QFileDialog,
    QSplitter,
    QFrame,
    QSpacerItem,
    QSizePolicy,
    QCheckBox,
)
from PyQt6.QtCore import (
    Qt, QTimer, pyqtSignal, pyqtSlot,
    qInstallMessageHandler, QtMsgType,
)
from PyQt6.QtGui import QTextCursor, QGuiApplication, QDragEnterEvent, QDropEvent

from workers import TranscriptionWorker, LLMWorker, RecordingWorker


# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------

def _detect_ollama_model(base_url: str = "http://localhost:11434") -> str:
    """Return the name of the first installed Ollama model, or "llama3" as a
    placeholder if Ollama isn't running / has no models. Avoids the common
    failure mode where the field defaults to a model the user hasn't pulled."""
    try:
        import requests
        r = requests.get(f"{base_url}/api/tags", timeout=1.5)
        r.raise_for_status()
        models = r.json().get("models") or []
        if models:
            # Prefer a non-reasoning / smaller model if obvious, else first one.
            names = [m.get("name") or m.get("model") for m in models if m.get("name") or m.get("model")]
            for preferred in ("llama3", "llama3.1", "mistral", "phi3"):
                for n in names:
                    if n.startswith(preferred):
                        return n
            if names:
                return names[0]
    except Exception:
        pass
    return "llama3"


def detect_gpu() -> tuple[bool, str | None, str, str]:
    """Returns (has_cuda, gpu_name, device, compute_type).

    Uses CTranslate2 (shipped with faster-whisper) for CUDA detection so torch
    is not required. Falls back to torch if available, then to CPU.
    """
    has_cuda = False
    try:
        import ctranslate2
        has_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except Exception:
            pass

    if not has_cuda:
        return False, None, "cpu", "int8"

    name: str | None = None
    try:
        import torch
        name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    if not name:
        try:
            import subprocess
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=2,
            )
            if out.returncode == 0:
                name = out.stdout.strip().splitlines()[0] if out.stdout.strip() else None
        except Exception:
            pass
    return True, name or "CUDA GPU", "cuda", "float16"


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------

STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1a1a1a;
    color: #d4d4d4;
    font-family: Consolas, "Courier New", monospace;
    font-size: 12px;
}

QFrame#sidebar {
    background-color: #202020;
    border-right: 1px solid #2e2e2e;
}

QFrame#drop_area {
    border: 2px dashed #3a3a3a;
    border-radius: 6px;
    background-color: #252525;
    min-height: 90px;
}

QLabel#section_header {
    color: #555555;
    font-size: 9px;
    letter-spacing: 2px;
}

QLabel#gpu_badge {
    background-color: #162416;
    color: #4caf50;
    border: 1px solid #2e5c2e;
    border-radius: 9px;
    padding: 2px 10px;
    font-size: 10px;
}

QLabel#cpu_badge {
    background-color: #252010;
    color: #ff9800;
    border: 1px solid #5c4a20;
    border-radius: 9px;
    padding: 2px 10px;
    font-size: 10px;
}

QPushButton {
    background-color: #2a2a2a;
    color: #d4d4d4;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    padding: 6px 12px;
}

QPushButton:hover {
    background-color: #353535;
    border-color: #5b8af5;
}

QPushButton:pressed {
    background-color: #1a1a1a;
}

QPushButton:disabled {
    color: #555555;
    border-color: #2a2a2a;
}

QPushButton#btn_record {
    background-color: #2a1515;
    color: #e06c6c;
    border-color: #6b2020;
}

QPushButton#btn_record:hover {
    background-color: #3a1e1e;
    border-color: #e06c6c;
}

QPushButton#btn_transcribe {
    background-color: #162516;
    color: #6bbf6b;
    border-color: #2e5c2e;
}

QPushButton#btn_transcribe:hover {
    background-color: #1e351e;
    border-color: #6bbf6b;
}

QPushButton#btn_summarize {
    background-color: #161625;
    color: #6b9bff;
    border-color: #2e2e6b;
}

QPushButton#btn_summarize:hover {
    background-color: #1e1e38;
    border-color: #6b9bff;
}

QComboBox {
    background-color: #2a2a2a;
    color: #d4d4d4;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    padding: 4px 8px;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #2a2a2a;
    color: #d4d4d4;
    border: 1px solid #3d3d3d;
    selection-background-color: #2e4a6b;
}

QLineEdit {
    background-color: #2a2a2a;
    color: #d4d4d4;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    padding: 4px 8px;
}

QLineEdit:focus {
    border-color: #5b8af5;
}

QTextEdit {
    background-color: #1a1a1a;
    color: #d4d4d4;
    border: 1px solid #2e2e2e;
    border-radius: 4px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 13px;
    selection-background-color: #2e4a6b;
}

QProgressBar {
    background-color: #252525;
    border: none;
    border-radius: 3px;
    max-height: 4px;
}

QProgressBar::chunk {
    background-color: #5b8af5;
    border-radius: 3px;
}

QSplitter::handle {
    background-color: #2e2e2e;
}

QSplitter::handle:hover {
    background-color: #5b8af5;
}

QScrollBar:vertical {
    background-color: #1a1a1a;
    width: 7px;
    border-radius: 3px;
}

QScrollBar::handle:vertical {
    background-color: #3d3d3d;
    border-radius: 3px;
    min-height: 16px;
}

QScrollBar::handle:vertical:hover {
    background-color: #5b8af5;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


# ---------------------------------------------------------------------------
# Drop area widget
# ---------------------------------------------------------------------------

class DropArea(QFrame):
    file_dropped = pyqtSignal(str)

    SUPPORTED = {".mp3", ".wav", ".m4a", ".mp4", ".flac", ".ogg"}
    _NORMAL_STYLE = ""
    _HOVER_STYLE = (
        "QFrame#drop_area { border: 2px dashed #5b8af5; "
        "background-color: #1a2535; border-radius: 6px; }"
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("drop_area")
        self.setAcceptDrops(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 10, 8, 10)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(3)

        self._icon = QLabel("↓")
        self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon.setStyleSheet("font-size: 20px; color: #444; border: none;")

        self._hint = QLabel("Drop audio file here\nmp3 · wav · m4a · mp4 · flac · ogg")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setStyleSheet("color: #555; font-size: 10px; border: none;")

        self._name = QLabel()
        self._name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._name.setStyleSheet("color: #5b8af5; font-size: 10px; border: none;")
        self._name.setWordWrap(True)

        layout.addWidget(self._icon)
        layout.addWidget(self._hint)
        layout.addWidget(self._name)

    def set_file(self, path: str) -> None:
        name = Path(path).name
        self._hint.setText("Loaded:")
        self._name.setText(name if len(name) <= 34 else name[:31] + "…")

    def reset(self) -> None:
        self._hint.setText("Drop audio file here\nmp3 · wav · m4a · mp4 · flac · ogg")
        self._name.setText("")
        self._icon.setText("↓")

    def set_mic_ready(self) -> None:
        self._hint.setText("Microphone recording ready")
        self._name.setText("")
        self._icon.setText("🎙")

    # Drag & drop events

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            path = event.mimeData().urls()[0].toLocalFile()
            if Path(path).suffix.lower() in self.SUPPORTED:
                event.acceptProposedAction()
                self.setStyleSheet(self._HOVER_STYLE)
                return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.setStyleSheet(self._NORMAL_STYLE)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setStyleSheet(self._NORMAL_STYLE)
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if Path(path).suffix.lower() in self.SUPPORTED:
                self.set_file(path)
                self.file_dropped.emit(path)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Transcriber")
        self.resize(1280, 820)
        self.setMinimumSize(900, 600)

        # Runtime state
        self._file: str | None = None
        self._transcript: str = ""
        self._tx_worker: TranscriptionWorker | None = None
        self._llm_worker: LLMWorker | None = None
        self._rec_worker: RecordingWorker | None = None
        self._is_recording = False
        # Workers that we asked to stop but didn't exit in time. We MUST keep
        # references to them until they actually finish, otherwise Python GC
        # destroys the QThread C++ object mid-run → qFatal → SIGABRT.
        self._zombie_workers: set = set()

        # Recording timer
        self._rec_timer = QTimer(self)
        self._rec_timer.setInterval(1000)
        self._rec_timer.timeout.connect(self._tick_recording)
        self._rec_seconds = 0

        # GPU info
        self._has_cuda, self._gpu_name, self._device, self._ctype = detect_gpu()

        self._build_ui()
        self.setStyleSheet(STYLESHEET)

    # -----------------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------------

    def _build_ui(self) -> None:
        root_widget = QWidget()
        self.setCentralWidget(root_widget)
        root_layout = QHBoxLayout(root_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._make_sidebar())
        root_layout.addWidget(self._make_right_panel(), stretch=1)

    def _make_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(272)

        vbox = QVBoxLayout(sidebar)
        vbox.setContentsMargins(14, 14, 14, 14)
        vbox.setSpacing(10)

        # GPU / CPU badge
        if self._has_cuda:
            badge_text = f"GPU: {self._gpu_name}"
            badge_obj = "gpu_badge"
        else:
            badge_text = "CPU mode (no CUDA)"
            badge_obj = "cpu_badge"
        badge = QLabel(badge_text)
        badge.setObjectName(badge_obj)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setWordWrap(True)
        vbox.addWidget(badge)

        vbox.addWidget(self._make_section_label("INPUT"))

        # Drop area
        self._drop_area = DropArea()
        self._drop_area.file_dropped.connect(self._on_file_dropped)
        vbox.addWidget(self._drop_area)

        # Browse button
        btn_browse = QPushButton("Browse File…")
        btn_browse.clicked.connect(self._on_browse)
        vbox.addWidget(btn_browse)

        # Record button
        self._btn_record = QPushButton("● Record Microphone")
        self._btn_record.setObjectName("btn_record")
        self._btn_record.clicked.connect(self._on_record_toggle)
        vbox.addWidget(self._btn_record)

        # VU meter (hidden until recording)
        self._vu_bar = QProgressBar()
        self._vu_bar.setMaximum(100)
        self._vu_bar.setValue(0)
        self._vu_bar.setTextVisible(False)
        self._vu_bar.setVisible(False)
        self._vu_bar.setStyleSheet(
            "QProgressBar::chunk { background-color: #e06c6c; }"
        )
        vbox.addWidget(self._vu_bar)

        vbox.addSpacerItem(QSpacerItem(0, 4))
        vbox.addWidget(self._make_section_label("WHISPER MODEL"))

        self._whisper_combo = QComboBox()
        self._whisper_combo.addItems(
            ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
        )
        self._whisper_combo.setCurrentText("base")
        vbox.addWidget(self._whisper_combo)

        self._diarize_check = QCheckBox("Identify speakers")
        self._diarize_check.setToolTip(
            "After transcription, group segments by speaker voice. "
            "Adds ~10–30s of CPU work using Resemblyzer."
        )
        self._diarize_check.setStyleSheet(
            "QCheckBox { color: #cfcfcf; padding: 4px 0; }"
        )
        vbox.addWidget(self._diarize_check)

        vbox.addWidget(self._make_section_label("OLLAMA MODEL"))

        self._ollama_field = QLineEdit(_detect_ollama_model())
        self._ollama_field.setPlaceholderText("e.g. llama3, mistral, qwen3")
        vbox.addWidget(self._ollama_field)

        vbox.addWidget(self._make_section_label("SUMMARY STYLE"))

        self._style_combo = QComboBox()
        self._style_combo.addItems(
            ["Concise", "Detailed", "Bullet Points", "Action Items", "Custom…"]
        )
        self._style_combo.currentTextChanged.connect(self._on_style_changed)
        vbox.addWidget(self._style_combo)

        vbox.addWidget(self._make_section_label("CUSTOM PROMPT (OPTIONAL)"))
        self._custom_prompt = QTextEdit()
        self._custom_prompt.setPlaceholderText(
            "Type your own instruction (e.g. 'Translate to French and bullet "
            "the key decisions'). When non-empty, this overrides the style above."
        )
        self._custom_prompt.setFixedHeight(90)
        self._custom_prompt.setStyleSheet(
            "QTextEdit { background:#1a1a1a; border:1px solid #2e2e2e; "
            "border-radius:6px; padding:6px; font-size:12px; }"
        )
        vbox.addWidget(self._custom_prompt)

        # Divider
        vbox.addSpacerItem(QSpacerItem(0, 6))
        div = QFrame()
        div.setFrameShape(QFrame.Shape.HLine)
        div.setStyleSheet("color: #2e2e2e;")
        vbox.addWidget(div)
        vbox.addSpacerItem(QSpacerItem(0, 6))

        # Action buttons
        self._btn_transcribe = QPushButton("▶  Transcribe")
        self._btn_transcribe.setObjectName("btn_transcribe")
        self._btn_transcribe.clicked.connect(self._on_transcribe)
        vbox.addWidget(self._btn_transcribe)

        self._btn_summarize = QPushButton("✦  Summarize")
        self._btn_summarize.setObjectName("btn_summarize")
        self._btn_summarize.setEnabled(False)
        self._btn_summarize.clicked.connect(self._on_summarize)
        vbox.addWidget(self._btn_summarize)

        btn_clear = QPushButton("Clear All")
        btn_clear.clicked.connect(self._on_clear)
        vbox.addWidget(btn_clear)

        vbox.addStretch()

        # Status + progress at bottom
        self._status_lbl = QLabel("Ready")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setStyleSheet("color: #555; font-size: 10px;")
        vbox.addWidget(self._status_lbl)

        self._progress = QProgressBar()
        self._progress.setMaximum(100)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        vbox.addWidget(self._progress)

        return sidebar

    def _make_right_panel(self) -> QWidget:
        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setHandleWidth(4)

        transcript_pane, self._transcript_edit = self._make_text_pane(
            "TRANSCRIPT",
            "Transcript segments will stream here as audio is processed…",
            self._on_copy_transcript,
        )
        summary_pane, self._summary_edit = self._make_text_pane(
            "SUMMARY",
            "Summary will appear here. Click Summarize after transcription.",
            self._on_copy_summary,
        )

        splitter.addWidget(transcript_pane)
        splitter.addWidget(summary_pane)
        splitter.setSizes([480, 320])

        vbox.addWidget(splitter)
        return container

    def _make_text_pane(
        self, title: str, placeholder: str, copy_cb
    ) -> tuple[QWidget, QTextEdit]:
        pane = QWidget()
        vbox = QVBoxLayout(pane)
        vbox.setContentsMargins(12, 8, 12, 8)
        vbox.setSpacing(5)

        hdr = QHBoxLayout()

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(
            "color: #555; font-size: 9px; letter-spacing: 2px; font-weight: bold;"
        )

        copy_btn = QPushButton("Copy")
        copy_btn.setFixedWidth(54)
        copy_btn.setFixedHeight(20)
        copy_btn.setStyleSheet("font-size: 10px; padding: 1px 4px;")
        copy_btn.clicked.connect(copy_cb)

        hdr.addWidget(title_lbl)
        hdr.addStretch()
        hdr.addWidget(copy_btn)

        edit = QTextEdit()
        edit.setReadOnly(True)
        edit.setPlaceholderText(placeholder)

        vbox.addLayout(hdr)
        vbox.addWidget(edit)

        return pane, edit

    @staticmethod
    def _make_section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("section_header")
        lbl.setStyleSheet("color: #484848; font-size: 9px; letter-spacing: 2px;")
        return lbl

    # -----------------------------------------------------------------------
    # File / recording slots
    # -----------------------------------------------------------------------

    def _on_file_dropped(self, path: str) -> None:
        self._file = path
        self._set_status(f"Loaded: {Path(path).name}")

    def _on_browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File",
            "",
            "Audio Files (*.mp3 *.wav *.m4a *.mp4 *.flac *.ogg);;All Files (*)",
        )
        if path:
            self._file = path
            self._drop_area.set_file(path)
            self._set_status(f"Loaded: {Path(path).name}")

    def _on_record_toggle(self) -> None:
        if not self._is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self) -> None:
        self._is_recording = True
        self._rec_seconds = 0
        self._btn_record.setText("■ Stop Recording  0:00")
        self._btn_record.setStyleSheet(
            "background-color: #6b0000; color: #fff; border-color: #ff4444;"
        )
        self._vu_bar.setVisible(True)
        self._set_status("Recording…")
        self._rec_timer.start()

        self._rec_worker = RecordingWorker()
        self._rec_worker.recording_stopped.connect(self._on_recording_done)
        self._rec_worker.level_updated.connect(self._on_level)
        self._rec_worker.error_occurred.connect(self._on_error)
        self._rec_worker.start()

    def _stop_recording(self) -> None:
        self._reset_recording_ui()
        self._set_status("Saving recording…")
        if self._rec_worker:
            self._rec_worker.stop()

    def _reset_recording_ui(self) -> None:
        self._is_recording = False
        self._rec_timer.stop()
        self._btn_record.setText("● Record Microphone")
        self._btn_record.setStyleSheet("")
        self._vu_bar.setVisible(False)
        self._vu_bar.setValue(0)

    def _tick_recording(self) -> None:
        self._rec_seconds += 1
        mins, secs = divmod(self._rec_seconds, 60)
        self._btn_record.setText(f"■ Stop Recording  {mins}:{secs:02d}")

    def _on_recording_done(self, tmp_path: str) -> None:
        self._file = tmp_path
        self._drop_area.set_mic_ready()
        self._set_status("Recording saved — starting transcription…")
        self._park_finished_worker(self._rec_worker)
        self._rec_worker = None
        self._on_transcribe()

    @pyqtSlot(float)
    def _on_level(self, level: float) -> None:
        self._vu_bar.setValue(int(level * 100))

    # -----------------------------------------------------------------------
    # Transcription
    # -----------------------------------------------------------------------

    def _on_transcribe(self) -> None:
        if not self._file:
            self._set_status("Select a file or record audio first.")
            return

        self._cancel_worker(self._tx_worker)
        self._transcript_edit.clear()
        self._summary_edit.clear()
        self._transcript = ""
        self._btn_transcribe.setEnabled(False)
        self._btn_summarize.setEnabled(False)
        self._progress.setValue(0)

        self._tx_worker = TranscriptionWorker(
            self._file,
            self._whisper_combo.currentText(),
            self._device,
            self._ctype,
            diarize=self._diarize_check.isChecked(),
        )
        self._tx_worker.segment_ready.connect(self._on_segment)
        self._tx_worker.progress_updated.connect(self._on_progress)
        self._tx_worker.transcription_done.connect(self._on_tx_done)
        self._tx_worker.diarized_ready.connect(self._on_diarized)
        self._tx_worker.error_occurred.connect(self._on_error)
        self._tx_worker.start()

    @pyqtSlot(str, float, float)
    def _on_segment(self, text: str, start: float, end: float) -> None:
        cursor = self._transcript_edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._transcript_edit.setTextCursor(cursor)
        sep = " " if self._transcript_edit.toPlainText() else ""
        self._transcript_edit.insertPlainText(sep + text)
        self._transcript_edit.verticalScrollBar().setValue(
            self._transcript_edit.verticalScrollBar().maximum()
        )

    @pyqtSlot(int, str)
    def _on_progress(self, value: int, message: str) -> None:
        self._progress.setMaximum(100)
        self._progress.setValue(value)
        self._set_status(message)

    @pyqtSlot(str)
    def _on_tx_done(self, full_text: str) -> None:
        self._transcript = full_text
        word_count = len(full_text.split())
        self._btn_transcribe.setEnabled(True)
        self._btn_summarize.setEnabled(bool(full_text))
        self._progress.setValue(100)
        self._set_status(f"Done — {word_count} word{'s' if word_count != 1 else ''} transcribed")
        # Don't drop the ref here — the worker's run() hasn't fully returned
        # yet (this slot fires from inside emit). GC of a still-running
        # QThread aborts the process. Park it instead — the finished signal
        # will discard it once run() truly returns.
        # Note: if diarization is requested, the worker keeps going after
        # this signal — don't park yet, _on_diarized will handle that.
        if not (self._tx_worker and getattr(self._tx_worker, "diarize", False)):
            self._park_finished_worker(self._tx_worker)
            self._tx_worker = None

    @pyqtSlot(list)
    def _on_diarized(self, labeled: list) -> None:
        """labeled: [(speaker_label, text, start, end), ...] — re-render the
        transcript panel grouping consecutive segments by the same speaker."""
        if not labeled:
            return
        lines = []
        cur_speaker = None
        cur_chunks: list[str] = []

        def flush():
            if cur_speaker is not None and cur_chunks:
                lines.append(f"{cur_speaker}: {' '.join(cur_chunks).strip()}")

        for speaker, text, _s, _e in labeled:
            if speaker != cur_speaker:
                flush()
                cur_speaker = speaker
                cur_chunks = [text]
            else:
                cur_chunks.append(text)
        flush()

        rendered = "\n\n".join(lines)
        self._transcript_edit.setPlainText(rendered)
        # Update the canonical transcript so summarization sees speaker tags.
        self._transcript = rendered
        self._btn_summarize.setEnabled(True)
        # Now safe to park — diarization is the last thing the worker does.
        self._park_finished_worker(self._tx_worker)
        self._tx_worker = None

    # -----------------------------------------------------------------------
    # Summarization
    # -----------------------------------------------------------------------

    @pyqtSlot(str)
    def _on_style_changed(self, style: str) -> None:
        # When the user picks "Custom…", focus the prompt box so it's obvious
        # they need to type something. Otherwise leave it alone — a custom
        # prompt always overrides the preset, regardless of style selection.
        if style == "Custom…":
            self._custom_prompt.setFocus()

    def _on_summarize(self) -> None:
        if not self._transcript:
            self._set_status("Nothing to summarize — transcribe first.")
            return

        self._cancel_worker(self._llm_worker)
        self._summary_edit.clear()
        self._btn_summarize.setEnabled(False)

        # Indeterminate progress while streaming
        self._progress.setMaximum(0)
        self._progress.setValue(0)
        self._set_status("Generating summary…")

        model = self._ollama_field.text().strip() or "llama3"
        style = self._style_combo.currentText()
        custom = self._custom_prompt.toPlainText().strip()

        # Custom prompt (when non-empty) overrides preset style. If style is
        # "Custom…" but the prompt box is empty, fall back to Concise so the
        # button always does something useful.
        if custom:
            style = "__custom__"
        elif style == "Custom…":
            style = "Concise"

        self._llm_worker = LLMWorker(
            self._transcript, model, style, custom_prompt=custom or None
        )
        self._llm_worker.token_ready.connect(self._on_token)
        self._llm_worker.llm_done.connect(self._on_llm_done)
        self._llm_worker.error_occurred.connect(self._on_error)
        self._llm_worker.start()

    @pyqtSlot(str)
    def _on_token(self, token: str) -> None:
        cursor = self._summary_edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._summary_edit.setTextCursor(cursor)
        self._summary_edit.insertPlainText(token)
        self._summary_edit.verticalScrollBar().setValue(
            self._summary_edit.verticalScrollBar().maximum()
        )

    @pyqtSlot()
    def _on_llm_done(self) -> None:
        self._btn_summarize.setEnabled(True)
        self._progress.setMaximum(100)
        self._progress.setValue(100)
        self._set_status("Summary complete")
        self._park_finished_worker(self._llm_worker)
        self._llm_worker = None

    # -----------------------------------------------------------------------
    # Shared slots
    # -----------------------------------------------------------------------

    @pyqtSlot(str)
    def _on_error(self, message: str) -> None:
        self._set_status(f"Error: {message}")
        self._btn_transcribe.setEnabled(True)
        self._btn_summarize.setEnabled(bool(self._transcript))
        self._progress.setMaximum(100)
        self._progress.setValue(0)
        if self._is_recording:
            self._reset_recording_ui()
            self._park_finished_worker(self._rec_worker)
            self._rec_worker = None

    def _on_clear(self) -> None:
        # _cancel_worker already parks running workers in the zombie set,
        # so we can safely drop our own refs.
        self._cancel_worker(self._tx_worker)
        self._cancel_worker(self._llm_worker)
        self._tx_worker = None
        self._llm_worker = None
        self._transcript_edit.clear()
        self._summary_edit.clear()
        self._transcript = ""
        self._file = None
        self._drop_area.reset()
        self._progress.setMaximum(100)
        self._progress.setValue(0)
        self._btn_summarize.setEnabled(False)
        self._set_status("Cleared")

    def _on_copy_transcript(self) -> None:
        text = self._transcript_edit.toPlainText()
        if text:
            QGuiApplication.clipboard().setText(text)
            self._set_status("Transcript copied to clipboard")

    def _on_copy_summary(self) -> None:
        text = self._summary_edit.toPlainText()
        if text:
            QGuiApplication.clipboard().setText(text)
            self._set_status("Summary copied to clipboard")

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _set_status(self, message: str) -> None:
        self._status_lbl.setText(message)

    def _park_finished_worker(self, worker) -> None:
        """Hold a worker reference until its thread function has fully
        returned. The *_done slots fire from inside the worker's emit() —
        run() hasn't returned yet, so dropping the Python ref here would
        let GC destroy a still-running QThread. Park, then drop on
        finished()."""
        if worker is None:
            return
        self._zombie_workers.add(worker)
        worker.finished.connect(lambda w=worker: self._zombie_workers.discard(w))

    def _cancel_worker(self, worker) -> None:
        """Ask a worker to stop and immediately park it in the zombie set.

        We do NOT block on wait() — the worker may be inside a slow CUDA call,
        an Ollama HTTP read, or PortAudio shutdown that won't honour stop()
        for many seconds, and waiting freezes the GUI. Parking keeps the
        Python ref alive (preventing GC → QThread::~QThread → SIGABRT) and
        the worker drops itself out of the set when it finally finishes.
        """
        if not worker or not worker.isRunning():
            return
        try:
            worker.stop()
        except Exception:
            pass
        # Disconnect any existing slots so stale signals don't update the UI
        # after the user has already moved on / started a new worker.
        for sig in ("token_ready", "segment_ready", "transcription_done",
                    "llm_done", "recording_stopped", "level_updated",
                    "error_occurred", "progress_updated"):
            s = getattr(worker, sig, None)
            if s is not None:
                try:
                    s.disconnect()
                except (TypeError, RuntimeError):
                    pass
        self._zombie_workers.add(worker)
        worker.finished.connect(lambda w=worker: self._zombie_workers.discard(w))

    def closeEvent(self, event) -> None:
        # Hard-exit immediately. Any worker still running here (faster-whisper
        # inside CUDA, Ollama HTTP read, PortAudio teardown) won't honour
        # stop() in any reasonable amount of time, and waiting for them
        # freezes the GUI. The OS reclaims threads, sockets, and the audio
        # device cleanly on process exit — no bookkeeping required.
        event.accept()
        import os as _os
        _os._exit(0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _qt_message_handler(msg_type, context, message):
    """Intercept Qt's qFatal so QThread::~QThread() can't SIGABRT us when a
    worker is still running at shutdown. Print warnings/criticals to stderr;
    swallow fatals (we hard-exit via os._exit immediately after app.exec)."""
    text = str(message) if message is not None else ""
    if msg_type == QtMsgType.QtFatalMsg:
        # Demote to stderr instead of letting Qt abort the process.
        try:
            sys.stderr.write(f"[Qt fatal suppressed] {text}\n")
            sys.stderr.flush()
        except Exception:
            pass
        return
    if msg_type in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
        try:
            sys.stderr.write(f"{text}\n")
        except Exception:
            pass


def _install_clean_exit_traps() -> None:
    """Make sure shutdown is always quiet:
    - Qt message handler swallows fatal-level messages (no abort from qFatal).
    - SIGABRT is rerouted to os._exit(0) so any C-level abort() (e.g. from a
      QThread destructor that fires before our os._exit) doesn't taint the
      exit code or print "Aborted (core dumped)" to the parent shell.
    """
    qInstallMessageHandler(_qt_message_handler)
    import signal, os
    def _abrt(_signum, _frame):
        os._exit(0)
    try:
        signal.signal(signal.SIGABRT, _abrt)
    except Exception:
        pass


def main() -> None:
    _install_clean_exit_traps()
    app = QApplication(sys.argv)
    app.setApplicationName("Transcriber")
    app.setOrganizationName("transcriber")
    window = MainWindow()
    window.show()
    rc = app.exec()
    # Hard-exit so Python's teardown doesn't destroy any still-running
    # QThread (faster-whisper mid-CUDA / HF download). Combined with the
    # Qt fatal-message handler above this guarantees a clean exit code.
    import os
    os._exit(rc)


if __name__ == "__main__":
    main()
