"""Cross-platform text-to-speech behind a common interface.

macOS uses the built-in `say` command (zero dependencies, easy to
interrupt). Other platforms fall back to pyttsx3 (SAPI5 on Windows,
eSpeak on Linux). If no engine is available, a NullEngine keeps the
app functional with text-only replies.
"""

import platform
import queue
import re
import subprocess
import threading
from abc import ABC, abstractmethod

import config


def strip_for_speech(text):
    """Remove markdown noise so the voice doesn't read symbols aloud."""
    text = re.sub(r"```.*?```", " code omitted. ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"[*_#>|]", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # [label](url) -> label
    return re.sub(r"\s+", " ", text).strip()


class TTSEngine(ABC):
    @abstractmethod
    def speak(self, text, on_done):
        """Speak text without blocking; call on_done() when finished
        (including when interrupted)."""

    @abstractmethod
    def stop(self):
        """Interrupt any in-progress speech."""


class MacSayEngine(TTSEngine):
    """macOS built-in `say` command via subprocess."""

    def __init__(self):
        self._process = None
        self._lock = threading.Lock()

    def speak(self, text, on_done):
        text = strip_for_speech(text)
        if not text:
            on_done()
            return

        cmd = ["say", "-r", str(config.MAC_SAY_RATE)]
        if config.MAC_SAY_VOICE:
            cmd += ["-v", config.MAC_SAY_VOICE]
        cmd.append(text)

        def run():
            with self._lock:
                self._process = subprocess.Popen(cmd)
                process = self._process
            process.wait()
            with self._lock:
                self._process = None
            on_done()

        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        with self._lock:
            if self._process is not None:
                self._process.terminate()


class Pyttsx3Engine(TTSEngine):
    """pyttsx3 fallback (Windows SAPI5, Linux eSpeak).

    Each utterance runs its own engine instance in a worker thread;
    runAndWait() cannot be safely re-entered on a shared instance.
    """

    def __init__(self):
        import pyttsx3  # noqa: F401 - verify availability at construction

        self._stop_requested = threading.Event()

    def speak(self, text, on_done):
        text = strip_for_speech(text)
        if not text:
            on_done()
            return
        self._stop_requested.clear()

        def run():
            import pyttsx3

            engine = pyttsx3.init()

            def on_word(name, location, length):
                if self._stop_requested.is_set():
                    engine.stop()

            engine.connect("started-word", on_word)
            engine.say(text)
            engine.runAndWait()
            on_done()

        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self._stop_requested.set()


class NullEngine(TTSEngine):
    """No-op engine so the app still works text-only."""

    def speak(self, text, on_done):
        on_done()

    def stop(self):
        pass


_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*\s+")


def split_for_speech(text, min_words):
    """Split streamed text into a speakable chunk and a remainder.

    Once text holds at least min_words words AND a sentence boundary,
    returns (chunk_up_to_last_boundary, remainder). Otherwise returns
    (None, text) - keep buffering.
    """
    if len(text.split()) < min_words:
        return None, text
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(text)]
    if not ends:
        return None, text
    end = ends[-1]
    chunk = text[:end].strip()
    if not chunk:
        return None, text
    return chunk, text[end:]


class SpeechQueue:
    """Serializes text chunks through a TTSEngine so speech can start
    while more of the reply is still streaming in.

    on_idle() is called (from the worker thread) whenever the queue
    drains and the last chunk finishes - including after stop().
    """

    def __init__(self, engine, on_idle):
        self._engine = engine
        self._on_idle = on_idle
        self._queue = queue.Queue()
        self._busy = False
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    @property
    def busy(self):
        with self._lock:
            return self._busy or not self._queue.empty()

    def enqueue(self, text):
        if not text.strip():
            return
        with self._lock:
            self._busy = True
        self._queue.put(text)

    def stop(self):
        """Discard pending chunks and interrupt the current one."""
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._engine.stop()

    def _worker(self):
        while True:
            text = self._queue.get()
            done = threading.Event()
            self._engine.speak(text, done.set)
            done.wait()
            with self._lock:
                idle = self._queue.empty()
                if idle:
                    self._busy = False
            if idle:
                self._on_idle()


def create_tts_engine():
    """Pick the best engine for this OS; never raises."""
    system = platform.system()
    if system == "Darwin":
        try:
            return MacSayEngine()
        except OSError:
            pass
    else:
        try:
            return Pyttsx3Engine()
        except Exception:
            pass
    return NullEngine()
