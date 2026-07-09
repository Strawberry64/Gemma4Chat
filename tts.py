"""Cross-platform text-to-speech behind a common interface.

macOS uses the built-in `say` command (zero dependencies, easy to
interrupt). Other platforms fall back to pyttsx3 (SAPI5 on Windows,
eSpeak on Linux). If no engine is available, a NullEngine keeps the
app functional with text-only replies.
"""

import platform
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
