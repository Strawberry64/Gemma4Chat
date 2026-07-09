"""Speech-to-text: microphone capture with silence auto-stop, and
local Whisper transcription via faster-whisper."""

import queue
import threading

import numpy as np
import sounddevice as sd

import config


class Recorder:
    """Records one utterance from the default microphone.

    Recording ends when the speaker goes quiet for SILENCE_DURATION
    seconds (after speech was detected), when MAX_RECORD_SECONDS is
    reached, or when stop() is called (mic button clicked again).
    """

    def __init__(self):
        self._stop_requested = threading.Event()
        self._blocks = []
        self._blocks_lock = threading.Lock()

    def stop(self):
        self._stop_requested.set()

    def snapshot(self):
        """Audio captured so far (float32 mono). Safe to call from any
        thread while record() runs - used for live transcription."""
        with self._blocks_lock:
            if not self._blocks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._blocks).flatten()

    def record(self):
        """Blocking; run in a worker thread. Returns (audio, had_speech).

        audio is a float32 mono numpy array at config.SAMPLE_RATE.
        had_speech is False when nothing above the silence threshold
        was ever heard (caller should discard the recording).
        """
        self._stop_requested.clear()
        with self._blocks_lock:
            self._blocks = []
        blocksize = int(config.SAMPLE_RATE * config.BLOCK_DURATION)
        blocks_queue = queue.Queue()

        def callback(indata, frames, time_info, status):
            blocks_queue.put(indata.copy())

        speech_detected = False
        silent_time = 0.0
        elapsed = 0.0

        with sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=callback,
        ):
            while not self._stop_requested.is_set():
                try:
                    block = blocks_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                with self._blocks_lock:
                    self._blocks.append(block)
                elapsed += config.BLOCK_DURATION

                rms = float(np.sqrt(np.mean(np.square(block))))
                if rms >= config.SILENCE_THRESHOLD:
                    speech_detected = True
                    silent_time = 0.0
                elif speech_detected:
                    silent_time += config.BLOCK_DURATION
                    if silent_time >= config.SILENCE_DURATION:
                        break

                if elapsed >= config.MAX_RECORD_SECONDS:
                    break

        audio = self.snapshot()
        if audio.size == 0:
            return audio, False

        # Require a minimum amount of actual speech, not just a stray pop.
        min_samples = int(config.MIN_SPEECH_SECONDS * config.SAMPLE_RATE)
        loud_samples = int(np.count_nonzero(np.abs(audio) >= config.SILENCE_THRESHOLD))
        had_speech = speech_detected and loud_samples >= min_samples

        return audio, had_speech


class Transcriber:
    """Lazy-loaded faster-whisper model."""

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    @property
    def ready(self):
        return self._model is not None

    def load(self):
        """Blocking model load (downloads on first ever run). Thread-safe."""
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    config.WHISPER_MODEL,
                    device=config.WHISPER_DEVICE,
                    compute_type=config.WHISPER_COMPUTE_TYPE,
                )

    def transcribe(self, audio):
        """Blocking; run in a worker thread. Returns the transcribed text."""
        self.load()
        segments, _info = self._model.transcribe(audio, language="en")
        return " ".join(segment.text.strip() for segment in segments).strip()
