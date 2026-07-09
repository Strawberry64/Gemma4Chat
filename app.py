"""Gemma Voice Chat - Tkinter voice chatbot backed by LM Studio.

All blocking work (recording, transcription, LLM streaming, speech)
runs in daemon threads. Workers never touch widgets; they post events
to a queue that the Tk main loop drains via root.after().
"""

import queue
import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

import config
from llm_client import LMStudioClient, LMStudioError
from stt import Recorder, Transcriber
from tts import SpeechQueue, create_tts_engine, split_for_speech

# App states
IDLE = "idle"
RECORDING = "recording"
TRANSCRIBING = "transcribing"
THINKING = "thinking"
SPEAKING = "speaking"

MIC_LABELS = {
    IDLE: "Talk",
    RECORDING: "Listening... (click to stop)",
    TRANSCRIBING: "Transcribing...",
    THINKING: "Thinking...",
    SPEAKING: "Speaking... (click to stop)",
}

MIC_COLORS = {
    IDLE: "#2e7d32",
    RECORDING: "#c62828",
    TRANSCRIBING: "#616161",
    THINKING: "#616161",
    SPEAKING: "#1565c0",
}


class VoiceChatApp:
    def __init__(self, root):
        self.root = root
        self.state = IDLE
        self.events = queue.Queue()
        self.reply_text = ""
        self._speech_buffer = ""

        self.llm = LMStudioClient()
        self.recorder = Recorder()
        self.transcriber = Transcriber()
        self.speech = SpeechQueue(
            create_tts_engine(),
            on_idle=lambda: self._post("speech_idle", None),
        )

        self._build_ui()
        self._set_state(IDLE)

        self._post("status", "Loading speech model...")
        threading.Thread(target=self._load_whisper, daemon=True).start()
        threading.Thread(target=self._fetch_models, daemon=True).start()

        self.root.after(config.UI_POLL_MS, self._drain_events)

    # ------------------------------------------------------------- UI setup

    def _build_ui(self):
        self.root.title(config.APP_TITLE)
        self.root.geometry("560x680")
        self.root.minsize(420, 480)

        # Model picker
        model_frame = ttk.Frame(self.root)
        model_frame.pack(fill="x", padx=10, pady=(10, 0))
        ttk.Label(model_frame, text="Model:").pack(side="left")
        self.model_var = tk.StringVar(value=self.llm.model)
        self.model_picker = ttk.Combobox(
            model_frame, textvariable=self.model_var, state="disabled",
            values=[self.llm.model],
        )
        self.model_picker.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.model_picker.bind("<<ComboboxSelected>>", self._on_model_selected)

        # Chat transcript
        transcript_frame = ttk.Frame(self.root)
        transcript_frame.pack(fill="both", expand=True, padx=10, pady=(8, 4))

        self.transcript = tk.Text(
            transcript_frame, wrap="word", state="disabled",
            font=("Helvetica", 13), padx=10, pady=8, borderwidth=0,
            highlightthickness=1,
        )
        scrollbar = ttk.Scrollbar(transcript_frame, command=self.transcript.yview)
        self.transcript.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.transcript.pack(side="left", fill="both", expand=True)

        self.transcript.tag_configure(
            "user", foreground="#1565c0", justify="right",
            lmargin1=60, rmargin=4, spacing1=8,
        )
        self.transcript.tag_configure(
            "assistant", lmargin1=4, rmargin=60, spacing1=8,
        )
        self.transcript.tag_configure(
            "meta", foreground="#9e9e9e", font=("Helvetica", 10, "italic"),
            spacing1=6,
        )

        # Mic button
        self.mic_button = tk.Button(
            self.root, font=("Helvetica", 15, "bold"), fg="white",
            activeforeground="white", pady=12, borderwidth=0,
            command=self._on_mic_click,
        )
        self.mic_button.pack(fill="x", padx=10, pady=4)

        # Text entry (typed input + live transcript display while recording)
        entry_frame = ttk.Frame(self.root)
        entry_frame.pack(fill="x", padx=10, pady=4)

        self.entry_var = tk.StringVar()
        self.entry = ttk.Entry(
            entry_frame, font=("Helvetica", 13), textvariable=self.entry_var,
        )
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self._on_send)
        self.send_button = ttk.Button(entry_frame, text="Send", command=self._on_send)
        self.send_button.pack(side="left", padx=(6, 0))

        # Controls row
        controls = ttk.Frame(self.root)
        controls.pack(fill="x", padx=10, pady=(0, 4))

        self.voice_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls, text="Voice replies", variable=self.voice_enabled,
        ).pack(side="left")
        ttk.Button(controls, text="Clear", command=self._on_clear).pack(side="right")

        # Status bar
        self.status = ttk.Label(
            self.root, text="", anchor="w", font=("Helvetica", 11),
        )
        self.status.pack(fill="x", padx=10, pady=(0, 8))

    # ----------------------------------------------------- event plumbing

    def _post(self, kind, payload=None):
        """Called from worker threads: queue a UI event."""
        self.events.put((kind, payload))

    def _drain_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                handler = getattr(self, f"_on_event_{kind}")
                handler(payload)
        except queue.Empty:
            pass
        self.root.after(config.UI_POLL_MS, self._drain_events)

    def _set_state(self, state):
        self.state = state
        self.mic_button.configure(
            text=MIC_LABELS[state], background=MIC_COLORS[state],
            activebackground=MIC_COLORS[state],
        )
        busy = state in (TRANSCRIBING, THINKING)
        self.mic_button.configure(state="disabled" if busy else "normal")
        # Entry stays readable (live transcript) but not editable off-IDLE.
        entry_state = "normal" if state == IDLE else "readonly"
        self.entry.configure(state=entry_state)
        self.send_button.configure(state="normal" if state == IDLE else "disabled")
        picker_values = self.model_picker.cget("values")
        self.model_picker.configure(
            state="readonly" if state == IDLE and picker_values else "disabled",
        )

    def _set_status(self, text):
        self.status.configure(text=text)

    def _ready_status(self):
        return f"Ready - {self.llm.model}"

    # ------------------------------------------------------- UI callbacks

    def _on_mic_click(self):
        if self.state == IDLE:
            if not self.transcriber.ready:
                self._set_status("Speech model still loading - one moment...")
                return
            self._set_state(RECORDING)
            self._set_status("Listening...")
            self.entry_var.set("")
            threading.Thread(target=self._record_worker, daemon=True).start()
        elif self.state == RECORDING:
            self.recorder.stop()  # worker finishes and proceeds to transcribe
        elif self.state == SPEAKING:
            self.speech.stop()  # on_idle fires and returns us to IDLE

    def _on_send(self, event=None):
        if self.state != IDLE:
            return
        text = self.entry_var.get().strip()
        if not text:
            return
        self.entry_var.set("")
        self._start_chat(text)

    def _on_clear(self):
        self.llm.clear()
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        self._set_status("Conversation cleared.")

    def _on_model_selected(self, event=None):
        self.llm.model = self.model_var.get()
        self.model_picker.selection_clear()
        self._set_status(self._ready_status())

    # ----------------------------------------------------- worker threads

    def _load_whisper(self):
        try:
            self.transcriber.load()
            self._post("status", None)  # None -> ready status
        except Exception as exc:
            self._post("status", f"Speech model failed to load: {exc}")

    def _fetch_models(self):
        try:
            models = self.llm.list_models()
        except LMStudioError as exc:
            self._post("status", str(exc))
            return
        if models:
            self._post("models", models)

    def _record_worker(self):
        """Records while live-transcribing partial audio into the entry box."""
        result = {}

        def do_record():
            try:
                result["audio"], result["had_speech"] = self.recorder.record()
            except Exception as exc:
                result["error"] = exc

        rec_thread = threading.Thread(target=do_record, daemon=True)
        rec_thread.start()

        min_new = int(config.LIVE_MIN_NEW_AUDIO * config.SAMPLE_RATE)
        last_len = 0
        while rec_thread.is_alive():
            rec_thread.join(timeout=config.LIVE_TRANSCRIBE_INTERVAL)
            if not rec_thread.is_alive():
                break
            snap = self.recorder.snapshot()
            if snap.size - last_len < min_new:
                continue
            if float(np.abs(snap).max()) < config.SILENCE_THRESHOLD:
                continue  # nothing but silence yet; whisper would hallucinate
            try:
                partial = self.transcriber.transcribe(snap)
            except Exception:
                continue
            last_len = snap.size
            if partial:
                self._post("partial_transcript", partial)

        if "error" in result:
            self._post("record_failed", f"Microphone error: {result['error']}")
            return
        if not result.get("had_speech"):
            self._post("record_failed", "Didn't catch anything - try again.")
            return
        self._post("transcribing", None)
        try:
            text = self.transcriber.transcribe(result["audio"])
        except Exception as exc:
            self._post("record_failed", f"Transcription error: {exc}")
            return
        if not text:
            self._post("record_failed", "Didn't catch anything - try again.")
            return
        self._post("transcribed", text)

    def _chat_worker(self, user_text):
        try:
            for token in self.llm.stream_chat(user_text):
                self._post("token", token)
        except LMStudioError as exc:
            self._post("chat_failed", str(exc))
            return
        except Exception as exc:
            self._post("chat_failed", f"Unexpected error: {exc}")
            return
        self._post("reply_done", None)

    # ------------------------------------------------------ chat sequence

    def _start_chat(self, user_text):
        self._append_text(f"{user_text}\n", "user")
        self._append_text("", "assistant")  # anchor for streamed tokens
        self.reply_text = ""
        self._speech_buffer = ""
        self._set_state(THINKING)
        self._set_status("Thinking...")
        threading.Thread(
            target=self._chat_worker, args=(user_text,), daemon=True,
        ).start()

    def _append_text(self, text, tag):
        self.transcript.configure(state="normal")
        self.transcript.insert("end", text, tag)
        self.transcript.configure(state="disabled")
        self.transcript.see("end")

    # ------------------------------------------------------ event handlers

    def _on_event_status(self, text):
        self._set_status(text if text is not None else self._ready_status())

    def _on_event_models(self, models):
        self.model_picker.configure(values=models)
        if self.llm.model not in models:
            self.llm.model = models[0]
            self.model_var.set(models[0])
        if self.state == IDLE:
            self.model_picker.configure(state="readonly")

    def _on_event_partial_transcript(self, text):
        if self.state == RECORDING:
            self.entry_var.set(text)
            self.entry.xview_moveto(1.0)  # keep the newest words visible

    def _on_event_transcribing(self, _):
        self._set_state(TRANSCRIBING)
        self._set_status("Transcribing...")

    def _on_event_transcribed(self, text):
        self.entry_var.set("")
        self._start_chat(text)

    def _on_event_record_failed(self, message):
        self.entry_var.set("")
        self._set_state(IDLE)
        self._set_status(message)

    def _on_event_token(self, token):
        self.reply_text += token
        self._append_text(token, "assistant")
        # Start speaking early: flush complete sentences once the buffer
        # holds at least TTS_CHUNK_MIN_WORDS words.
        if self.voice_enabled.get():
            self._speech_buffer += token
            chunk, rest = split_for_speech(
                self._speech_buffer, config.TTS_CHUNK_MIN_WORDS,
            )
            if chunk:
                self.speech.enqueue(chunk)
                self._speech_buffer = rest

    def _on_event_reply_done(self, _):
        self._append_text("\n", "assistant")
        if self.voice_enabled.get():
            self.speech.enqueue(self._speech_buffer)
        self._speech_buffer = ""
        if self.speech.busy:
            self._set_state(SPEAKING)
            self._set_status("Speaking...")
        else:
            self._set_state(IDLE)
            self._set_status(self._ready_status())

    def _on_event_chat_failed(self, message):
        self._append_text(f"{message}\n", "meta")
        self._speech_buffer = ""
        self.speech.stop()
        self._set_state(IDLE)
        self._set_status(message)

    def _on_event_speech_idle(self, _):
        if self.state == SPEAKING:
            self._set_state(IDLE)
            self._set_status(self._ready_status())


def main():
    root = tk.Tk()
    VoiceChatApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
