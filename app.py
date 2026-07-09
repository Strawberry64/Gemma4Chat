"""Gemma Voice Chat - Tkinter voice chatbot backed by LM Studio.

All blocking work (recording, transcription, LLM streaming, speech)
runs in daemon threads. Workers never touch widgets; they post events
to a queue that the Tk main loop drains via root.after().
"""

import queue
import threading
import tkinter as tk
from tkinter import ttk

import config
from llm_client import LMStudioClient, LMStudioError
from stt import Recorder, Transcriber
from tts import create_tts_engine

# App states
IDLE = "idle"
RECORDING = "recording"
TRANSCRIBING = "transcribing"
THINKING = "thinking"
SPEAKING = "speaking"

MIC_LABELS = {
    IDLE: "🎤  Talk",
    RECORDING: "🔴  Listening… (click to stop)",
    TRANSCRIBING: "⏳  Transcribing…",
    THINKING: "⏳  Thinking…",
    SPEAKING: "🔊  Speaking… (click to stop)",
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

        self.llm = LMStudioClient()
        self.recorder = Recorder()
        self.transcriber = Transcriber()
        self.tts = create_tts_engine()

        self._build_ui()
        self._set_state(IDLE)

        # Warm up Whisper in the background so the first utterance is fast.
        self._post("status", "Loading speech model…")
        threading.Thread(target=self._load_whisper, daemon=True).start()

        self.root.after(config.UI_POLL_MS, self._drain_events)

    # ------------------------------------------------------------- UI setup

    def _build_ui(self):
        self.root.title(config.APP_TITLE)
        self.root.geometry("560x680")
        self.root.minsize(420, 480)

        # Chat transcript
        transcript_frame = ttk.Frame(self.root)
        transcript_frame.pack(fill="both", expand=True, padx=10, pady=(10, 4))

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

        # Text entry fallback
        entry_frame = ttk.Frame(self.root)
        entry_frame.pack(fill="x", padx=10, pady=4)

        self.entry = ttk.Entry(entry_frame, font=("Helvetica", 13))
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self._on_send)
        self.send_button = ttk.Button(entry_frame, text="Send", command=self._on_send)
        self.send_button.pack(side="left", padx=(6, 0))

        # Controls row
        controls = ttk.Frame(self.root)
        controls.pack(fill="x", padx=10, pady=(0, 4))

        self.voice_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls, text="🔊 voice replies", variable=self.voice_enabled,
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
        entry_state = "disabled" if state != IDLE else "normal"
        self.entry.configure(state=entry_state)
        self.send_button.configure(state=entry_state)

    def _set_status(self, text):
        self.status.configure(text=text)

    # ------------------------------------------------------- UI callbacks

    def _on_mic_click(self):
        if self.state == IDLE:
            if not self.transcriber.ready:
                self._set_status("Speech model still loading - one moment…")
                return
            self._set_state(RECORDING)
            self._set_status("Listening…")
            threading.Thread(target=self._record_worker, daemon=True).start()
        elif self.state == RECORDING:
            self.recorder.stop()  # worker finishes and proceeds to transcribe
        elif self.state == SPEAKING:
            self.tts.stop()  # on_done fires and returns us to IDLE

    def _on_send(self, event=None):
        if self.state != IDLE:
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self._start_chat(text)

    def _on_clear(self):
        self.llm.clear()
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        self._set_status("Conversation cleared.")

    # ----------------------------------------------------- worker threads

    def _load_whisper(self):
        try:
            self.transcriber.load()
            self._post("status", f"Ready - {config.MODEL_ID}")
        except Exception as exc:
            self._post("status", f"Speech model failed to load: {exc}")

    def _record_worker(self):
        try:
            audio, had_speech = self.recorder.record()
        except Exception as exc:
            self._post("record_failed", f"Microphone error: {exc}")
            return
        if not had_speech:
            self._post("record_failed", "Didn't catch anything - try again.")
            return
        self._post("transcribing", None)
        try:
            text = self.transcriber.transcribe(audio)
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
        self._set_state(THINKING)
        self._set_status("Gemma is thinking…")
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
        self._set_status(text)

    def _on_event_transcribing(self, _):
        self._set_state(TRANSCRIBING)
        self._set_status("Transcribing…")

    def _on_event_transcribed(self, text):
        self._start_chat(text)

    def _on_event_record_failed(self, message):
        self._set_state(IDLE)
        self._set_status(message)

    def _on_event_token(self, token):
        self.reply_text += token
        self._append_text(token, "assistant")

    def _on_event_reply_done(self, _):
        self._append_text("\n", "assistant")
        if self.voice_enabled.get() and self.reply_text.strip():
            self._set_state(SPEAKING)
            self._set_status("Speaking…")
            self.tts.speak(self.reply_text, on_done=lambda: self._post("tts_done", None))
        else:
            self._set_state(IDLE)
            self._set_status(f"Ready - {config.MODEL_ID}")

    def _on_event_chat_failed(self, message):
        self._append_text(f"{message}\n", "meta")
        self._set_state(IDLE)
        self._set_status(message)

    def _on_event_tts_done(self, _):
        if self.state == SPEAKING:
            self._set_state(IDLE)
            self._set_status(f"Ready - {config.MODEL_ID}")


def main():
    root = tk.Tk()
    VoiceChatApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
