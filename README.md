# Gemma Voice Chat

A native desktop voice chatbot. Talk into your microphone, your speech is
transcribed **locally** (faster-whisper), sent to a **local** LM Studio server
(Gemma 4 E4B), and the reply is shown as text and spoken aloud. No cloud, no
API keys.

## Requirements

- [LM Studio](https://lmstudio.ai) running its local server at
  `http://127.0.0.1:1234` with `google/gemma-4-e4b` loaded
- Python 3.10+ with tkinter
- A microphone

## Setup

### macOS

```bash
brew install python-tk@3.12
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Text-to-speech uses the built-in `say` command — nothing to install.
macOS will ask for microphone permission on first recording (the prompt is
attributed to the terminal/IDE running the app).

### Windows

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Text-to-speech uses SAPI5 via pyttsx3 (installed automatically on
non-macOS platforms).

### Linux

```bash
sudo apt install python3-tk espeak   # or your distro's equivalents
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Text-to-speech uses eSpeak via pyttsx3.

## Run

```bash
.venv/bin/python app.py        # Windows: .venv\Scripts\python app.py
```

The first launch downloads the Whisper `base.en` model (~145MB) to the
HuggingFace cache; the status bar shows progress. After that, startup is fast.

## Usage

- **Talk** — click, speak, and stop talking; recording ends automatically
  after ~1.2s of silence and the message sends. Click again to stop early.
  While you speak, a live transcript of what's being heard appears in the
  text box.
- **Model picker** — the dropdown at the top lists every chat model loaded
  in LM Studio; switch models between messages (conversation carries over).
- **Speaking** — replies start being spoken once ~30 words have streamed in
  (at a sentence boundary), not after the full reply. Click the button
  mid-speech to interrupt.
- **Text box** — type and press Enter as a no-microphone fallback.
- **Voice replies** — uncheck for text-only responses.
- **Clear** — wipe the conversation history.

## Configuration

Everything tunable lives in [config.py](config.py):

| Setting | Default | Meaning |
|---|---|---|
| `MODEL_ID` | `google/gemma-4-e4b` | Preferred model at startup (UI picker overrides) |
| `WHISPER_MODEL` | `base.en` | Whisper size (`tiny.en` = faster, `small.en` = more accurate) |
| `SILENCE_THRESHOLD` | `0.012` | RMS level counted as silence — raise it in noisy rooms |
| `SILENCE_DURATION` | `1.2` | Seconds of quiet that end a recording |
| `TTS_CHUNK_MIN_WORDS` | `30` | Reply words buffered before speech starts |
| `LIVE_TRANSCRIBE_INTERVAL` | `1.0` | Seconds between live-transcript refreshes |
| `MAC_SAY_VOICE` | system default | e.g. `"Samantha"`; list voices with `say -v '?'` |

## Architecture

```
app.py         Tkinter UI + state machine (IDLE → RECORDING → TRANSCRIBING
               → THINKING → SPEAKING); workers post UI events to a queue
llm_client.py  Streaming chat against LM Studio's OpenAI-compatible API
stt.py         Mic capture w/ RMS silence auto-stop + faster-whisper
tts.py         TTSEngine abstraction: macOS `say` / pyttsx3 / silent fallback
config.py      All tunables
```
