"""Central configuration for Gemma Voice Chat."""

# --- LM Studio ---
LM_STUDIO_BASE_URL = "http://127.0.0.1:1234/v1"
LM_STUDIO_API_KEY = "lm-studio"  # LM Studio ignores the key, but the client requires one
MODEL_ID = "google/gemma-4-e4b"  # preferred model at startup; UI picker overrides

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Keep replies concise and "
    "conversational - they will be read aloud. Avoid markdown, lists, "
    "and code unless the user explicitly asks for them."
)

# --- Speech-to-text (faster-whisper) ---
WHISPER_MODEL = "base.en"   # ~145MB, downloaded once to the HuggingFace cache
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# --- Microphone / recording ---
SAMPLE_RATE = 16000          # Hz; what Whisper expects
BLOCK_DURATION = 0.03        # seconds per analysis block (~30ms)
SILENCE_THRESHOLD = 0.012    # RMS below this counts as silence
SILENCE_DURATION = 1.2       # seconds of silence (after speech) that ends recording
MAX_RECORD_SECONDS = 30.0    # hard cap per utterance
MIN_SPEECH_SECONDS = 0.3     # require at least this much detected speech to transcribe

# --- Live transcription (while recording) ---
LIVE_TRANSCRIBE_INTERVAL = 1.0   # seconds between partial-transcript passes
LIVE_MIN_NEW_AUDIO = 0.5         # only re-transcribe after this much new audio (s)

# --- TTS ---
MAC_SAY_VOICE = None         # None = system default voice; e.g. "Samantha"
MAC_SAY_RATE = 190           # words per minute
TTS_CHUNK_MIN_WORDS = 30     # start speaking once this many reply words arrived

# --- UI ---
APP_TITLE = "Gemma Voice Chat"
UI_POLL_MS = 50              # queue-drain interval for the Tk main loop
