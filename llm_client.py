"""Streaming client for the LM Studio OpenAI-compatible server."""

from openai import OpenAI, APIConnectionError, APIError

import config


class LMStudioError(Exception):
    """Raised with a user-friendly message when the LLM call fails."""


class LMStudioClient:
    """Holds conversation history and streams chat completions."""

    def __init__(self):
        self._client = OpenAI(
            base_url=config.LM_STUDIO_BASE_URL,
            api_key=config.LM_STUDIO_API_KEY,
        )
        self.model = config.MODEL_ID
        self.messages = [{"role": "system", "content": config.SYSTEM_PROMPT}]

    def clear(self):
        """Reset the conversation, keeping the system prompt."""
        self.messages = self.messages[:1]

    def list_models(self):
        """Return the ids of chat-capable models loaded in LM Studio."""
        try:
            models = self._client.models.list()
        except APIConnectionError as exc:
            raise LMStudioError(
                "LM Studio not reachable at 127.0.0.1:1234 - is the server running?"
            ) from exc
        except APIError as exc:
            raise LMStudioError(f"LM Studio error: {exc}") from exc
        return [m.id for m in models.data if "embed" not in m.id.lower()]

    def stream_chat(self, user_text):
        """Send user_text and yield reply tokens as they arrive.

        History is only committed once the reply completes, so a failed
        call doesn't leave a dangling user message.
        """
        request_messages = self.messages + [{"role": "user", "content": user_text}]
        reply_parts = []
        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=request_messages,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    reply_parts.append(delta)
                    yield delta
        except APIConnectionError as exc:
            raise LMStudioError(
                "LM Studio not reachable at 127.0.0.1:1234 - is the server running?"
            ) from exc
        except APIError as exc:
            raise LMStudioError(f"LM Studio error: {exc}") from exc

        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": "".join(reply_parts)})
