"""Provider interfaces. The conversation engine only knows these, so a local engine can be
replaced by a cloud one (or back) in the settings file."""
from __future__ import annotations
from typing import Any, AsyncIterator, Protocol
import numpy as np


class SpeechToTextProvider(Protocol):
    def reset(self) -> None: ...
    def feed(self, pcm16k: np.ndarray) -> str:
        """Add float32 16 kHz audio, return the transcript so far."""
    def finish(self) -> str:
        """End of the utterance: return the final transcript and reset."""


class TextToSpeechProvider(Protocol):
    sample_rate: int
    def synthesize(self, text: str, voice: str) -> np.ndarray:
        """Blocking; float32 mono at sample_rate."""


class LLMProvider(Protocol):
    def stream(self, messages: list[dict], tools: list[dict] | None = None) -> AsyncIterator[dict[str, Any]]:
        """Yields {"text": str} pieces, then at most one {"tool_calls": [...]}. Closing it cancels the request."""


class VisionProvider(Protocol):
    async def describe(self, jpeg: bytes, question: str) -> str: ...


class AvatarProvider(Protocol):
    chunk: int
    async def connect(self) -> None: ...
    async def select(self, image: str) -> None: ...
    async def generate(self, start: int, pcm16k: np.ndarray) -> list[bytes]:
        """Render `chunk` frames beginning at timeline frame `start`; returns JPEGs."""


class MemoryProvider(Protocol):
    def recall(self, user: str, query: str, limit: int = 5) -> list[str]: ...
    def remember(self, user: str, text: str) -> int: ...


class ToolProvider(Protocol):
    def schemas(self) -> list[dict]: ...
    async def call(self, name: str, args: dict) -> str: ...


class PresenceProvider(Protocol):
    async def events(self) -> AsyncIterator[str]:
        """'arrived' / 'left'."""
