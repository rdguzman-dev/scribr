"""LLM-based monophonic transcription using Qwen or Gemini audio input."""

from .transcriber import LLMConfig, LLMTranscriber, LLMTranscriptionError

__all__ = ["LLMConfig", "LLMTranscriber", "LLMTranscriptionError"]
