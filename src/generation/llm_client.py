"""Pemanggilan Gemini (SDK google-genai) dengan retry dan penanganan error."""
from __future__ import annotations

import time

from src.config import (
    GEMINI_API_KEY,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_THINKING_BUDGET,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_SEC,
)

_RETRYABLE_CODES = {429, 500, 502, 503, 504}

class LLMError(RuntimeError):
    """Semua kegagalan pemanggilan LLM dibungkus ke sini agar answerer bisa beralih ke fallback."""

class GeminiClient:
    """Pemanggilan Gemini (SDK google-genai) dengan retry dan penanganan error."""
    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = GEMINI_MODEL):
        if not api_key:
            raise LLMError("GEMINI_API_KEY kosong. Isi di .env.")
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise LLMError("Paket google-genai belum terpasang: pip install google-genai") from e
        self._types = types
        self.model = model
        self._thinking_ok = True
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(LLM_TIMEOUT_SEC * 1000)),
        )

    def _config(self, system: str, thinking: bool):
        """Bangun config GenerateContentConfig untuk pemanggilan Gemini.

        Args:
            system: system prompt
            thinking: True bila thinking_config diizinkan (GEMINI_THINKING_BUDGET >= 0)

        Returns:
            GenerateContentConfig
        """
        kwargs = dict(
            system_instruction=system,
            temperature=GEMINI_TEMPERATURE,
            max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
        )
        if thinking and GEMINI_THINKING_BUDGET >= 0:
            kwargs["thinking_config"] = self._types.ThinkingConfig(thinking_budget=GEMINI_THINKING_BUDGET)
        return self._types.GenerateContentConfig(**kwargs)

    def generate(self, system: str, user: str) -> str:
        """Panggil Gemini untuk menghasilkan respons.

        Args:
            system: system prompt
            user: user prompt

        Returns:
            string respons LLM
        Raises:
            LLMError bila gagal memanggil LLM
        """
        cfg = self._config(system, self._thinking_ok)
        last_err: Exception | None = None
        for attempt in range(LLM_MAX_RETRIES + 1):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=user, config=cfg)
                text = (resp.text or "").strip()
                if not text:
                    raise LLMError("Respons kosong (kemungkinan diblokir safety filter).")
                return text
            except LLMError:
                raise
            except Exception as e:  # SDK melempar beragam jenis error
                last_err = e
                code = getattr(e, "code", None)
                # 400 generik: kemungkinan model menolak thinking_config -> ingat dan ulangi tanpa itu
                if self._thinking_ok and GEMINI_THINKING_BUDGET >= 0 and code == 400:
                    self._thinking_ok = False
                    cfg = self._config(system, False)
                    continue
                if code is not None and code not in _RETRYABLE_CODES:
                    break   # 400/401/403/404: percuma diulang
                if attempt < LLM_MAX_RETRIES:
                    time.sleep(1.5 * (2 ** attempt))
        raise LLMError(f"Pemanggilan Gemini gagal: {last_err}") from last_err