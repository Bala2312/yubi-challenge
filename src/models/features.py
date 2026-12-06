"""Single source of truth for model input featurization.

Training and inference MUST share this function to avoid train/serve skew.
The speaker tag lets one model learn that, e.g., "guaranteed returns" is a
violation from the agent but merely a question from the user.
"""
from __future__ import annotations

from src.preprocessing.normalizer import matching_text


def featurize(speaker: str, text: str) -> str:
    return f"[{speaker.lower()}] {matching_text(text)}"
