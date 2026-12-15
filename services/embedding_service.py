"""OpenAI embeddings for memory (M7).

Failures raise. This module never substitutes a zero vector.
Tests inject a vector with ``set_embedder``.
"""

from collections.abc import Awaitable, Callable

from config.settings import get_settings

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536

Embedder = Callable[[str], Awaitable[list[float]]]

_embedder: Embedder | None = None


def set_embedder(embedder: Embedder) -> None:
    """Replace ``embed``. ``embedder`` is an async ``(text) -> list[float]``."""
    global _embedder
    _embedder = embedder


def reset_embedder() -> None:
    """Restore the OpenAI embedding function."""
    global _embedder
    _embedder = None


def _coerce_embedding(values: list[float]) -> list[float]:
    vector = [float(value) for value in values]
    if len(vector) != EMBEDDING_DIM:
        raise ValueError(f"embedding length {len(vector)} != {EMBEDDING_DIM}")
    if all(value == 0.0 for value in vector):
        raise RuntimeError("refusing zero embedding")
    return vector


async def embed(text: str) -> list[float]:
    """Return a 1536-d vector for ``text``.

    Model is ``text-embedding-3-small``. The key is ``settings.openai_api_key``.
    """
    if _embedder is not None:
        return _coerce_embedding(await _embedder(text))

    api_key = get_settings().openai_api_key
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    # Imported lazily so a missing key never constructs a client.
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=api_key)
    try:
        response = await client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text,
            dimensions=EMBEDDING_DIM,
        )
    finally:
        await client.close()

    data = getattr(response, "data", None)
    if not data or getattr(data[0], "embedding", None) is None:
        raise RuntimeError("empty embedding response")
    return _coerce_embedding(data[0].embedding)
