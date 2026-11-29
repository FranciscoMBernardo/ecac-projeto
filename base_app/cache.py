"""Cache dos embeddings pré-treinados (tirado do student_pipeline.py dos professores).

Um modelo pré-treinado demora a correr. cached_vector calcula o vetor de um ficheiro UMA vez
e guarda-o em base_app/cache/<nome do modelo>/<hash do ficheiro>.npy. Da vez seguinte, para o
mesmo ficheiro e o mesmo modelo, lê o .npy em vez de voltar a correr o modelo.

A pasta cache/ vai para o GitHub: assim a extração lenta corre num só PC (André) e os outros
só leem os vetores.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

_CACHE_DIR = Path(__file__).resolve().parent / "cache"


def cached_vector(path, compute, cache_name: str) -> np.ndarray:
    """Vetor para este ficheiro. Calculado uma vez por ``cache_name`` e conteúdo do ficheiro.

    ``compute(path)`` devolve um array 1D. ``cache_name`` é o nome e a versão do modelo:
    muda-se quando o modelo muda, senão reaproveita-se um vetor antigo. Os mesmos bytes,
    vindos do dataset ou de um upload na app, partilham a mesma entrada.
    """
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(cache_name.encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    folder = _CACHE_DIR / _cache_folder(cache_name)
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / f"{digest.hexdigest()}.npy"
    if stored.is_file():
        return np.load(stored)
    vector = np.asarray(compute(path), dtype=float).reshape(-1)
    np.save(stored, vector)
    return vector


def _cache_folder(cache_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in cache_name.strip())
    return cleaned or "embedding"
