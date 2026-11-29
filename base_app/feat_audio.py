"""Features do áudio (dono: André). Secções 10.1 (desenhadas) e 10.2-10.4 (CNN14).

CONTRATO (igual para todos os feat_*.py):
- recebe o caminho do .mp3 de UMA música (ou None se não houver ficheiro) e devolve um dict;
- as MESMAS chaves para todas as músicas, com o prefixo aud_ (embedding: aud_cnn14_0000...);
- ficheiro em falta ou ilegível -> float("nan") em todas as chaves (o imputer do Pipeline trata);
- 10.1: pelo menos 10 colunas desenhadas, de pelo menos 4 grupos (melodia, harmonia, ritmo,
  dinâmica, timbre, expressividade, textura, forma), cada uma documentada com o eixo esperado;
- embeddings com cached_vector (from cache import cached_vector) e o modelo carregado UMA vez.
"""
from __future__ import annotations


def audio_features(audio_path=None) -> dict:
    """Ainda sem colunas de áudio. {} = áudio não usado."""
    del audio_path
    return {}
