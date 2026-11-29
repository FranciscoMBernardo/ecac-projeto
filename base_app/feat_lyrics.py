"""Features das letras (dono: Zé; embedding MiniLM: André). Secções 10.1 e 10.2-10.4.

CONTRATO (igual para todos os feat_*.py):
- recebe o caminho do .txt de UMA música (ou None) e devolve um dict;
- as MESMAS chaves para todas as músicas, com o prefixo lyr_ (embedding: lyr_minilm_000...);
- número em falta -> float("nan"); texto para um vectorizer do Pipeline -> "" se faltar;
- 10.1: pelo menos 10 colunas desenhadas, de pelo menos 3 grupos (conteúdo, estilo,
  estrutura da canção, semântica), cada uma documentada com o eixo esperado;
- um léxico (ex.: Warriner, referência [4] do enunciado) pode ser lido aqui, porque não é
  aprendido nos nossos dados; um vocabulário aprendido (TF-IDF) fica no Pipeline.
"""
from __future__ import annotations


def lyric_features(lyrics_path=None) -> dict:
    """Ainda sem colunas de letras. {} = letras não usadas."""
    del lyrics_path
    return {}
