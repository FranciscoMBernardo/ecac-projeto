"""Features das capas. Dois donos, uma função cada: só se mexe na sua.
  - cover_engineered -> Zé    (10.1: pelo menos 10 colunas de 3 grupos: cor, textura,
                               composição, conteúdo; prefixo cov_)
  - cover_embedding  -> André (10.2: ResNet-50 com cached_vector; prefixo cov_resnet_)

CONTRATO (igual para todos os feat_*.py):
- recebe o caminho da imagem de UMA música, ou None (nem todas as músicas têm capa);
- as MESMAS chaves para todas as músicas; capa em falta -> float("nan") em todas as chaves.
"""
from __future__ import annotations


def cover_engineered(cover_path=None) -> dict:
    """Zé: features desenhadas da capa."""
    del cover_path
    return {}


def cover_embedding(cover_path=None) -> dict:
    """André: embedding ResNet-50 da capa."""
    del cover_path
    return {}


def cover_features(cover_path=None) -> dict:
    """Junta as duas partes. É esta que o student_pipeline.py chama."""
    return {**cover_engineered(cover_path), **cover_embedding(cover_path)}
