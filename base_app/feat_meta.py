"""Features dos metadados (dono: Zé). Secções 10.1 (colunas mantidas na 3) e 10.5 (tags).

CONTRATO (igual para todos os feat_*.py):
- recebe UMA música e devolve um dict {nome_da_feature: valor};
- as MESMAS chaves para todas as músicas, com o prefixo meta_;
- número em falta -> float("nan"); texto em falta -> "" (nunca NaN: o CountVectorizer rejeita-o);
- NUNCA usar Moods, MoodsAll, MoodsAllWeights, num_MoodsAll nem Relevance (leakage, secções 3 e 3.3);
- nada se aprende aqui: vocabulários, medianas, escalas, tudo o que vem dos dados fica no Pipeline
  (make_pipeline em student_pipeline.py), para ser ajustado só no treino.

`metadata` é uma linha do metadata.csv como texto ("Duration" -> "215"), sem o Quadrant.
Uma célula vazia não aparece no dict.

Por agora tem o protótipo dos professores (Duration e Year), para a app continuar a correr.
"""
from __future__ import annotations

import re

import numpy as np

_YEAR = re.compile(r"\d{4}")


def metadata_features(metadata: dict | None) -> dict:
    """Protótipo: duração e ano, mais um indicador de falta para cada."""
    metadata = metadata or {}
    duration = _duration(metadata.get("Duration"))
    year = _year(metadata.get("Year"))
    return {
        "duration_sec": duration,
        "year": year,
        "duration_missing": float(np.isnan(duration)),
        "year_missing": float(np.isnan(year)),
    }


def _duration(value) -> float:
    if value is None:
        return np.nan
    text = str(value).strip()
    if text == "":
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _year(value) -> float:
    if value is None:
        return np.nan
    match = _YEAR.search(str(value).strip())
    return np.nan if match is None else float(match.group(0))
