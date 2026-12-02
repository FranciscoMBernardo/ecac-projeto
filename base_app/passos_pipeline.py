"""Passos do Pipeline da app feitos à medida (dono: Kiko).

LimparNumericasMeta aplica, às colunas numéricas dos metadados da app, as decisões da 4.3 (erros)
e da 4.4 (outliers), que a secção 9 decidiu manter. Sem isto, a app recebia a duração em bruto:
milissegundos, 9999, -1 e minutos, ou seja, exatamente os estragos que a 9 decidiu limpar.

As regras são as do utils.py (corrigir_erros) e do outliers.py (corrigir_outliers), copiadas para
aqui porque a base_app tem de funcionar sozinha. O notebook 16 verifica que dão o mesmo resultado.
Tudo o que é aprendido (mediana, MAD, valores de referência) vem do fit, ou seja, só do treino.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DURACAO = "meta_duration_sec"
ANO = "meta_year"

ANO_ATUAL = 2026                  # utils.HOJE: um ano depois deste ainda não aconteceu
DURACAO_MAX_PLAUSIVEL = 20 * 60   # outliers.py: acima de 20 min não se acredita
LIMITE_MAD = 3.5
RAIO_EM_MADS = 3
MIN_VIZINHOS = 3


def _erros(df: pd.DataFrame) -> pd.DataFrame:
    """4.3, regras fixas (nada aprendido)."""
    df = df.copy()
    if DURACAO in df:
        d = df[DURACAO].astype(float)
        ms = (d >= 10000) & (d != 9999) & (d % 1000 == 0)
        d = d.where(~ms, d / 1000)                       # milissegundos -> segundos
        d = d.where(~((d <= 0) | (d == 9999)))           # sentinelas -> NaN
        df[DURACAO] = d
    if ANO in df:
        a = df[ANO].astype(float)
        df[ANO] = a.where(~(a > ANO_ATUAL))              # ano no futuro -> NaN
    return df


def _params(s: pd.Series) -> dict:
    s = s.dropna().astype(float)
    mediana = s.median()
    mad = (s - mediana).abs().median()
    return {"mediana": mediana,
            "lim_baixo": mediana - LIMITE_MAD * mad / 0.6745,
            "lim_alto": mediana + LIMITE_MAD * mad / 0.6745,
            "raio": RAIO_EM_MADS * mad,
            "valores": np.sort(s.to_numpy())}


def _sozinho(s: pd.Series, p: dict) -> pd.Series:
    x = s.fillna(p["mediana"]).to_numpy(dtype=float)
    v = p["valores"]
    n = np.searchsorted(v, x + p["raio"], side="right") - np.searchsorted(v, x - p["raio"], side="left")
    return pd.Series(n < MIN_VIZINHOS, index=s.index)


class LimparNumericasMeta(BaseEstimator, TransformerMixin):
    """4.3 + 4.4 nas colunas meta_duration_sec e meta_year. As outras colunas passam sem mudança.

    Recebe e devolve um DataFrame (o ColumnTransformer passa-lhe só as colunas numéricas).
    """

    def fit(self, X, y=None):
        df = _erros(pd.DataFrame(X))
        self.params_ = {c: _params(df[c]) for c in (DURACAO, ANO) if c in df}
        return self

    def transform(self, X):
        df = _erros(pd.DataFrame(X))
        if DURACAO in self.params_:
            p = self.params_[DURACAO]
            d = df[DURACAO]
            minutos = (d < p["lim_baixo"]) & (d * 60).between(p["lim_baixo"], DURACAO_MAX_PLAUSIVEL)
            extremo = ((d < p["lim_baixo"]) | (d > p["lim_alto"])) & _sozinho(d, p)
            apagar = extremo & ~minutos & (d > DURACAO_MAX_PLAUSIVEL)
            df[DURACAO] = d.where(~minutos, d * 60).where(~apagar)
        if ANO in self.params_:
            p = self.params_[ANO]
            a = df[ANO]
            extremo = ((a < p["lim_baixo"]) | (a > p["lim_alto"])) & _sozinho(a, p)
            df[ANO] = a.where(~extremo)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

class ColunasDoModelo(BaseEstimator, TransformerMixin):
    """Fica com as colunas numéricas que o modelo usa, pela ordem vista no fit (secção 14).

    No fit guarda as colunas numéricas, menos as de `excluir` (o texto das tags e os atalhos do
    estrago, 9 e 15.3). No transform devolve essas colunas, por essa ordem, como float: uma linha
    da app tem de chegar ao LDA com as mesmas colunas que o treino.
    """

    def __init__(self, excluir=()):
        self.excluir = excluir

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.colunas_ = [c for c in df.columns
                         if c not in set(self.excluir) and pd.api.types.is_numeric_dtype(df[c])]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.colunas_].astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.colunas_, dtype=object)
