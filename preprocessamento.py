"""Passos da limpeza (4.3, 4.4, 4.2) como transformers do scikit-learn (Kiko, secção 9).

Porquê: na 4.6, aplicar_limpeza() aprende as medianas e os limites dos outliers com o treino
inteiro. Para AVALIAR com validação cruzada isso não chega: as músicas de validação de cada fold
ajudavam a calcular esses valores. Dentro de um Pipeline, cada passo é ajustado só com o treino
de cada fold, como o enunciado exige ("tudo o que é ajustado com dados fica dentro do Pipeline").

Os duplicados (4.1) não estão aqui: um Pipeline não remove linhas. São tirados antes da validação,
com limpeza.remover_duplicados (regras fixas, nada é aprendido).

Cada transformer recebe e devolve a tabela de metadados inteira (DataFrame); o último passo,
NumericasDoModelo, escolhe as colunas que o kNN vê.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from utils import corrigir_erros, ajustar_imputacao, imputar
from outliers import ajustar_outliers, corrigir_outliers

# As colunas numéricas que a secção 3 manteve (sem leakage, sem colunas quase vazias ou constantes)
COLUNAS_MODELO = ["Duration", "ActualYear"]


def _numericas(df):
    """Duration, ActualYear e Relevance como números. Um texto que não é número passa a NaN:
    sem isto o kNN nem corre, por isso acontece mesmo nos dados em bruto."""
    df = df.copy()
    for col in ["Duration", "ActualYear", "Relevance"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


class Limpar(BaseEstimator, TransformerMixin):
    """4.3 (erros) e/ou 4.4 (outliers), pela ordem escolhida.

    erros:    aplica corrigir_erros (regras fixas: ms -> s, sentinelas -> NaN, ...)
    outliers: aprende mediana e MAD no treino do fold e aplica corrigir_outliers
    ordem:    "erros_primeiro" (a da 4.6) ou "outliers_primeiro" (para a 9.3)
    """

    def __init__(self, erros=True, outliers=True, ordem="erros_primeiro"):
        self.erros = erros
        self.outliers = outliers
        self.ordem = ordem

    def _passos(self):
        passos = ["erros", "outliers"] if self.ordem == "erros_primeiro" else ["outliers", "erros"]
        return [p for p in passos if getattr(self, p)]

    def fit(self, X, y=None):
        df = _numericas(X)
        self.params_outliers_ = None
        for passo in self._passos():
            if passo == "erros":
                df = _numericas(corrigir_erros(df)[0])
            else:
                self.params_outliers_ = ajustar_outliers(df)
                df = corrigir_outliers(df, self.params_outliers_)[0]
        return self

    def transform(self, X):
        df = _numericas(X)
        for passo in self._passos():
            if passo == "erros":
                df = _numericas(corrigir_erros(df)[0])
            else:
                df = corrigir_outliers(df, self.params_outliers_)[0]
        return df


class ImputarPorColuna(BaseEstimator, TransformerMixin):
    """4.2: o método escolhido para cada coluna (ActualYear a partir do Year, medianas do treino...).
    Os valores são aprendidos só no treino do fold."""

    def fit(self, X, y=None):
        self.params_ = ajustar_imputacao(_numericas(X))
        return self

    def transform(self, X):
        return imputar(_numericas(X), self.params_)[0]


class NumericasDoModelo(BaseEstimator, TransformerMixin):
    """Fica só com as colunas que o kNN vê (COLUNAS_MODELO), como números."""

    def __init__(self, colunas=tuple(COLUNAS_MODELO)):
        self.colunas = colunas

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return _numericas(X)[list(self.colunas)].to_numpy(dtype=float)
