"""Secção 12: a grelha representação × tratamento (Kiko).

Cada célula é um pré-processamento (tudo menos o kNN), avaliado com a validação aninhada por artista
da secção 8 (avaliacao_nested.nested_cv). Tudo o que aprende com os dados (mediana, escala, seleção,
PCA, LDA) está dentro do Pipeline e é ajustado só com o treino de cada fold.

Representações (linhas):
- desenhadas: 10.1 (áudio, letras, capas) + numéricas dos metadados, sem os atalhos do estrago
- aprendidas: 10.2 (CNN14, ResNet-50 e, quando existir, MiniLM)
- ambas:      as duas juntas
Tratamentos (colunas): seleção (filtro ANOVA), PCA, LDA (no máximo 3 dimensões com 4 classes).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Colunas dos metadados que NÃO entram: atalhos criados pelo estrago (secção 9 e verificação de 30 nov)
ATALHOS = ["meta_duration_missing", "meta_n_genres"]

DESENHADOS = ["meta_num", "aud_desenhadas", "lyr_desenhadas", "cov_desenhadas"]
APRENDIDOS = ["aud_cnn14", "lyr_minilm", "cov_resnet"]
REPRESENTACOES = {"desenhadas": DESENHADOS, "aprendidas": APRENDIDOS, "ambas": DESENHADOS + APRENDIDOS}

DIMENSOES = [3, 10, 20, 40]
TRATAMENTOS = ["seleção", "PCA", "LDA"]


def colunas_de(blocos: dict, nomes: list[str]) -> dict:
    """{bloco: colunas} só dos blocos pedidos que existem, já sem os atalhos."""
    return {b: [c for c in blocos[b] if c not in ATALHOS] for b in nomes if b in blocos}


class PesoPorBloco(BaseEstimator, TransformerMixin):
    """12.4: depois de escalar cada coluna (variância 1), divide cada bloco por √(n.º de colunas).

    Assim a variância total de cada bloco vale 1: um bloco de 2048 colunas pesa nas distâncias
    (e no que o PCA vê) o mesmo que um de 14. Recebe o array já escalado, com as colunas pela
    ordem de `tamanhos`.
    """

    def __init__(self, tamanhos=()):
        self.tamanhos = tamanhos

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        pesos = np.concatenate([np.full(n, 1 / np.sqrt(n)) for n in self.tamanhos])
        return np.asarray(X) * pesos


class Colunas(BaseEstimator, TransformerMixin):
    """Fica só com as colunas pedidas, pela ordem dada."""

    def __init__(self, colunas=()):
        self.colunas = colunas

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.colunas)].to_numpy(dtype=float)


def preprocessamento(blocos: dict, representacao: str, tratamento: str, dimensao: int,
                     peso_na_selecao: bool = False) -> Pipeline:
    """O Pipeline de uma célula: colunas -> mediana -> escala -> (peso por bloco, no PCA) -> tratamento.

    peso_na_selecao=True repete o primeiro desenho (peso por bloco também antes da seleção), só para a 12.4.
    """
    cols = colunas_de(blocos, REPRESENTACOES[representacao])
    lista = [c for b in cols.values() for c in b]
    passos = [("colunas", Colunas(tuple(lista))),
              ("mediana", SimpleImputer(strategy="median", keep_empty_features=True)),
              ("escala", StandardScaler())]
    if tratamento == "seleção":
        # Sem peso por bloco: o filtro escolhe colunas soltas, e cada coluna escolhida pesa o mesmo.
        # (Com o peso, uma coluna de um bloco pequeno pesava até 12× mais do que uma da CNN14.)
        if peso_na_selecao:
            passos.append(("peso_bloco", PesoPorBloco(tuple(len(b) for b in cols.values()))))
        passos.append(("reduzir", SelectKBest(f_classif, k=dimensao)))
    elif tratamento == "PCA":
        # 12.4: com o peso, o bloco de 2048 colunas não domina a variância que o PCA vê
        passos += [("peso_bloco", PesoPorBloco(tuple(len(b) for b in cols.values()))),
                   ("reduzir", PCA(n_components=dimensao, random_state=0))]
    elif tratamento == "LDA":
        if dimensao > 3:
            raise ValueError("Com 4 classes a LDA dá no máximo 3 dimensões.")
        # a LDA mede a separação entre classes relativa à variação dentro delas: o peso por bloco
        # não muda o resultado, por isso não se aplica
        passos.append(("reduzir", LinearDiscriminantAnalysis(n_components=dimensao)))
    else:
        raise ValueError(tratamento)
    return Pipeline(passos)


def celulas():
    """Todas as células da grelha: (representação, tratamento, dimensão)."""
    for r in REPRESENTACOES:
        for t in TRATAMENTOS:
            for d in ([3] if t == "LDA" else DIMENSOES):
                yield r, t, d
