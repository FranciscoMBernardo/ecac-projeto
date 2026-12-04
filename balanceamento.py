"""Secção 13: balanceamento de classes (André). Experiência 5 do enunciado.

Quatro condições, todas com o pipeline final da 14 (sp.make_preprocessamento(): colunas, limpeza 4.3/4.4,
mediana, escala, LDA a 3) e o kNN com k, distância e pesos escolhidos pelo protocolo da 8 (nested, por artista):

  sem tratamento   o treino como está (Q2 e Q4 com 1/4 das músicas do original)
  SMOTE            amostras sintéticas de Q2, Q3 e Q4 até igualar a maior classe (Q1)
  priors           correção das probabilidades do kNN pela frequência de cada classe no treino
                   (não mexe nos dados: muda a decisão; "threshold moving")
  teto             o treino com as músicas tiradas pela subamostragem (código F da truth/) repostas
                   a partir do merge_original

Onde se faz o remédio (13.4): SÓ no treino de cada fold, nunca antes de separar os folds. A reamostragem fica
depois da escala e antes da LDA, para a LDA (que também aprende com os dados) já ver as classes equilibradas.
No teto, as músicas repostas só entram no treino de cada fold, e só as de artistas que NÃO estão na validação
desse fold (senão o fold deixava de ser "por artista"). A validação é sempre feita nas mesmas músicas reais,
por isso as quatro condições são comparáveis. Nada é reposto no teste.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from avaliacao_nested import GRELHA, _folds

RAIZ = Path(__file__).resolve().parent
QS = ["Q1", "Q2", "Q3", "Q4"]
GRELHA_12 = {**GRELHA, "metric": ["euclidean", "manhattan", "cosine"]}   # a mesma da 12 e da 14
CANDIDATOS = list(ParameterGrid(GRELHA_12))
SAIDA_RESTAURADAS = RAIZ / "dataset" / "features" / "matriz_restauradas.csv"
CONDICOES = ["sem tratamento", "SMOTE", "priors", "teto"]


# ----------------------------------------------------------------------------- dados do teto
def _app():
    app = str(RAIZ / "base_app")
    if app not in sys.path:
        sys.path.insert(0, app)
    import student_pipeline
    return student_pipeline


def musicas_restauradas() -> pd.DataFrame:
    """As linhas do merge_original que a subamostragem tirou (código F da truth/): 505 Q2 e 388 Q4."""
    base = RAIZ / "dataset" / "build" / "MERGE_ECAC"
    f = pd.read_csv(base / "truth" / "truth_rows.csv", dtype=str)
    ids = set(f.loc[f["defect_code"] == "F", "song_id"])
    orig = pd.read_csv(base / "merge_original" / "metadata.csv", dtype=str, keep_default_na=False)
    return orig[orig["Audio_Song"].isin(ids)].drop_duplicates("Audio_Song").reset_index(drop=True)


def matriz_restauradas(recalcular=False) -> pd.DataFrame:
    """Features das músicas repostas, com o MESMO feature_row da app (embeddings da cache).

    Precisa de `python base_app/extrair_embeddings.py --restauradas` primeiro (senão os modelos correm aqui).
    """
    if SAIDA_RESTAURADAS.is_file() and not recalcular:
        X = pd.read_csv(SAIDA_RESTAURADAS, index_col="Audio_Song", dtype={"meta_tags": str})
        X["meta_tags"] = X["meta_tags"].fillna("")
        return X
    sp = _app()
    linhas, ids = [], []
    for rec in musicas_restauradas().to_dict(orient="records"):
        linhas.append(sp.feature_row(
            sp._song_metadata(rec),
            audio_path=sp._find_media(sp.AUDIO_DIR, rec.get("Audio_Song", ""), ".mp3"),
            lyrics_path=sp._find_media(sp.LYRICS_DIR, rec.get("Lyric_Song", ""), ".txt"),
            cover_path=sp._find_media(sp.COVERS_DIR, rec.get("Audio_Song", ""), ".jpg"),
        ))
        ids.append(rec["Audio_Song"])
    X = pd.DataFrame(linhas, index=pd.Index(ids, name="Audio_Song"))
    SAIDA_RESTAURADAS.parent.mkdir(parents=True, exist_ok=True)
    X.to_csv(SAIDA_RESTAURADAS)
    return X


# ----------------------------------------------------------------------------- uma condição num fold
def separar(prep: Pipeline):
    """O pré-processamento final em duas partes: antes da LDA (colunas, limpeza, mediana, escala) e a LDA."""
    nomes = [n for n, _ in prep.steps]
    i = nomes.index("lda")
    return Pipeline(prep.steps[:i]), prep.steps[i][1]


def _smote():
    from imblearn.over_sampling import SMOTE
    return SMOTE(random_state=0, k_neighbors=5)


def _preparar(condicao, prep, X_tr, y_tr, X_va, extra=None, g_va=()):
    """Ajusta tudo menos o kNN no treino do fold e devolve (Z_tr, y_tr, Z_va, n_sinteticas).

    extra = (X_ext, y_ext, g_ext): as músicas repostas (só no teto). Entram as de artistas fora da validação.
    """
    if condicao == "teto":
        X_ext, y_ext, g_ext = extra
        fica = ~np.isin(g_ext, list(set(g_va)))
        X_tr = pd.concat([X_tr, X_ext[fica]], ignore_index=True)
        y_tr = np.concatenate([y_tr, y_ext[fica]])
    antes, lda = separar(prep)
    antes = clone(antes).fit(X_tr, y_tr)
    A_tr, A_va = antes.transform(X_tr), antes.transform(X_va)
    n_sint = 0
    if condicao == "SMOTE":
        n0 = len(y_tr)
        A_tr, y_tr = _smote().fit_resample(A_tr, y_tr)
        n_sint = len(y_tr) - n0
    lda = clone(lda).fit(A_tr, y_tr)
    return lda.transform(A_tr), np.asarray(y_tr, dtype=object), lda.transform(A_va), n_sint


def _prever(condicao, knn, Z_tr, y_tr, Z_va):
    """kNN normal, ou (priors) com as probabilidades divididas pela frequência de cada classe no treino."""
    knn = knn.fit(Z_tr, y_tr)
    if condicao != "priors":
        return knn.predict(Z_va)
    freq = pd.Series(y_tr).value_counts(normalize=True).reindex(knn.classes_).to_numpy()
    return knn.classes_[np.argmax(knn.predict_proba(Z_va) / freq, axis=1)]


def _notas(condicao, prep, X_tr, y_tr, X_va, y_va, extra, g_va):
    Z_tr, yz, Z_va, _ = _preparar(condicao, prep, X_tr, y_tr, X_va, extra, g_va)
    return [f1_score(y_va, _prever(condicao, KNeighborsClassifier(**c), Z_tr, yz, Z_va), average="macro")
            for c in CANDIDATOS]


# ----------------------------------------------------------------------------- nested por artista
def avaliar(condicao, prep, X, y, grupos, extra=None):
    """Protocolo da 8 com o remédio dentro de cada fold. Devolve métricas dos 5 folds exteriores."""
    y, grupos = np.asarray(y, dtype=object), np.asarray(grupos, dtype=object)
    f1s, accs, escolhas, sint = [], [], [], []
    reais, previstos = [], []
    for tr, te in _folds().split(X, y, grupos):
        X_tr, y_tr, g_tr = X.iloc[tr].reset_index(drop=True), y[tr], grupos[tr]
        notas = np.mean([_notas(condicao, prep, X_tr.iloc[a], y_tr[a], X_tr.iloc[b], y_tr[b], extra, g_tr[b])
                         for a, b in _folds().split(X_tr, y_tr, g_tr)], axis=0)
        melhor = CANDIDATOS[int(np.argmax(notas))]
        Z_tr, yz, Z_te, n_sint = _preparar(condicao, prep, X_tr, y_tr, X.iloc[te], extra, grupos[te])
        prev = _prever(condicao, KNeighborsClassifier(**melhor), Z_tr, yz, Z_te)
        f1s.append(f1_score(y[te], prev, average="macro"))
        accs.append(accuracy_score(y[te], prev))
        escolhas.append(melhor)
        sint.append(n_sint)
        reais.append(y[te])
        previstos.append(prev)
    reais, previstos = np.concatenate(reais), np.concatenate(previstos)
    p, r, f, n = precision_recall_fscore_support(reais, previstos, labels=QS, zero_division=0)
    return {"condição": condicao, "f1": np.array(f1s), "acc": np.array(accs), "escolhas": escolhas,
            "sintéticas por fold": sint, "recall": dict(zip(QS, r)), "f1 por classe": dict(zip(QS, f)),
            "precisão": dict(zip(QS, p)),
            "confusão": pd.DataFrame(confusion_matrix(reais, previstos, labels=QS), index=QS, columns=QS)}


# ----------------------------------------------------------------------------- 13.4: o sítio errado
def avaliar_no_sitio_errado(prep, X, y, grupos):
    """SMOTE em TODO o treino ANTES de separar os folds (o erro), depois a mesma validação por artista.

    Cada amostra sintética recebe um grupo só seu (não tem artista), por isso cai em qualquer fold: o treino passa a ter
    pontos construídos a partir das músicas da validação, e a validação pontos construídos a partir do treino.
    Devolve o macro F1 com a validação toda (reais + sintéticas) e só nas músicas reais.
    """
    y, grupos = np.asarray(y, dtype=object), np.asarray(grupos, dtype=object)
    antes, lda = separar(prep)
    A = clone(antes).fit_transform(X, y)
    A_res, y_res = _smote().fit_resample(A, y)
    n = len(y)
    g_res = np.concatenate([grupos, [f"sintética {i}" for i in range(len(y_res) - n)]])
    real = np.arange(len(y_res)) < n
    todos, so_reais, sint_val = [], [], []
    for tr, te in _folds().split(A_res, y_res, g_res):
        A_tr, y_tr, g_tr = A_res[tr], y_res[tr], g_res[tr]
        notas = np.mean([[f1_score(y_tr[b], KNeighborsClassifier(**c).fit(Z_a, y_tr[a]).predict(Z_b), average="macro")
                          for c in CANDIDATOS]
                         for a, b in _folds().split(A_tr, y_tr, g_tr)
                         for l in [clone(lda).fit(A_tr[a], y_tr[a])]
                         for Z_a, Z_b in [(l.transform(A_tr[a]), l.transform(A_tr[b]))]], axis=0)
        melhor = CANDIDATOS[int(np.argmax(notas))]
        l = clone(lda).fit(A_tr, y_tr)
        prev = KNeighborsClassifier(**melhor).fit(l.transform(A_tr), y_tr).predict(l.transform(A_res[te]))
        todos.append(f1_score(y_res[te], prev, average="macro"))
        r = real[te]
        so_reais.append(f1_score(y_res[te][r], prev[r], average="macro"))
        sint_val.append(int((~r).sum()))
    return {"f1 (validação com sintéticas)": np.array(todos), "f1 (só músicas reais)": np.array(so_reais),
            "sintéticas na validação por fold": sint_val}


def pontos_2d(prep, X, y):
    """Para a figura: SMOTE no treino todo (só para desenhar), LDA ajustada nos dados reamostrados.

    Devolve um DataFrame com as 2 primeiras dimensões da LDA, a classe e se a amostra é sintética.
    """
    antes, lda = separar(prep)
    A = clone(antes).fit_transform(X, y)
    A_res, y_res = _smote().fit_resample(A, np.asarray(y, dtype=object))
    Z = clone(lda).fit(A_res, y_res).transform(A_res)
    return pd.DataFrame({"LD1": Z[:, 0], "LD2": Z[:, 1], "classe": y_res,
                         "sintética": np.arange(len(y_res)) >= len(y)})
