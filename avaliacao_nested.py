"""Validação cruzada aninhada por artista, com o pré-processamento ajustado em cada fold (Kiko, secção 9).

Faz o mesmo que cross_validate(GridSearchCV(pipeline, grelha, cv=folds), ..., params={"groups": ...})
da secção 8, mas mais depressa: o GridSearchCV voltava a ajustar a limpeza para cada uma das
64 combinações do kNN, apesar de a limpeza não depender delas. Aqui, em cada fold, o
pré-processamento é ajustado UMA vez (só com o treino desse fold) e as 64 combinações
são testadas em cima dos dados já transformados. Nada passa da validação para o ajuste.

Protocolo da secção 8:
- folds exterior e interior: StratifiedGroupKFold(5, shuffle=True, random_state=0), grupos = artista;
- grelha mínima: k ímpar de 1 a 31, euclidean/manhattan, uniform/distance;
- métrica: macro F1 (média ± desvio dos folds exteriores), com a accuracy ao lado.
A combinação escolhida em cada fold é a de melhor macro F1 médio nos folds interiores;
num empate fica a primeira da grelha, como no GridSearchCV.
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

GRELHA = {"n_neighbors": list(range(1, 32, 2)),
          "metric": ["euclidean", "manhattan"],
          "weights": ["uniform", "distance"]}
CANDIDATOS = list(ParameterGrid(GRELHA))


def _folds():
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)


def _f1_de_cada_candidato(prep, X_tr, y_tr, X_va, y_va, candidatos):
    """Ajusta o pré-processamento no treino e devolve o macro F1 de cada candidato na validação."""
    p = clone(prep).fit(X_tr, y_tr)
    A_tr, A_va = p.transform(X_tr), p.transform(X_va)
    return [f1_score(y_va, KNeighborsClassifier(**c).fit(A_tr, y_tr).predict(A_va), average="macro")
            for c in candidatos]


def nested_cv(prep, df, y, grupos, grelha=None):
    """prep: um transformer (ex.: Pipeline sem o kNN). df: a tabela; y: as classes; grupos: o artista.

    grelha: as combinações do kNN a testar (por omissão, a grelha mínima GRELHA).
    Devolve um dict com o macro F1 e a accuracy de cada fold exterior e a combinação escolhida.
    """
    candidatos = CANDIDATOS if grelha is None else list(ParameterGrid(grelha))
    y, grupos = np.asarray(y, dtype=object), np.asarray(grupos, dtype=object)
    f1s, accs, escolhas = [], [], []
    for tr, te in _folds().split(df, y, grupos):
        df_tr, y_tr, g_tr = df.iloc[tr], y[tr], grupos[tr]
        # loop interior: só o treino deste fold exterior
        notas = np.mean([_f1_de_cada_candidato(prep, df_tr.iloc[a], y_tr[a], df_tr.iloc[b], y_tr[b], candidatos)
                         for a, b in _folds().split(df_tr, y_tr, g_tr)], axis=0)
        melhor = candidatos[int(np.argmax(notas))]          # argmax fica com o primeiro num empate
        # refit no treino exterior inteiro e avaliação no fold exterior
        p = clone(prep).fit(df_tr, y_tr)
        knn = KNeighborsClassifier(**melhor).fit(p.transform(df_tr), y_tr)
        prev = knn.predict(p.transform(df.iloc[te]))
        f1s.append(f1_score(y[te], prev, average="macro"))
        accs.append(accuracy_score(y[te], prev))
        escolhas.append(melhor)
    return {"f1": np.array(f1s), "acc": np.array(accs), "escolhas": escolhas}
