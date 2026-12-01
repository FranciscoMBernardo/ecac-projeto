"""A matriz de features de todas as músicas, construída com o feature_row da app (Kiko, secções 12 e 14).

Porquê: a grelha da 12 e o modelo final da 14 têm de ver exatamente as colunas que a app vê.
Por isso não se reescreve nenhuma feature aqui: chama-se o mesmo base_app/student_pipeline.feature_row.

Os embeddings e as features de áudio vêm da cache (base_app/cache/); as outras são calculadas
na hora. Nada é aprendido aqui (cada música é processada sozinha), por isso pode correr para todas
as músicas, teste incluído (10.6). O resultado fica em dataset/features/matriz.csv: o dataset/ não vai
para o git, e cada um volta a gerar a matriz no seu PC (alguns minutos da primeira vez).

Uso:
    from matriz_features import carregar_matriz, BLOCOS
    X, info = carregar_matriz()          # uma linha por música (Audio_Song), colunas = features
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
APP = RAIZ / "base_app"
SAIDA = RAIZ / "dataset" / "features" / "matriz.csv"

# Os blocos de colunas, pelo prefixo. "desenhadas" = 10.1; "aprendidas" = 10.2.
BLOCOS = {
    "meta_num":       lambda c: c.startswith("meta_") and c != "meta_tags",
    "meta_tags":      lambda c: c == "meta_tags",
    "aud_desenhadas": lambda c: c.startswith("aud_") and not c.startswith("aud_cnn14_"),
    "aud_cnn14":      lambda c: c.startswith("aud_cnn14_"),
    "lyr_desenhadas": lambda c: c.startswith("lyr_") and not c.startswith("lyr_minilm_"),
    "lyr_minilm":     lambda c: c.startswith("lyr_minilm_"),
    "cov_desenhadas": lambda c: c.startswith("cov_") and not c.startswith("cov_resnet"),
    "cov_resnet":     lambda c: c.startswith("cov_resnet"),
}


def _app():
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    import student_pipeline
    return student_pipeline


def construir(ids=None, verbose=True) -> pd.DataFrame:
    """Uma linha por música (índice = Audio_Song), com as colunas de feature_row."""
    sp = _app()
    songs = pd.read_csv(sp.METADATA_CSV, dtype=str, keep_default_na=False, encoding="utf-8")
    songs = songs.drop_duplicates("Audio_Song")
    if ids is not None:
        songs = songs[songs["Audio_Song"].isin(set(ids))]
    linhas, t0 = [], time.time()
    for i, rec in enumerate(songs.to_dict(orient="records"), start=1):
        linha = sp.feature_row(
            sp._song_metadata(rec),
            audio_path=sp._find_media(sp.AUDIO_DIR, rec.get("Audio_Song", ""), ".mp3"),
            lyrics_path=sp._find_media(sp.LYRICS_DIR, rec.get("Lyric_Song", ""), ".txt"),
            cover_path=sp._find_media(sp.COVERS_DIR, rec.get("Audio_Song", ""), ".jpg"),
        )
        linhas.append(linha)
        if verbose and i % 200 == 0:
            print(f"  {i}/{len(songs)} músicas ({time.time() - t0:.0f} s)", flush=True)
    X = pd.DataFrame(linhas, index=pd.Index(songs["Audio_Song"].to_list(), name="Audio_Song"))
    return X


def carregar_matriz(recalcular=False, verbose=True):
    """Lê dataset/features/matriz.csv (ou constrói-a da primeira vez). Devolve (X, blocos).

    blocos: {nome do bloco: lista de colunas}, só com os blocos que existem.
    """
    if SAIDA.is_file() and not recalcular:
        X = pd.read_csv(SAIDA, index_col="Audio_Song", keep_default_na=True,
                        dtype={"meta_tags": str})
        X["meta_tags"] = X["meta_tags"].fillna("")
    else:
        if verbose:
            print("A construir a matriz de features (só da primeira vez)...")
        X = construir(verbose=verbose)
        SAIDA.parent.mkdir(parents=True, exist_ok=True)
        X.to_csv(SAIDA)
    blocos = {nome: [c for c in X.columns if regra(c)] for nome, regra in BLOCOS.items()}
    return X, {nome: cols for nome, cols in blocos.items() if cols}
