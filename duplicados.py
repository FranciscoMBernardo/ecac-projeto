"""Detetores da 4.1 para a secção 6: artista escrito de outra forma (A2) e título alterado (A3). Kiko.

As regras vêm só do que a 4.1 encontrou, antes de olhar para a truth/:
- 4.1.5: o mesmo artista aparece com grafias diferentes, e os estragos são de 4 tipos:
  maiúsculas (CHER), minúsculas (bob dylan), espaço no fim (Prince ) e espaço duplo (Gloria  Estefan);
- 4.1.3: há títulos com marcas de versão ("Remastered", "Live", "Edit", ...).
A truth/ só é usada no 06_avaliacao, para medir o que estes detetores apanham.

Cada detetor devolve uma tabela song_id, coluna, detetor (uma linha por célula assinalada),
o formato que avaliacao.celulas_assinaladas(df, extra=[...]) espera. Nada é aprendido.

Uso no 06_avaliacao:
    from duplicados import detetores_4_1
    extra = [det_outliers(treino_corr, params), *detetores_4_1(meta_train)]
    assinaladas = celulas_assinaladas(meta_train, extra=extra)
"""
import re

import pandas as pd

from limpeza import limpa_artista

_LETRAS = re.compile(r"[A-Za-z]")
_VERSAO = re.compile(r"\b(?:remaster(?:ed)?|live|edit|version|mix|remix|dub|demo|acoustic|mono|stereo|extended)\b",
                     re.IGNORECASE)


def _tabela(ids, coluna, detetor):
    return pd.DataFrame({"song_id": list(ids), "coluna": coluna, "detetor": detetor})


def _formato_anomalo(s: pd.Series, palavras_minimas: int) -> dict:
    """Os 4 tipos de estrago da 4.1.5, como máscaras True/False."""
    texto = s.astype(str)
    letras = texto.map(lambda t: "".join(_LETRAS.findall(t)))
    n_palavras = texto.str.split().map(len)
    return {
        "espaço no início ou no fim": texto != texto.str.strip(),
        "espaço duplo": texto.str.contains("  ", regex=False),
        # siglas curtas em maiúsculas são legítimas (ABC, AC/DC): só conta com várias palavras
        "tudo em maiúsculas": (letras.str.len() >= 2) & letras.str.isupper() & (n_palavras >= palavras_minimas),
        "tudo em minúsculas": (letras.str.len() >= 2) & letras.str.islower(),
    }


def _grafia_de_referencia(grafias: pd.Series) -> str:
    """A grafia mais frequente; num empate, a que não tem nenhum dos 4 estragos."""
    contagem = grafias.value_counts()
    candidatas = contagem[contagem == contagem.max()].index
    limpas = [g for g in candidatas
              if not any(m.iloc[0] for m in _formato_anomalo(pd.Series([g]), 2).values())]
    return (limpas or list(candidatas))[0]


def det_artista(df):
    """A2: artista com uma grafia diferente da do resto das suas músicas, ou com formato anómalo."""
    musicas = df.drop_duplicates("Audio_Song")
    chave = musicas["Artist"].map(limpa_artista)
    referencia = musicas.groupby(chave)["Artist"].transform(_grafia_de_referencia)
    partes = [_tabela(musicas.loc[musicas["Artist"] != referencia, "Audio_Song"], "Artist",
                      "4.1.5 artista: grafia minoritária")]
    for nome, m in _formato_anomalo(musicas["Artist"], palavras_minimas=2).items():
        partes.append(_tabela(musicas.loc[m, "Audio_Song"], "Artist", f"4.1.5 artista: {nome}"))
    return pd.concat(partes, ignore_index=True)


def det_titulo(df):
    """A3: título com formato anómalo (4.1.5) ou com uma marca de versão (4.1.3)."""
    musicas = df.drop_duplicates("Audio_Song")
    partes = []
    for nome, m in _formato_anomalo(musicas["Title"], palavras_minimas=2).items():
        partes.append(_tabela(musicas.loc[m, "Audio_Song"], "Title", f"4.1.5 título: {nome}"))
    versao = musicas["Title"].astype(str).str.contains(_VERSAO)
    partes.append(_tabela(musicas.loc[versao, "Audio_Song"], "Title", "4.1.3 título: marca de versão"))
    return pd.concat(partes, ignore_index=True)


def detetores_4_1(df):
    """Os dois detetores, prontos para celulas_assinaladas(df, extra=[...])."""
    return [det_artista(df), det_titulo(df)]
