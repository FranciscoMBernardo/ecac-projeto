"""Funções partilhadas pelo grupo (Kiko, André, Zé).

Todos os notebooks fazem:  from utils import load_data, MEDIA
assim a separação treino/teste é exatamente a mesma para os três.

para garantir que todos separamos o teste da mesma forma e antes de qualquer análise, como o enunciado exige na secção 1.
"""
from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------- caminhos
ROOT  = Path(__file__).resolve().parent          # pasta PROJETO (onde está este ficheiro)
BASE  = ROOT / "dataset" / "build" / "MERGE_ECAC"
TAB   = BASE / "merge_ecac"                       # tabelas estragadas: trabalhamos SÓ nestas
ORIG  = BASE / "merge_original"                   # tabelas originais (só para comparar)
TRUTH = BASE / "truth"                            # só para a sec. 6
MEDIA = ROOT / "dataset" / "dataset"              # audio/, lyrics/, album_covers/


def load_data(verbose=True):
    """Carrega as tabelas e separa o teste ANTES de qualquer outra coisa (sec. 1).

    Devolve: meta_train, meta_test, av_train, av_test
    Nada é limpo aqui: duplicados, faltas e erros ficam como estão.
    """
    meta = pd.read_csv(TAB / "metadata.csv")
    av = pd.read_csv(TAB / "av_values.csv")
    test_ids = set(pd.read_csv(TAB / "test_songs.csv")["Audio_Song"])

    meta_is_test = meta["Audio_Song"].isin(test_ids)
    av_is_test = av["Audio_Song"].isin(test_ids)

    meta_train, meta_test = meta[~meta_is_test].copy(), meta[meta_is_test].copy()
    av_train, av_test = av[~av_is_test].copy(), av[av_is_test].copy()

    if verbose:
        print(f"metadata: {len(meta)} linhas -> treino {len(meta_train)} | teste {len(meta_test)}")
        print(f"  IDs distintos -> treino {meta_train['Audio_Song'].nunique()} "
              f"| teste {meta_test['Audio_Song'].nunique()}")
        print(f"av_values: {len(av)} linhas -> treino {len(av_train)} | teste {len(av_test)}")
    return meta_train, meta_test, av_train, av_test


# =====================================================================
# 4.2 Valores em falta e 4.3 Erros
# =====================================================================
from collections import Counter
import numpy as np

HOJE = pd.Timestamp("2026-10-19")   # referência para "data que ainda não aconteceu"

# pares (tags, pesos): os pesos têm de ter o mesmo número de elementos que as tags
PARES_LISTAS = [("MoodsAll", "MoodsAllWeights"), ("Genres", "GenreWeights"),
                ("Themes", "ThemeWeights"), ("Styles", "StyleWeights"),
                ("AppearancesTrackIDs", "AppearancesAlbumIDs")]


def ano_de(datas):
    """Ano de uma data em 'YYYY-MM-DD' (com ??) ou em 'DD/MM/YYYY'. NaN se não tiver ano."""
    s = datas.astype("string")
    ano_iso = s.str.extract(r"^(\d{4})-")[0]       # 1996-??-??  -> 1996
    ano_pt = s.str.extract(r"/(\d{4})$")[0]        # 21/05/1996  -> 1996
    return pd.to_numeric(ano_iso.fillna(ano_pt), errors="coerce").astype(float)


def n_itens(col):
    """Quantos elementos tem cada lista 'a,b,c' (0 se estiver vazia)."""
    return col.fillna("").astype(str).map(lambda x: len(x.split(",")) if x else 0)


def detetar_erros(df):
    """4.3: aplica cada regra e devolve uma tabela de True/False (uma coluna por regra).

    True = o valor viola a regra. Nenhuma regra usa estatística: só o que a coluna
    pode conter (DATA_DICTIONARY.md), por isso não há nada a ajustar no treino.
    """
    r = {}
    dur = df["Duration"]
    ay_txt = df["ActualYear"].astype("string")
    ay = pd.to_numeric(df["ActualYear"], errors="coerce")
    year = df["Year"].astype("string")
    lowest = df["LowestYear"].astype("string")

    # ---- 4.3.1 uma coluna sozinha
    r["Duration ≤ 0"] = dur <= 0
    r["Duration = 9999 (sentinela)"] = dur == 9999
    r["Duration em milissegundos"] = (dur >= 10000) & (dur != 9999) & (dur % 1000 == 0)
    r["Relevance não positiva"] = df["Relevance"] <= 0
    r["Year fora de YYYY-MM-DD"] = year.notna() & ~year.str.fullmatch(r"\d{4}-(\d{2}|\?\?)-(\d{2}|\?\?)")
    r["LowestYear fora de DD/MM/YYYY"] = lowest.notna() & ~lowest.str.fullmatch(r"\d{2}/\d{2}/\d{4}")
    r["Year no futuro"] = ano_de(df["Year"]) > HOJE.year
    r["LowestYear no futuro"] = ano_de(df["LowestYear"]) > HOJE.year
    r["ActualYear sem 4 dígitos"] = ay_txt.notna() & ~ay_txt.str.fullmatch(r"\d{4}")
    r["ActualYear = 9999 (sentinela)"] = ay == 9999
    r["ActualYear no futuro"] = (ay > HOJE.year) & (ay != 9999)

    # ---- 4.3.2 uma coluna ao lado de outra
    ay_valido = ay.where(ay_txt.str.fullmatch(r"\d{4}").fillna(False) & (ay <= HOJE.year))
    r["LowestYear depois de ActualYear"] = ano_de(df["LowestYear"]) > ay_valido
    r["ActualYear ≠ ano de Year"] = ano_de(df["Year"]).notna() & ay_valido.notna() & (ano_de(df["Year"]) != ay_valido)
    for tags, pesos in PARES_LISTAS:
        ambos = df[tags].notna() & df[pesos].notna()
        r[f"n.º {pesos} ≠ n.º {tags}"] = ambos & (n_itens(df[tags]) != n_itens(df[pesos]))
    r["Sample vs SampleURL"] = (((df["Sample"] == 1) & df["SampleURL"].isna())
                                | ((df["Sample"] != 1) & df["SampleURL"].notna()))
    r["num_Genres ≠ n.º Genres"] = (df["num_Genres"].notna() & df["Genres"].notna()
                                    & (df["num_Genres"] != n_itens(df["Genres"])))
    r["num_MoodsAll ≠ n.º MoodsAll"] = (df["num_MoodsAll"].notna() & df["MoodsAll"].notna()
                                        & (df["num_MoodsAll"] != n_itens(df["MoodsAll"])))

    return pd.DataFrame(r, index=df.index).fillna(False).astype(bool)


def corrigir_erros(df):
    """4.3: decide o que fazer com cada valor impossível. Devolve (df_corrigido, custo).

    - unidade errada (ms)            -> divide por 1000 (o valor verdadeiro recupera-se)
    - sentinela / fora do domínio    -> NaN (é uma falta disfarçada; a 4.2 imputa-a)
    - ActualYear contra Year/Lowest  -> NaN no ActualYear (é o lado errado: Year e
                                        LowestYear concordam entre si)
    - n.º de pesos ≠ n.º de tags     -> NaN nos pesos (as tags estão certas)
    - formatos de Year/LowestYear    -> não se mexe: são datas válidas noutro formato,
                                        lidas por ano_de()
    """
    e = detetar_erros(df)
    df = df.copy()
    custo = {}

    ms = e["Duration em milissegundos"]
    df.loc[ms, "Duration"] = df.loc[ms, "Duration"] / 1000
    custo["Duration ms -> s"] = int(ms.sum())

    dur_mau = e["Duration ≤ 0"] | e["Duration = 9999 (sentinela)"]
    df.loc[dur_mau, "Duration"] = np.nan
    custo["Duration -> NaN"] = int(dur_mau.sum())

    df.loc[e["Relevance não positiva"], "Relevance"] = np.nan
    custo["Relevance -> NaN"] = int(e["Relevance não positiva"].sum())

    ay_mau = e[["ActualYear sem 4 dígitos", "ActualYear = 9999 (sentinela)", "ActualYear no futuro",
                "LowestYear depois de ActualYear", "ActualYear ≠ ano de Year"]].any(axis=1)
    df["ActualYear"] = pd.to_numeric(df["ActualYear"], errors="coerce")
    df.loc[ay_mau, "ActualYear"] = np.nan
    custo["ActualYear -> NaN"] = int(ay_mau.sum())

    for tags, pesos in PARES_LISTAS:
        mau = e[f"n.º {pesos} ≠ n.º {tags}"]
        df.loc[mau, pesos] = np.nan
        custo[f"{pesos} -> NaN"] = int(mau.sum())

    return df, custo


def ajustar_imputacao(treino):
    """4.2.2: aprende SÓ no treino (já corrigido pela 4.3) tudo o que a imputação precisa."""
    p = {
        "mediana_Duration": treino["Duration"].median(),
        "mediana_Relevance": treino["Relevance"].median(),
        "mediana_ActualYear": treino["ActualYear"].median(),
    }
    # para cada estilo, que géneros aparecem com ele (ex.: 'Contemporary Country' -> Country)
    generos_de_estilo = {}
    conhecidos = treino["Genres"].notna() & treino["Styles"].notna()
    for generos, estilos in zip(treino.loc[conhecidos, "Genres"], treino.loc[conhecidos, "Styles"]):
        for estilo in estilos.split(","):
            generos_de_estilo.setdefault(estilo, Counter()).update(generos.split(","))
    p["generos_de_estilo"] = generos_de_estilo
    return p


def genero_pelos_estilos(estilos, generos_de_estilo):
    """Género mais votado pelos estilos de uma música (None se nenhum estilo for conhecido)."""
    votos = Counter()
    for estilo in estilos.split(","):
        votos.update(generos_de_estilo.get(estilo, {}))
    return votos.most_common(1)[0][0] if votos else None


def imputar(df, p):
    """4.2.2: preenche cada coluna com o método escolhido para ela. Devolve (df, custo).

    Usa apenas os parâmetros p aprendidos no treino: serve igual para o treino e para o teste.
    """
    df = df.copy()
    custo = {}

    # ActualYear (MCAR): primeiro reconstrói-se a partir de Year (no original são sempre iguais),
    # só o que sobra leva a mediana
    falta = df["ActualYear"].isna()
    df.loc[falta, "ActualYear"] = ano_de(df.loc[falta, "Year"])
    custo["ActualYear <- ano de Year"] = int((falta & df["ActualYear"].notna()).sum())
    falta = df["ActualYear"].isna()
    df.loc[falta, "ActualYear"] = p["mediana_ActualYear"]
    custo["ActualYear <- mediana"] = int(falta.sum())

    # Duration (MNAR) e Relevance: mediana do treino, sem indicador
    for col in ["Duration", "Relevance"]:
        falta = df[col].isna()
        df.loc[falta, col] = p[f"mediana_{col}"]
        custo[f"{col} <- mediana"] = int(falta.sum())

    # Genres: recupera-se pelos Styles; sem Styles fica vazio (nem moda, nem categoria 'missing')
    falta = df["Genres"].isna() & df["Styles"].notna()
    previsto = df.loc[falta, "Styles"].map(lambda s: genero_pelos_estilos(s, p["generos_de_estilo"]))
    df.loc[previsto.dropna().index, "Genres"] = previsto.dropna()
    custo["Genres <- pelos Styles"] = int(previsto.notna().sum())

    # num_Genres e num_MoodsAll: 99 % vazias e recalculáveis a partir das tags -> fora
    df = df.drop(columns=["num_Genres", "num_MoodsAll"])
    custo["colunas removidas"] = 2
    return df, custo
