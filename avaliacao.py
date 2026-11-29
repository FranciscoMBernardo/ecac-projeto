"""Secção 6: avaliação da limpeza contra a pasta truth/.

A truth/ NÃO decide nada da limpeza: só mede, depois, quão bem os detetores da secção 4 funcionaram.
Por isso este ficheiro só LÊ a truth/; nenhuma função de limpeza (utils.py) a usa.

Ideia: cada detetor é um classificador de células. Uma célula é (song_id, coluna).
  - positivo verdadeiro = célula assinalada que está na truth (foi estragada)
  - falhado             = célula na truth que nenhum detetor assinalou
  - fora da truth       = célula assinalada que nunca foi estragada (alarme falso OU defeito do original)

Para juntar um detetor novo (ex.: os de A2/A3 da 4.1), basta escrever uma função que devolva
uma tabela com as colunas song_id, coluna, detetor e acrescentá-la à lista em celulas_assinaladas().
"""
import numpy as np
import pandas as pd

from utils import TRUTH, ORIG, detetar_erros

# --------------------------------------------------------------- a truth
FAMILIAS = {"A": "duplicados / identidade", "B": "valores em falta", "C": "erros",
            "H": "outliers injetados"}

DESCRICAO = {  # resumo do truth_readme.md
    "A1": "linha duplicada", "A2": "artista escrito de outra forma", "A3": "título alterado",
    "B1": "Duration apagada (MNAR)", "B2": "ActualYear apagado (MAR)",
    "B3": "Genres apagado (MAR, alvo)", "B4": "Relevance apagada (MCAR)",
    "C1": "Duration em ms", "C2": "Duration em minutos", "C3": "sentinela",
    "C4": "ActualYear no futuro", "C6": "ActualYear < LowestYear", "C7": "n.º de pesos ≠ n.º de tags",
    "H1": "outlier multivariado (par 1)", "H2": "outlier multivariado (par 2)",
    "H3": "Duration maior que todas", "H4": "Relevance fora da escala", "H5": "ano antes do dataset",
}


def carregar_truth(ids):
    """Células e linhas da truth, só das músicas em `ids` (ex.: as do treino).

    As linhas A1 (duplicados exatos) passam a uma 'célula' com coluna = '<linha>',
    para serem avaliadas com o mesmo código que as outras.
    """
    ids = set(ids)
    cel = pd.read_csv(TRUTH / "truth_cells.csv")
    cel = cel[cel["song_id"].isin(ids)].rename(columns={"column": "coluna", "defect_code": "codigo"})
    lin = pd.read_csv(TRUTH / "truth_rows.csv")
    lin = lin[lin["song_id"].isin(ids) & (lin["defect_code"] == "A1")]
    lin = pd.DataFrame({"song_id": lin["song_id"], "coluna": "<linha>", "codigo": "A1"})
    return pd.concat([cel, lin], ignore_index=True)


# --------------------------------------------------------------- detetores que já existem
# cada regra da 4.3 acusa uma coluna (a que corrigir_erros() muda)
COLUNA_DA_REGRA = {
    "Duration ≤ 0": "Duration", "Duration = 9999 (sentinela)": "Duration",
    "Duration em milissegundos": "Duration", "Relevance não positiva": "Relevance",
    "Year fora de YYYY-MM-DD": "Year", "LowestYear fora de DD/MM/YYYY": "LowestYear",
    "Year no futuro": "Year", "LowestYear no futuro": "LowestYear",
    "ActualYear sem 4 dígitos": "ActualYear", "ActualYear = 9999 (sentinela)": "ActualYear",
    "ActualYear no futuro": "ActualYear",
    "LowestYear depois de ActualYear": "ActualYear",   # corrigir_erros() apaga o ActualYear
    "ActualYear ≠ ano de Year": "ActualYear",
    "n.º MoodsAllWeights ≠ n.º MoodsAll": "MoodsAllWeights",
    "n.º GenreWeights ≠ n.º Genres": "GenreWeights",
    "n.º ThemeWeights ≠ n.º Themes": "ThemeWeights",
    "n.º StyleWeights ≠ n.º Styles": "StyleWeights",
    "n.º AppearancesAlbumIDs ≠ n.º AppearancesTrackIDs": "AppearancesAlbumIDs",
    "Sample vs SampleURL": "SampleURL",
    "num_Genres ≠ n.º Genres": "num_Genres", "num_MoodsAll ≠ n.º MoodsAll": "num_MoodsAll",
}


# as regras de formato apanham as datas do original escritas no outro formato. São válidas e
# corrigir_erros() não lhes mexe, por isso não contam como detetor de erros (ficam só como diagnóstico).
REGRAS_SO_DIAGNOSTICO = ["Year fora de YYYY-MM-DD", "LowestYear fora de DD/MM/YYYY"]


def _tabela(song_ids, coluna, detetor):
    return pd.DataFrame({"song_id": list(song_ids), "coluna": coluna, "detetor": detetor})


def det_regras(df):
    """4.3: uma linha por célula apanhada por cada regra de detetar_erros()."""
    e = detetar_erros(df).drop(columns=REGRAS_SO_DIAGNOSTICO)
    partes = [_tabela(df.loc[e[r], "Audio_Song"], COLUNA_DA_REGRA[r], f"4.3 {r}")
              for r in e.columns if e[r].any()]
    return pd.concat(partes, ignore_index=True)


def det_faltas(df):
    """4.2: uma célula vazia é 'detetada' como falta (é o detetor mais simples que há)."""
    partes = [_tabela(df.loc[df[c].isna(), "Audio_Song"], c, "4.2 célula vazia")
              for c in df.columns if df[c].isna().any()]
    return pd.concat(partes, ignore_index=True)


def det_duplicados_exatos(df):
    """4.1.1: linhas idênticas (a 2.ª ocorrência é a que está a mais)."""
    return _tabela(df.loc[df.duplicated(), "Audio_Song"], "<linha>", "4.1.1 linha idêntica")


# 4.4: cada motivo de detalhar_outliers() acusa uma coluna
def det_outliers(df_corrigido, params):
    """4.4 (decisão final): corre sobre o treino JÁ corrigido pela 4.3, como na limpeza."""
    from outliers import detalhar_outliers
    m = detalhar_outliers(df_corrigido, params)
    coluna = {"Duration em minutos": "Duration", **{f"{c} extremo e sozinho": c for c in params}}
    partes = [_tabela(df_corrigido.loc[m[r], "Audio_Song"], coluna[r], f"4.4 {r}")
              for r in m.columns if m[r].any()]
    return pd.concat(partes, ignore_index=True) if partes else _tabela([], "", "")


def det_univariados(df_corrigido):
    """4.4.1: os três critérios (z-score, z modificado, Tukey) em cada coluna numérica."""
    from outliers import marcar_univariado
    m = marcar_univariado(df_corrigido)
    partes = [_tabela(df_corrigido.loc[m[(col, crit)], "Audio_Song"], col, f"4.4.1 {crit}")
              for col, crit in m.columns if m[(col, crit)].any()]
    return pd.concat(partes, ignore_index=True)


def celulas_ainda_erradas(df_corrigido, colunas):
    """Células cujo valor, DEPOIS da 4.3, ainda é diferente do original (vazias não contam).

    É o alvo certo para avaliar a 4.4: o que a 4.3 já corrigiu (ex.: ms -> s) deixou de estar errado.
    """
    orig = pd.read_csv(ORIG / "metadata.csv").drop_duplicates("Audio_Song").set_index("Audio_Song")
    df = df_corrigido.drop_duplicates("Audio_Song")
    partes = []
    for c in colunas:
        x = pd.to_numeric(df[c], errors="coerce").values
        o = pd.to_numeric(orig[c], errors="coerce").reindex(df["Audio_Song"]).values
        errado = ~np.isnan(x) & ~np.isnan(o) & ~np.isclose(x, o, rtol=1e-6)
        partes.append(pd.DataFrame({"song_id": df["Audio_Song"].values[errado], "coluna": c}))
    return pd.concat(partes, ignore_index=True)


def celulas_assinaladas(df, extra=()):
    """Junta tudo o que os detetores assinalam. `extra`: tabelas de detetores novos."""
    partes = [det_duplicados_exatos(df), det_faltas(df), det_regras(df), *extra]
    return pd.concat(partes, ignore_index=True).drop_duplicates()


# --------------------------------------------------------------- 6.1 avaliação
CHAVE = ["song_id", "coluna"]


def por_codigo(assinaladas, truth):
    """Por código de defeito: quantos há no treino, quantos foram encontrados e por que detetor."""
    cel = assinaladas.drop_duplicates(CHAVE)                      # basta um detetor ter apanhado
    t = truth.merge(cel[CHAVE].assign(encontrado=True), on=CHAVE, how="left")
    t["encontrado"] = t["encontrado"].fillna(False).astype(bool)

    quem = (truth.merge(assinaladas, on=CHAVE)
                 .groupby("codigo")["detetor"]
                 .agg(lambda d: ", ".join(f"{k} ({v})" for k, v in d.value_counts().items())))

    tab = t.groupby("codigo").agg(no_treino=("encontrado", "size"), encontrados=("encontrado", "sum"))
    tab["falhados"] = tab["no_treino"] - tab["encontrados"]
    tab["recall"] = (tab["encontrados"] / tab["no_treino"]).round(2)
    tab.insert(0, "família", [FAMILIAS[c[0]] for c in tab.index])
    tab.insert(1, "defeito", [DESCRICAO[c] for c in tab.index])
    tab["apanhado por"] = quem.reindex(tab.index).fillna("—")
    return tab


def por_detetor(assinaladas, truth):
    """Por detetor: quantas células assinala, quantas estão na truth (e de que código) e quantas não."""
    m = assinaladas.merge(truth[CHAVE + ["codigo"]], on=CHAVE, how="left")
    tab = m.groupby("detetor").agg(assinaladas=("codigo", "size"), na_truth=("codigo", "count"))
    tab["fora_da_truth"] = tab["assinaladas"] - tab["na_truth"]
    tab["precisão"] = (tab["na_truth"] / tab["assinaladas"]).round(2)
    tab["códigos apanhados"] = (m.dropna(subset=["codigo"]).groupby("detetor")["codigo"]
                                 .agg(lambda c: ", ".join(f"{k} ({v})" for k, v in
                                                          c.value_counts().sort_index().items())))
    return tab.fillna({"códigos apanhados": "—"}).sort_values("assinaladas", ascending=False)


def fora_da_truth(assinaladas, truth, df):
    """As células assinaladas que nunca foram estragadas, com o valor que têm (é o do original)."""
    m = assinaladas.merge(truth[CHAVE].assign(t=1), on=CHAVE, how="left")
    m = m[m["t"].isna()].drop(columns="t")
    valores = df.drop_duplicates("Audio_Song").set_index("Audio_Song")
    m["valor"] = [valores.at[s, c] if c in valores.columns else "" for s, c in zip(m["song_id"], m["coluna"])]
    return m


# --------------------------------------------------------------- curva precisão-recall
def pr_curva(score, positivo):
    """Precisão e recall para cada limiar de um score (maior = mais suspeito)."""
    ordem = np.argsort(-score)
    s, p = score[ordem], positivo[ordem]
    tp = np.cumsum(p)
    prec = tp / np.arange(1, len(p) + 1)
    rec = tp / p.sum()
    ultimos = np.r_[s[1:] != s[:-1], True]        # um ponto por limiar distinto
    return pd.DataFrame({"limiar": s[ultimos], "precisão": prec[ultimos], "recall": rec[ultimos]})


def score_mad(df_corrigido, params):
    """|z modificado| de cada célula numérica, com a mediana e o MAD aprendidos na 4.4 (ajustar_outliers).

    É a mesma conta de outliers.z_modificado(), mas devolve o score em vez de True/False,
    para se poder variar o limiar e desenhar a curva.
    """
    df = df_corrigido.drop_duplicates("Audio_Song")
    partes = []
    for c, p in params.items():
        x = df[c].astype(float)
        ok = x.notna()
        z = (0.6745 * (x - p["mediana"]) / p["mad"]).abs()
        partes.append(pd.DataFrame({"song_id": df.loc[ok, "Audio_Song"], "coluna": c, "z": z[ok]}))
    return pd.concat(partes, ignore_index=True)


# --------------------------------------------------------------- 6.3 imputação contra os valores reais
def valores_reais(song_ids, coluna):
    """Valor original (merge_original) de uma coluna para cada música."""
    orig = pd.read_csv(ORIG / "metadata.csv").drop_duplicates("Audio_Song").set_index("Audio_Song")
    return pd.to_numeric(orig[coluna], errors="coerce").reindex(song_ids).values


def erros_de_imputacao(imputado, real):
    """MAE, RMSE e viés (imputado − real; negativo = subestima)."""
    d = np.asarray(imputado, float) - np.asarray(real, float)
    return {"n": len(d), "MAE": np.abs(d).mean(), "RMSE": np.sqrt((d ** 2).mean()), "viés": d.mean()}
