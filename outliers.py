"""4.4 Outliers (Zé).

Um outlier é um valor RARO, que pode ser verdade (ao contrário de um erro, 4.3,
que é impossível). 4.4.1-4.4.2 detetam e comparam; 4.4.3-4.4.5 decidem o que
fazer, e essa decisão está nas funções do fim deste ficheiro (para o Kiko, 4.6).

Todos os limiares (média, desvio, mediana, MAD, quartis) são aprendidos no
conjunto que se passa — no projeto, SÓ o treino.

Uso na 4.6 (depois de corrigir_erros e antes de imputar):
    params = ajustar_outliers(treino)                 # aprende só no treino
    treino, custo = corrigir_outliers(treino, params) # repara em vez de apagar
    teste, _ = corrigir_outliers(teste, params)       # mesmas regras no teste
    marcar_outliers(df, params)                       # True = linha com um outlier que é erro
"""
import numpy as np
import pandas as pd

COLUNAS_NUMERICAS = ["Duration", "Relevance", "ActualYear"]


# ------------------------------------------------------------ 4.4.1 univariados
def z_score(s, limite=3.0):
    """|z| > limite, com z = (x - média) / desvio padrão."""
    z = (s - s.mean()) / s.std()
    return z.abs() > limite


def z_modificado(s, limite=3.5):
    """|z modificado| > limite, com mediana e MAD em vez de média e desvio.

    0.6745 faz o MAD valer o mesmo que o desvio padrão numa normal
    (Iglewicz e Hoaglin, o limite 3.5 é o deles).
    """
    mediana = s.median()
    mad = (s - mediana).abs().median()
    mz = 0.6745 * (s - mediana) / mad
    return mz.abs() > limite


def cercas_tukey(s, k=1.5):
    """Fora de [Q1 - k·IQR, Q3 + k·IQR]: o critério do boxplot."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


CRITERIOS = {"z-score": z_score, "z modificado (MAD)": z_modificado, "Tukey": cercas_tukey}


def marcar_univariado(df, colunas=COLUNAS_NUMERICAS):
    """Uma tabela True/False por (coluna, critério). NaN nunca é marcado."""
    marcas = {}
    for col in colunas:
        s = df[col]
        for nome, criterio in CRITERIOS.items():
            marcas[(col, nome)] = criterio(s.dropna()).reindex(df.index, fill_value=False)
    return pd.DataFrame(marcas)


# ------------------------------------------------- 4.4.5 a decisão (para a 4.6)
# Uma faixa completa pode durar 11 minutos (há uma de 656 s no treino e é verdadeira).
# Acima de 20 minutos já não se acredita: é conhecimento do domínio, não estatística.
DURACAO_MAX_PLAUSIVEL = 20 * 60
LIMITE_MAD = 3.5      # o mesmo do z modificado
RAIO_EM_MADS = 3      # "perto" = a menos de 3 MAD
MIN_VIZINHOS = 3      # com menos de 3 valores do treino por perto (contando o próprio), está sozinho


def ajustar_outliers(treino, colunas=COLUNAS_NUMERICAS):
    """Aprende SÓ no treino (já passado por corrigir_erros) tudo o que a decisão precisa.

    Por coluna: mediana e MAD (para dizer o que é extremo), o raio de vizinhança
    (3 MAD) e os valores do treino (para dizer se um extremo está sozinho ou em grupo).
    """
    params = {}
    for col in colunas:
        s = treino[col].dropna().astype(float)
        mediana = s.median()
        mad = (s - mediana).abs().median()
        params[col] = {
            "mediana": mediana,
            "mad": mad,
            "lim_baixo": mediana - LIMITE_MAD * mad / 0.6745,
            "lim_alto": mediana + LIMITE_MAD * mad / 0.6745,
            "raio": RAIO_EM_MADS * mad,
            "valores": np.sort(s.to_numpy()),
        }
    return params


def vizinhos_no_treino(s, p):
    """Para cada valor, quantos valores do treino estão a menos de p['raio'] dele."""
    v = p["valores"]
    x = s.to_numpy(dtype=float)
    n = np.searchsorted(v, x + p["raio"], side="right") - np.searchsorted(v, x - p["raio"], side="left")
    return pd.Series(n, index=s.index)


def detalhar_outliers(df, params):
    """Uma coluna True/False por motivo (como detetar_erros na 4.3). NaN nunca é marcado.

    - "Duration em minutos": abaixo do limite do MAD (≈14 s, impossível para uma faixa
      completa) e, multiplicada por 60, dá uma duração plausível. É um erro de unidade.
    - "<col> extremo e sozinho": fora dos limites do MAD E sem vizinhos no treino.
      Um extremo dentro de um grupo (Relevance ≈ 1.5, anos 50) é uma subpopulação: fica.
    - Exceção do domínio: uma Duration longa até 20 minutos é plausível e fica (4.4.5).
    """
    r = {}
    d = params["Duration"]
    dur = df["Duration"].astype(float)
    minutos = (dur < d["lim_baixo"]) & (dur * 60).between(d["lim_baixo"], DURACAO_MAX_PLAUSIVEL)
    r["Duration em minutos"] = minutos

    for col, p in params.items():
        s = df[col].astype(float)
        extremo = (s < p["lim_baixo"]) | (s > p["lim_alto"])
        sozinho = vizinhos_no_treino(s.fillna(p["mediana"]), p) < MIN_VIZINHOS
        marca = extremo & sozinho
        if col == "Duration":   # longa mas plausível fica; curta demais já é "minutos"
            marca &= ~minutos & (s > DURACAO_MAX_PLAUSIVEL)
        r[f"{col} extremo e sozinho"] = marca

    return pd.DataFrame(r, index=df.index).fillna(False).astype(bool)


def marcar_outliers(df, params):
    """True = a linha tem um outlier que é erro. Os extremos corretos ficam False.

    É a interface combinada com o Kiko. Na 4.6 recomenda-se corrigir_outliers
    (repara o valor e não perde a música); depois disso esta função já devolve tudo False.
    """
    return detalhar_outliers(df, params).any(axis=1)


def corrigir_outliers(df, params):
    """Repara em vez de apagar. Devolve (df, custo).

    - Duration em minutos -> × 60 (o valor verdadeiro recupera-se).
    - extremo e sozinho   -> NaN (a imputação da 4.2 preenche; o ActualYear
                             volta a vir do Year quando ele existe).
    Serve igual para o treino e para o teste: as linhas do teste não se podem apagar.
    """
    m = detalhar_outliers(df, params)
    df = df.copy()
    custo = {}

    minutos = m["Duration em minutos"]
    df.loc[minutos, "Duration"] = df.loc[minutos, "Duration"] * 60
    custo["Duration minutos -> segundos"] = int(minutos.sum())

    for col in params:
        mau = m[f"{col} extremo e sozinho"]
        df.loc[mau, col] = np.nan
        custo[f"{col} extremo e sozinho -> NaN"] = int(mau.sum())

    return df, custo
