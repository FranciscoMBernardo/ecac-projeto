"""4.6 Dataset limpo (Kiko).

Junta numa só função as decisões das secções 4.1 a 4.4, pela ordem em que fazem sentido:

    4.1 duplicados  ->  4.3 erros  ->  4.4 outliers  ->  4.2 imputação

Porquê esta ordem:
- 4.1 primeiro: uma linha copiada conta duas vezes nas medianas e nos MAD que se aprendem a seguir.
- 4.3 antes de 4.4: um 9999 (sentinela) ou uma duração em milissegundos estragavam a mediana e o MAD
  que a 4.4 usa para dizer o que é "extremo".
- 4.4 antes de 4.2: os outliers que são erro passam a NaN e é a imputação que os preenche.

Tudo o que depende dos dados (limiares dos outliers, medianas, géneros por estilo) é aprendido
SÓ no treino e aplicado igual ao teste. O teste não perde linhas, salvo as cópias exatas da 4.1.1.

Uso:
    from utils import load_data
    from limpeza import aplicar_limpeza
    meta_train, meta_test, av_train, av_test = load_data()
    treino, teste, decisoes = aplicar_limpeza(meta_train, meta_test)
"""
import re

import pandas as pd

from utils import corrigir_erros, ajustar_imputacao, imputar
from outliers import ajustar_outliers, corrigir_outliers


# =====================================================================
# 4.1 Duplicados (as decisões da tabela 4.1.6)
# =====================================================================

# Linhas do treino a remover por serem a mesma canção ou gravação que outra (4.1.2 a 4.1.4).
# Estão escritas à mão porque foram encontradas por hash do áudio e pela letra: recalcular
# os hashes de 1 GB de áudio de cada vez que se limpa seria lento e daria sempre o mesmo resultado.
REMOVER_TREINO = {
    # mesma canção/gravação dos dois lados da fronteira de teste (4.1.4): sai a do treino
    "MT0003503243": "Godsmack – I F****** Hate You: mesmo áudio que uma música de teste",
    "MT0007132421": "Gloria Estefan – Rhythm Is Gonna Get You: mesma canção no teste",
    "MT0002294387": "Madonna – Deeper and Deeper [Album Edit]: versão de músicas do teste",
    "MT0001284282": "Madonna – Like a Virgin [Extended Remix]: versão de uma música do teste",
    "MT0011957429": "Marvin Gaye – Stubborn Kind of Fellow: versão de uma música do teste",
    "MT0001134958": "Hank Williams – I'm So Lonesome: mesma letra que uma música do teste",
    "MT0005540907": "Hank Ballard & the Midnighters – Look at Little Sister: mesma letra no teste",
    "MT0011847514": "Sparks – Amateur Hour: cover de uma música do teste (mesma letra)",
    "MT0006421356": "Karen Brooks – Faking Love: cover de uma música do teste (mesma letra)",
    # mesma gravação duas vezes no treino (4.1.2): fica MT0011933875, sai a cópia "Remastered"
    "A114-120": "Luther Vandross – Never Too Much - Remastered: mesmo áudio que MT0011933875",
}

# Covers no treino com a mesma letra: ficam as duas, mas no mesmo grupo de validação (4.1.6),
# senão uma está no treino do fold e a outra na validação e o score fica otimista.
JUNTAR_GRUPO = {
    "MT0030289937": "billie holiday",   # Louis Armstrong – Billie's Blues (cover de Billie Holiday)
}


def limpa_artista(a):
    """Nome do artista normalizado (4.1.5): minúsculas, sem 'The', sem pontuação nem espaços a mais."""
    a = str(a).lower()
    a = re.sub(r"^the ", "", a)
    a = re.sub(r"[^a-z0-9 ]", "", a)
    return " ".join(a.split())


def grupos_validacao(df):
    """Grupo de cada linha para o StratifiedGroupKFold (secção 8): o artista normalizado,
    com os covers do treino juntos ao grupo do original."""
    grupos = df["Artist"].map(limpa_artista)
    for song_id, grupo in JUNTAR_GRUPO.items():
        grupos[df["Audio_Song"] == song_id] = grupo
    # object e não o texto Arrow do pandas 3: o sklearn não consegue indexar um array Arrow
    return grupos.to_numpy(dtype=object)


def remover_duplicados(treino, teste):
    """4.1: devolve (treino, teste, custo). Só o treino perde linhas além das cópias exatas."""
    custo = {}
    n = len(treino)
    treino = treino.drop_duplicates()
    custo["4.1 cópias exatas (treino)"] = n - len(treino)

    n_teste = len(teste)
    teste = teste.drop_duplicates()
    custo["4.1 cópias exatas (teste)"] = n_teste - len(teste)

    a_remover = treino["Audio_Song"].isin(REMOVER_TREINO)
    faltam = set(REMOVER_TREINO) - set(treino["Audio_Song"])
    if faltam:
        raise ValueError(f"IDs de REMOVER_TREINO que não estão no treino: {sorted(faltam)}")
    treino = treino[~a_remover]
    custo["4.1 mesma canção/gravação (treino)"] = int(a_remover.sum())
    return treino.copy(), teste.copy(), custo


# =====================================================================
# 4.6 Tudo junto
# =====================================================================

# Colunas que são target leakage (secção 3 e 3.3): saem das features a partir da secção 9.
# A limpeza não as apaga, para as secções 4-6 ainda as poderem ver.
COLUNAS_LEAKAGE = ["Moods", "MoodsAll", "MoodsAllWeights", "num_MoodsAll", "Relevance"]


class Limpeza:
    """As regras da 4.3, 4.4 e 4.2 com os parâmetros aprendidos num treino.

    fit(treino)    aprende os limiares dos outliers e os valores da imputação (só no treino)
    transform(df)  aplica as regras a qualquer tabela (treino, teste ou uma música da app)
    """

    def fit(self, treino):
        treino, _ = corrigir_erros(treino)
        self.params_outliers_ = ajustar_outliers(treino)
        treino, _ = corrigir_outliers(treino, self.params_outliers_)
        self.params_imputacao_ = ajustar_imputacao(treino)
        return self

    def transform(self, df):
        """Devolve (df_limpo, custo) com o custo de cada passo, em número de valores alterados."""
        custo = {}
        df, c = corrigir_erros(df)
        custo.update({f"4.3 {k}": v for k, v in c.items()})
        df, c = corrigir_outliers(df, self.params_outliers_)
        custo.update({f"4.4 {k}": v for k, v in c.items()})
        df, c = imputar(df, self.params_imputacao_)
        custo.update({f"4.2 {k}": v for k, v in c.items()})
        return df, custo


def aplicar_limpeza(meta_train, meta_test, verbose=True):
    """4.6: aplica 4.1 -> 4.3 -> 4.4 -> 4.2, ajustado no treino e aplicado ao teste.

    Devolve (treino_limpo, teste_limpo, decisoes), em que decisoes tem uma linha por regra
    e o seu custo (linhas removidas ou valores alterados) no treino e no teste.
    """
    treino, teste, custo_dup = remover_duplicados(meta_train, meta_test)

    limpeza = Limpeza().fit(treino)
    treino, custo_treino = limpeza.transform(treino)
    teste, custo_teste = limpeza.transform(teste)

    linhas = []
    for regra, valor in custo_dup.items():
        lado = "teste" if "(teste)" in regra else "treino"
        linhas.append({"passo": regra.replace(" (treino)", "").replace(" (teste)", ""),
                       "unidade": "linhas removidas", lado: valor})
    for regra in custo_treino:
        unidade = "colunas removidas" if "colunas" in regra else "valores alterados"
        linhas.append({"passo": regra, "unidade": unidade,
                       "treino": custo_treino[regra], "teste": custo_teste[regra]})
    decisoes = (pd.DataFrame(linhas)
                .groupby(["passo", "unidade"], sort=False).sum(min_count=1)
                .fillna(0).astype(int).reset_index())

    if verbose:
        print(f"treino: {len(meta_train)} -> {len(treino)} linhas | "
              f"teste: {len(meta_test)} -> {len(teste)} linhas")
    return treino.reset_index(drop=True), teste.reset_index(drop=True), decisoes
