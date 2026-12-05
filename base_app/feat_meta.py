"""Features dos metadados (dono: Zé). Secções 10.1 (colunas mantidas na 3) e 10.5 (tags).

CONTRATO (igual para todos os feat_*.py):
- recebe UMA música e devolve um dict {nome_da_feature: valor};
- as MESMAS chaves para todas as músicas, com o prefixo meta_;
- número em falta -> float("nan"); texto em falta -> "" (nunca NaN: o CountVectorizer rejeita-o);
- NUNCA usar Moods, MoodsAll, MoodsAllWeights, num_MoodsAll nem Relevance (leakage, secções 3 e 3.3);
- nada se aprende aqui: vocabulários, medianas, escalas, tudo o que vem dos dados fica no Pipeline
  (make_pipeline em student_pipeline.py), para ser ajustado só no treino.

`metadata` é uma linha do metadata.csv como texto ("Duration" -> "215"), sem o Quadrant.
Uma célula vazia não aparece no dict.

------------------------------------------------------------------------------------------
10.5 Colunas de tags
------------------------------------------------------------------------------------------
As colunas de tags são listas "a,b,c". Quais se podem usar:

  coluna                       decisão   porquê
  Genres, Styles               USAR      descrevem o estilo musical, não a emoção
  Moods, MoodsAll(+Weights)    NÃO       as etiquetas de emoção do AllMusic deram origem ao
                                         quadrante: é leakage (2.3 e 3.3, V = 0,58 / 0,76)
  Themes (+ThemeWeights)       NÃO       vem da mesma página do AllMusic e diz a emoção
                                         ("Feeling Blue", "Heartache"): leakage (3.3, V = 0,60)
  GenreWeights, StyleWeights   não       só dizem a força de cada tag; a codificação binária
                                         ignora-os (as tags fracas contam como as fortes)
  AppearancesTrackIDs/AlbumIDs NÃO       identificadores: o kNN só os poderia memorizar

Como se codificam (multi-hot): cada música vira um texto com uma palavra por tag
("pop_rock alternative_indie_rock"), e um CountVectorizer(binary=True) DENTRO do Pipeline
faz uma coluna 0/1 por tag. O vocabulário é aprendido no fit, ou seja só nas músicas de treino
(10.6); uma tag que só aparece no teste é simplesmente ignorada.

- Genres e Styles partilham o mesmo vocabulário (sem prefixo g_/s_): no dataset estragado
  há estilos escritos na coluna Genres ("Dance-Pop", "Soul"...), e assim contam como a mesma tag.
- min_df=2: uma tag que só aparece numa música de treino nunca pode ser partilhada com um
  vizinho de treino; só acrescenta uma dimensão inútil ao kNN. Testado em CV agrupada por artista
  (só treino, kNN k=15 cosseno, macro-F1): min_df 1 -> 0,617; 2 -> 0,619; 5 -> 0,593; 10 -> 0,557.
  As diferenças entre 1, 2 e 5 estão dentro do desvio entre folds (~0,04); o min_df pode entrar
  na grelha da 12. Comparação (mesmo protocolo): Themes 0,63, Moods 0,88, MoodsAll 0,86 ->
  confirmam o leakage: sozinhas batem tudo o resto.
- meta_tags_missing = 1 quando a música não tem Genres nem Styles (3 % do treino): sem isto
  essas músicas ficam com o vetor todo a zero, igual ao de uma música só com tags raras.
- A imputação dos Genres pelos Styles (4.2, utils.imputar) não é preciso repetir aqui:
  os próprios Styles já entram como tags.
"""
from __future__ import annotations

import re

import numpy as np

_NAO_ALFANUM = re.compile(r"[^0-9a-z]+")

# 10.5: as únicas colunas de tags que entram (ver a tabela no topo)
COLUNAS_TAGS = ("Genres", "Styles")

# nome da coluna de texto que o Pipeline tem de passar ao CountVectorizer
TAG_COLUMN = "meta_tags"
TAG_MIN_DF = 2


def metadata_features(metadata: dict | None) -> dict:
    """Uma música -> dict com as features dos metadados (prefixo meta_)."""
    metadata = metadata or {}
    duration = _duration(metadata.get("Duration"))
    year = _ano(metadata)
    tags = tag_text(metadata)
    return {
        # 10.1: colunas numéricas mantidas na 3 (Duration, ActualYear, StyleWeights)
        "meta_duration_sec": duration,
        "meta_year": year,
        "meta_duration_missing": float(np.isnan(duration)),
        "meta_year_missing": float(np.isnan(year)),
        "meta_n_genres": float(_n_itens(metadata.get("Genres"))),
        "meta_n_styles": float(_n_itens(metadata.get("Styles"))),
        "meta_style_weight_mean": _peso_medio(metadata.get("Styles"), metadata.get("StyleWeights")),
        # 10.5
        TAG_COLUMN: tags,
        "meta_tags_missing": float(tags == ""),
    }


# ------------------------------------------------------------------ 10.5 tags
def normalizar_tag(tag: str) -> str:
    """'Alternative/Indie Rock' -> 'alternative_indie_rock'. Uma tag = uma palavra só."""
    return _NAO_ALFANUM.sub("_", str(tag).strip().lower()).strip("_")


def tag_text(metadata: dict) -> str:
    """Genres + Styles de uma música num texto separado por espaços ("" se não houver tags).

    Ordenado e sem repetições, para a mesma música dar sempre o mesmo texto.
    """
    tags = set()
    for coluna in COLUNAS_TAGS:
        valor = metadata.get(coluna)
        if valor is None:
            continue
        for tag in str(valor).split(","):
            tag = normalizar_tag(tag)
            if tag:
                tags.add(tag)
    return " ".join(sorted(tags))


def make_tag_vectorizer(min_df: int = TAG_MIN_DF):
    """O CountVectorizer da 10.5, para pôr no Pipeline (é ele que aprende o vocabulário no treino).

    Uso no make_pipeline, dentro de um ColumnTransformer:
        ("tags", make_tag_vectorizer(), TAG_COLUMN)      # string, não lista: o vectorizer quer 1D
    """
    from sklearn.feature_extraction.text import CountVectorizer

    return CountVectorizer(
        binary=True,            # multi-hot: tem a tag ou não tem
        min_df=min_df,          # tag em pelo menos min_df músicas de treino
        lowercase=False,        # já vem normalizada por normalizar_tag
        token_pattern=r"[^ ]+", # cada palavra separada por espaço é uma tag inteira
    )


# ------------------------------------------------------------------ 10.1 colunas numéricas
# As regras da 4.3 (utils.corrigir_erros) que se aplicam a UMA linha sem estatística nenhuma.
# Repetem-se aqui porque a app recebe a linha em bruto (não passa pela limpeza.py).
# Os limiares dos outliers (4.4) e as medianas (4.2) são aprendidos: ficam no Pipeline (imputer).
#   meta_duration_sec       Duration em segundos. ms (>=10000 e múltiplo de 1000) -> /1000;
#                           <=0 ou 9999 (sentinela) -> NaN                       eixo: arousal
#   meta_year               ano da música: ano de Year; se faltar, ActualYear válido
#                           (4 dígitos); se faltar, ano de LowestYear. Year e ActualYear
#                           são iguais no original (4.2), por isso Year vem primeiro.
#                           Futuro (> 2026) ou 9999 -> NaN                       eixo: nenhum
#   meta_*_missing          indicador de falta das duas anteriores (a falta da Duration
#                           foi vista como MNAR na 4.2)
#   meta_n_genres/_styles   n.º de tags (0 se vazio)                             eixo: nenhum
#   meta_style_weight_mean  média dos StyleWeights (força das tags de estilo);
#                           NaN se faltar ou se o n.º de pesos ≠ n.º de estilos (4.3)  eixo: nenhum
_HOJE_ANO = 2026  # o mesmo HOJE de utils.py


def _duration(value) -> float:
    if value is None:
        return np.nan
    text = str(value).strip()
    if text == "":
        return np.nan
    try:
        d = float(text)
    except ValueError:
        return np.nan
    if d >= 10000 and d != 9999 and d % 1000 == 0:   # milissegundos
        d /= 1000
    if d <= 0 or d == 9999:
        return np.nan
    return d


def _ano_valido(texto, padrao) -> float:
    if texto is None:
        return np.nan
    m = re.search(padrao, str(texto).strip())
    if m is None:
        return np.nan
    ano = float(next(g for g in m.groups() if g))
    return np.nan if ano > _HOJE_ANO else ano


def _ano(metadata: dict) -> float:
    # Year e LowestYear aparecem nos dois formatos (4.3: "fora do formato" mas datas válidas).
    # Year também só com o ano ("1999"): é o que uma pessoa escreve no formulário da app (16.4).
    # No dataset não há nenhum Year assim, por isso a matriz de features não muda.
    for coluna, padrao in (("Year", r"^(\d{4})-|/(\d{4})$|^(\d{4})$"),
                           ("ActualYear", r"^(\d{4})(?:\.0)?$"),
                           ("LowestYear", r"/(\d{4})$|^(\d{4})-")):
        ano = _ano_valido(metadata.get(coluna), padrao)
        if not np.isnan(ano):
            return ano
    return np.nan


def _n_itens(valor) -> int:
    if valor is None or str(valor).strip() == "":
        return 0
    return len([t for t in str(valor).split(",") if t.strip()])


def _peso_medio(tags, pesos) -> float:
    if pesos is None or str(pesos).strip() == "":
        return np.nan
    try:
        valores = [float(p) for p in str(pesos).split(",") if p.strip()]
    except ValueError:
        return np.nan
    if not valores or len(valores) != _n_itens(tags):
        return np.nan
    return float(np.mean(valores))
