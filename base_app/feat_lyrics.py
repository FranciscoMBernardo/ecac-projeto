"""Features das letras (dono: Zé; embedding MiniLM: André). Secções 10.1 e 10.2-10.4.

CONTRATO (igual para todos os feat_*.py):
- recebe o caminho do .txt de UMA música (ou None) e devolve um dict;
- as MESMAS chaves para todas as músicas, com o prefixo lyr_ (embedding: lyr_minilm_000...);
- número em falta -> float("nan"); texto para um vectorizer do Pipeline -> "" se faltar;
- 10.1: pelo menos 10 colunas desenhadas, de pelo menos 3 grupos (conteúdo, estilo,
  estrutura da canção, semântica), cada uma documentada com o eixo esperado;
- um léxico (ex.: Warriner, referência [4] do enunciado) pode ser lido aqui, porque não é
  aprendido nos nossos dados; um vocabulário aprendido (TF-IDF) fica no Pipeline.

------------------------------------------------------------------------------------------
10.1 Features desenhadas (16 colunas, 3 grupos). Nada é aprendido: só contagens e listas
fixas de palavras escritas à mão. Letra em falta (ou ficheiro vazio) -> NaN em todas.
"Palavra" = sequência de letras/apóstrofos (regex _PALAVRA), em minúsculas.

ESTILO (como está escrita)
  lyr_n_words           n.º de palavras                                   eixo: arousal
  lyr_ttr               riqueza do vocabulário: média do (palavras
                        distintas / palavras) em janelas de 50 palavras
                        (MATTR; o TTR simples desce só por a letra ser
                        longa)                                            eixo: nenhum
  lyr_mean_word_len     comprimento médio das palavras (letras)           eixo: nenhum
  lyr_exclam_rate       "!" por palavra                                   eixo: arousal
  lyr_question_rate     "?" por palavra                                   eixo: nenhum
  lyr_upper_ratio       fração de letras em MAIÚSCULAS (gritar)           eixo: arousal

ESTRUTURA DA CANÇÃO
  lyr_n_lines           n.º de linhas com texto                           eixo: arousal
  lyr_n_stanzas         n.º de estrofes (blocos separados por linha vazia) eixo: nenhum
  lyr_words_per_line    palavras por linha (média)                        eixo: arousal
  lyr_repeated_lines    fração de linhas que repetem uma linha anterior   eixo: arousal
                        (refrão; comparação em minúsculas, sem pontuação)
  lyr_max_line_repeat   quantas vezes aparece a linha mais repetida       eixo: arousal
  lyr_compression       tamanho comprimido (zlib) / tamanho original:
                        baixo = letra muito repetitiva                    eixo: arousal

CONTEÚDO (de quem e de quê se fala; listas fixas abaixo)
  lyr_first_person      "I, me, my..." por palavra (canção sobre si)      eixo: valence
  lyr_second_person     "you, your..." por palavra (canção para alguém)   eixo: valence
  lyr_negation          "not, no, never, n't..." por palavra              eixo: valence (-)
  lyr_love_words        "love, heart, kiss, baby..." por palavra          eixo: valence (+)

Os eixos são a HIPÓTESE (o que se espera antes de ver os dados). A 10.1 pede para a comparar
com a associação de cada feature com valence e arousal nas músicas de treino.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

_PALAVRA = re.compile(r"[a-z]+(?:'[a-z]+)*")
_MATTR_JANELA = 50

PRIMEIRA_PESSOA = frozenset("i me my mine myself i'm i've i'll i'd".split())
SEGUNDA_PESSOA = frozenset("you your yours yourself you're you've you'll you'd ya".split())
NEGACAO = frozenset("no not never nothing nobody nowhere none neither nor cannot".split())
AMOR = frozenset("love loving loved lover heart kiss kisses baby darling honey sweet".split())

FEATURES = (
    "lyr_n_words", "lyr_ttr", "lyr_mean_word_len", "lyr_exclam_rate", "lyr_question_rate",
    "lyr_upper_ratio",
    "lyr_n_lines", "lyr_n_stanzas", "lyr_words_per_line", "lyr_repeated_lines",
    "lyr_max_line_repeat", "lyr_compression",
    "lyr_first_person", "lyr_second_person", "lyr_negation", "lyr_love_words",
)


def lyric_features(lyrics_path=None) -> dict:
    """Uma letra -> 16 features desenhadas (prefixo lyr_). Sem letra -> tudo NaN."""
    texto = _ler(lyrics_path)
    if not texto.strip():
        return {nome: float("nan") for nome in FEATURES}
    return engineered_features(texto)


def engineered_features(texto: str) -> dict:
    """As 16 features a partir do texto da letra (separado para se poder testar sem ficheiros)."""
    linhas_todas = [l.strip() for l in texto.splitlines()]
    linhas = [l for l in linhas_todas if l]
    palavras = _PALAVRA.findall(texto.lower())
    n = len(palavras)
    if n == 0:
        return {nome: float("nan") for nome in FEATURES}

    letras = [c for c in texto if c.isalpha()]
    linhas_norm = [" ".join(_PALAVRA.findall(l.lower())) for l in linhas]
    linhas_norm = [l for l in linhas_norm if l]
    contagem_linhas = Counter(linhas_norm)
    bruto = texto.encode("utf-8")

    def taxa(lista):
        return sum(p in lista for p in palavras) / n

    return {
        # estilo
        "lyr_n_words": float(n),
        "lyr_ttr": _mattr(palavras, _MATTR_JANELA),
        "lyr_mean_word_len": float(np.mean([len(p.replace("'", "")) for p in palavras])),
        "lyr_exclam_rate": texto.count("!") / n,
        "lyr_question_rate": texto.count("?") / n,
        "lyr_upper_ratio": sum(c.isupper() for c in letras) / len(letras),
        # estrutura
        "lyr_n_lines": float(len(linhas)),
        "lyr_n_stanzas": float(_n_estrofes(linhas_todas)),
        "lyr_words_per_line": n / len(linhas),
        "lyr_repeated_lines": (_repetidas(linhas_norm) / len(linhas_norm)) if linhas_norm else 0.0,
        "lyr_max_line_repeat": float(max(contagem_linhas.values())) if contagem_linhas else 0.0,
        "lyr_compression": len(zlib.compress(bruto, 9)) / len(bruto),
        # conteúdo
        "lyr_first_person": taxa(PRIMEIRA_PESSOA),
        "lyr_second_person": taxa(SEGUNDA_PESSOA),
        "lyr_negation": (taxa(NEGACAO) * n + sum(p.endswith("n't") for p in palavras)) / n,
        "lyr_love_words": taxa(AMOR),
    }


# ------------------------------------------------------------------ auxiliares
def _ler(lyrics_path) -> str:
    if lyrics_path is None:
        return ""
    path = Path(lyrics_path)
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


def _mattr(palavras: list[str], janela: int) -> float:
    """Moving-average type/token ratio. Letra mais curta que a janela -> TTR simples."""
    if len(palavras) <= janela:
        return len(set(palavras)) / len(palavras)
    contagem = Counter(palavras[:janela])
    soma = len(contagem)                   # distintas na 1.ª janela
    for i in range(janela, len(palavras)):  # desliza a janela uma palavra de cada vez
        sai, entra = palavras[i - janela], palavras[i]
        contagem[sai] -= 1
        if contagem[sai] == 0:
            del contagem[sai]
        contagem[entra] += 1
        soma += len(contagem)
    n_janelas = len(palavras) - janela + 1
    return soma / n_janelas / janela        # média de (distintas / janela)


def _n_estrofes(linhas_todas: list[str]) -> int:
    """Blocos de linhas com texto separados por uma ou mais linhas vazias."""
    n, dentro = 0, False
    for linha in linhas_todas:
        if linha and not dentro:
            n += 1
        dentro = bool(linha)
    return n


def _repetidas(linhas_norm: list[str]) -> int:
    """Quantas linhas já tinham aparecido antes (a 1.ª ocorrência não conta)."""
    vistas, rep = set(), 0
    for linha in linhas_norm:
        if linha in vistas:
            rep += 1
        vistas.add(linha)
    return rep


# =====================================================================================
# André: lyric_embedding (10.2) - all-MiniLM-L6-v2 (ecac_extractors.LyricsEmbedder)
# =====================================================================================
# A letra é lida sem linhas vazias, partida em pedaços que cabem no limite de word pieces do
# modelo, cada pedaço vira um vetor de 384 números (comprimento 1), e fica a média pesada pelo
# tamanho de cada pedaço, normalizada outra vez. Modelo congelado, nada treinado aqui (10.6).
# NOTA: lyric_features() (Zé) continua só com as desenhadas, para a tabela da 10.1. Para o modelo
# usar o embedding, junta-se esta função em lyric_features ou no feature_row do student_pipeline.
MINILM_DIM = 384
_MINILM_CACHE = "all-MiniLM-L6-v2_chunks_v1"
NOMES_MINILM = [f"lyr_minilm_{i:03d}" for i in range(MINILM_DIM)]
_MINILM = None


def _minilm():
    """O modelo é carregado UMA vez, e só quando há uma letra que ainda não está na cache."""
    global _MINILM
    if _MINILM is None:
        from ecac_extractors import LyricsEmbedder
        _MINILM = LyricsEmbedder()
    return _MINILM


def lyric_embedding(lyrics_path=None) -> dict:
    """André: as 384 colunas do MiniLM (nan em todas se não houver letra legível ou se estiver vazia)."""
    if lyrics_path is None or not Path(lyrics_path).is_file() or not _ler(lyrics_path).strip():
        return {nome: float("nan") for nome in NOMES_MINILM}   # letra vazia: nem se carrega o modelo
    from cache import cached_vector
    try:
        vetor = cached_vector(lyrics_path, lambda p: _minilm()(Path(p)), _MINILM_CACHE)
    except (OSError, ValueError, RuntimeError):  # letra vazia/ilegível; um erro de instalação não é apanhado
        return {nome: float("nan") for nome in NOMES_MINILM}
    if vetor.shape != (MINILM_DIM,):
        return {nome: float("nan") for nome in NOMES_MINILM}
    return dict(zip(NOMES_MINILM, vetor.astype(float).tolist()))
