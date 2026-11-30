"""Features do áudio (dono: André). Secções 10.1 (desenhadas) e 10.2-10.4 (CNN14).

CONTRATO (igual para todos os feat_*.py):
- recebe o caminho do .mp3 de UMA música (ou None se não houver ficheiro) e devolve um dict;
- as MESMAS chaves para todas as músicas, com o prefixo aud_ (embedding: aud_cnn14_0000...);
- ficheiro em falta ou ilegível -> float("nan") em todas as chaves (o imputer do Pipeline trata);
- 10.1: pelo menos 10 colunas desenhadas, de pelo menos 4 grupos (melodia, harmonia, ritmo,
  dinâmica, timbre, expressividade, textura, forma), cada uma documentada com o eixo esperado;
- embeddings com cached_vector (from cache import cached_vector) e o modelo carregado UMA vez.

10.1 - FEATURES DESENHADAS
Todas são calculadas sobre o excerto de 30 s, convertido para mono e reamostrado a 22 050 Hz,
com janelas de 2048 amostras (~93 ms) e salto de 512 (~23 ms), os valores por omissão do librosa.
Nada aqui é aprendido nos dados: cada música é processada sozinha, por isso não há fuga do teste.
A documentação de cada coluna (grupo, o que mede, como, eixo esperado) está em FEATURES_10_1,
para a tabela da 10.1 se poder gerar a partir daqui e nunca ficar desatualizada.

Cache: as colunas desenhadas também passam pelo cached_vector (nome "aud_desenhadas_v1"),
porque o librosa demora cerca de 1 s por música. Se uma fórmula mudar, muda-se o _VERSAO.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

_SR = 22050          # taxa de amostragem de trabalho
_HOP = 512           # salto entre janelas (amostras)
_VERSAO = "aud_desenhadas_v1"

# perfis de tonalidade de Krumhansl-Kessler (dó maior e dó menor)
_PERFIL_MAIOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_PERFIL_MENOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# nome -> (grupo, o que mede e como, eixo esperado)
FEATURES_10_1 = {
    # --- dinâmica
    "aud_rms_db_media": ("dinâmica",
        "intensidade média: RMS por janela, em dB (ref. = 1), média no excerto", "arousal"),
    "aud_rms_db_desvio": ("dinâmica",
        "quanto a intensidade varia: desvio-padrão do RMS em dB", "arousal"),
    "aud_gama_dinamica_db": ("dinâmica",
        "gama dinâmica: percentil 95 menos percentil 5 do RMS em dB", "arousal"),
    # --- ritmo
    "aud_tempo_bpm": ("ritmo",
        "andamento estimado (librosa.beat.beat_track), em batidas por minuto", "arousal"),
    "aud_taxa_onsets": ("ritmo",
        "densidade de eventos: n.º de onsets (librosa.onset.onset_detect) por segundo", "arousal"),
    "aud_clareza_pulso": ("ritmo",
        "quão marcado é o pulso: máximo da autocorrelação normalizada do envelope de onsets "
        "entre 0.25 s e 2 s de atraso (30 a 240 bpm)", "arousal"),
    # --- timbre (cor do som)
    "aud_centroide_media": ("timbre",
        "brilho: centroide espectral médio, em Hz", "arousal"),
    "aud_centroide_desvio": ("timbre",
        "variação do brilho: desvio-padrão do centroide espectral, em Hz", "arousal"),
    "aud_planura_media": ("timbre",
        "ruído vs. som tonal: planura espectral média (0 = tonal, 1 = ruído branco)", "arousal"),
    "aud_zcr_media": ("timbre",
        "taxa média de passagens por zero (sons ásperos/percussivos têm mais)", "arousal"),
    # --- harmonia
    "aud_modo_maior_menor": ("harmonia",
        "modo: correlação do croma médio com o melhor perfil maior menos a do melhor perfil "
        "menor (Krumhansl-Kessler, as 12 tonalidades); > 0 soa a maior", "valence"),
    "aud_clareza_tonal": ("harmonia",
        "quão definida é a tonalidade: maior correlação do croma médio com os 24 perfis", "valence"),
    "aud_entropia_croma": ("harmonia",
        "dispersão harmónica: entropia (bits) do croma médio normalizado; alta = muitas "
        "notas com o mesmo peso, mais dissonante/ambíguo", "valence"),
    "aud_fracao_harmonica": ("harmonia",
        "energia da parte harmónica sobre a total, depois de separar harmónico e percussivo "
        "(librosa.effects.hpss)", "ambos"),
}
NOMES_10_1 = list(FEATURES_10_1)


def _nan_row() -> dict:
    return {nome: float("nan") for nome in NOMES_10_1}


def _modo_e_clareza(croma_medio):
    """Correlação com os 12 perfis maiores e os 12 menores (todas as tonalidades)."""
    if not np.isfinite(croma_medio).all() or croma_medio.std() == 0:
        return float("nan"), float("nan")
    maior = [np.corrcoef(croma_medio, np.roll(_PERFIL_MAIOR, k))[0, 1] for k in range(12)]
    menor = [np.corrcoef(croma_medio, np.roll(_PERFIL_MENOR, k))[0, 1] for k in range(12)]
    return max(maior) - max(menor), max(maior + menor)


def _calcular(audio_path) -> np.ndarray:
    """As colunas da 10.1, pela ordem de NOMES_10_1. Chamada só quando não está em cache."""
    import librosa  # só aqui: a app arranca mais depressa se nunca precisar dele

    y, sr = librosa.load(str(audio_path), sr=_SR, mono=True)
    if y.size < sr:  # menos de 1 s de som: não dá para medir nada com sentido
        return np.full(len(NOMES_10_1), np.nan)

    # dinâmica
    rms_db = librosa.amplitude_to_db(librosa.feature.rms(y=y, hop_length=_HOP)[0], ref=1.0)

    # ritmo
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=_HOP)
    tempo, _ = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=_HOP)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=_HOP)
    ac = librosa.autocorrelate(env - env.mean())
    ac = ac / ac[0] if ac[0] > 0 else ac
    fps = sr / _HOP
    janela = ac[int(0.25 * fps): int(2.0 * fps) + 1]
    clareza_pulso = float(janela.max()) if janela.size else float("nan")

    # timbre
    centroide = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=_HOP)[0]
    planura = librosa.feature.spectral_flatness(y=y, hop_length=_HOP)[0]
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=_HOP)[0]

    # harmonia
    y_harm, y_perc = librosa.effects.hpss(y)
    croma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=_HOP).mean(axis=1)
    modo, clareza_tonal = _modo_e_clareza(croma)
    p = croma / croma.sum() if croma.sum() > 0 else np.full(12, np.nan)
    entropia = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    e_h, e_p = float((y_harm ** 2).sum()), float((y_perc ** 2).sum())
    fracao_harm = e_h / (e_h + e_p) if e_h + e_p > 0 else float("nan")

    valores = {
        "aud_rms_db_media": rms_db.mean(),
        "aud_rms_db_desvio": rms_db.std(),
        "aud_gama_dinamica_db": np.percentile(rms_db, 95) - np.percentile(rms_db, 5),
        "aud_tempo_bpm": float(np.atleast_1d(tempo)[0]),
        "aud_taxa_onsets": len(onsets) / (y.size / sr),
        "aud_clareza_pulso": clareza_pulso,
        "aud_centroide_media": centroide.mean(),
        "aud_centroide_desvio": centroide.std(),
        "aud_planura_media": planura.mean(),
        "aud_zcr_media": zcr.mean(),
        "aud_modo_maior_menor": modo,
        "aud_clareza_tonal": clareza_tonal,
        "aud_entropia_croma": entropia,
        "aud_fracao_harmonica": fracao_harm,
    }
    return np.array([float(valores[n]) for n in NOMES_10_1])


def audio_engineered(audio_path=None) -> dict:
    """10.1: as colunas desenhadas de uma música (nan em todas se não houver áudio legível)."""
    if audio_path is None or not Path(audio_path).is_file():
        return _nan_row()
    try:
        from cache import cached_vector
        vetor = cached_vector(audio_path, _calcular, _VERSAO)
    except Exception:  # ficheiro corrompido ou ilegível: o contrato manda nan, não um erro
        return _nan_row()
    if vetor.shape != (len(NOMES_10_1),):
        return _nan_row()
    return {nome: (float(v) if math.isfinite(v) else float("nan")) for nome, v in zip(NOMES_10_1, vetor)}


# =====================================================================================
# 10.2 - EMBEDDING PRÉ-TREINADO: PANNs CNN14 (ecac_extractors.AudioEmbedder)
# =====================================================================================
# O áudio é descodificado em mono a 32 kHz, cortado em janelas de 10 s, e cada janela passa
# pela CNN14 congelada; fica a média das 2048 ativações da penúltima camada (fc1). Nada é
# treinado nas nossas músicas, por isso o vetor do teste pode ser calculado com os outros (10.6).
# O nome da cache leva o checkpoint: se o modelo mudar, os vetores antigos não são reaproveitados.
CNN14_DIM = 2048
_CNN14_CACHE = "panns_cnn14_mAP0.431_mean_v1"
NOMES_CNN14 = [f"aud_cnn14_{i:04d}" for i in range(CNN14_DIM)]
_CNN14 = None


def _cnn14():
    """O modelo é carregado UMA vez, e só quando há um áudio que ainda não está na cache."""
    global _CNN14
    if _CNN14 is None:
        from ecac_extractors import AudioEmbedder
        _CNN14 = AudioEmbedder()
    return _CNN14


def audio_embedding(audio_path=None) -> dict:
    """10.2: as 2048 colunas da CNN14 (nan em todas se não houver áudio legível)."""
    if audio_path is None or not Path(audio_path).is_file():
        return {nome: float("nan") for nome in NOMES_CNN14}
    from cache import cached_vector
    try:
        vetor = cached_vector(audio_path, lambda p: _cnn14()(p), _CNN14_CACHE)
    except (OSError, ValueError, RuntimeError):  # ficheiro ilegível; um erro de instalação não é apanhado
        return {nome: float("nan") for nome in NOMES_CNN14}
    if vetor.shape != (CNN14_DIM,):
        return {nome: float("nan") for nome in NOMES_CNN14}
    return dict(zip(NOMES_CNN14, vetor.astype(float).tolist()))


def audio_features(audio_path=None) -> dict:
    """É esta que o student_pipeline.py chama: 10.1 (desenhadas) + 10.2 (CNN14)."""
    return {**audio_engineered(audio_path), **audio_embedding(audio_path)}
