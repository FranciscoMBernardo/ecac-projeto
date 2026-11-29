"""4.5 Media: verificações das capas e do áudio (André).

Interface combinada com o grupo (Kiko chama-a na 4.6):

    verificar_media(df) -> pd.DataFrame     # uma coluna True/False por problema, mesmo índice que df

Nada aqui é aprendido dos dados: cada verificação é uma regra fixa (ex.: "o excerto tem menos de
29 s"), por isso pode correr igual no treino e no teste sem fuga de informação. As decisões
(remover, ignorar, só registar) ficam para a 4.6.

Dependências: Pillow, mutagen, soundfile (lê mp3 a partir do libsndfile 1.1).
Os inventários demoram ~2 min na primeira vez (o áudio é descodificado) e ficam guardados em
cache_media/; apagar essa pasta obriga a recalcular.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from utils import MEDIA, ROOT

CACHE = ROOT / "cache_media"

# ---------------------------------------------------------------- limiares (regras fixas)
DURACAO_MIN = 29.0          # s: um excerto de "30 s" com menos de 29 s está cortado
SILENCIO_DB = -50.0         # dB: janela de 50 ms abaixo disto conta como silêncio
FRAC_SILENCIO_MAX = 0.5     # excerto com mais de metade das janelas em silêncio
RMS_MIN_DB = -40.0          # excerto inteiro quase inaudível
CAPA_LADO_MIN = 300         # px: capa demasiado pequena para características de textura
CAPA_DESVIO_QUADRADA = 0.05 # capa cujos lados diferem mais de 5%
SEMELHANCA_MIN = 0.9        # manifest: artista ou título encontrados diferem do pedido


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# =====================================================================
# Inventários: uma linha por ficheiro
# =====================================================================
def inventario_capas(recalcular=False):
    """Uma linha por capa: dimensões, tamanho, hash exato (md5) e hash perceptual (aHash 8x8).

    O md5 apanha a mesma imagem byte a byte; o aHash apanha a mesma imagem guardada noutra
    resolução ou compressão (a imagem é reduzida a 8x8 cinzento e cada pixel vira 1 se está
    acima da média).
    """
    f = CACHE / "capas.csv"
    if f.exists() and not recalcular:
        return pd.read_csv(f, dtype={"ahash": str})
    from PIL import Image
    linhas = []
    for p in sorted((MEDIA / "album_covers").rglob("*.jpg")):
        with Image.open(p) as im:
            w, h = im.size
            cinza = np.asarray(im.convert("L").resize((8, 8)))
        ahash = "".join("1" if b else "0" for b in (cinza > cinza.mean()).ravel())
        linhas.append(dict(song=p.stem, pasta=p.parent.name, largura=w, altura=h,
                           bytes=p.stat().st_size, md5=_md5(p), ahash=ahash))
    capas = pd.DataFrame(linhas)
    CACHE.mkdir(exist_ok=True)
    capas.to_csv(f, index=False)
    return capas


def _sinal(p):
    """Descodifica o mp3 e mede a energia em janelas de 50 ms."""
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)                              # mistura os canais
    janela = int(0.05 * sr)
    n = len(x) // janela
    rms_janelas = np.sqrt((x[: n * janela].reshape(n, janela) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms_janelas)
    return dict(rms_db=float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)),
                pico=float(np.abs(x).max()),
                frac_silencio=float((db < SILENCIO_DB).mean()),
                duracao_descodificada=len(x) / sr)


def inventario_audio(recalcular=False):
    """Uma linha por mp3: duração, taxa de amostragem, canais, bitrate, md5 e medidas do sinal."""
    f = CACHE / "audio.csv"
    if f.exists() and not recalcular:
        return pd.read_csv(f)
    from mutagen.mp3 import MP3
    linhas = []
    for p in sorted((MEDIA / "audio").rglob("*.mp3")):
        info = MP3(p).info
        linha = dict(song=p.stem, pasta=p.parent.name, duracao=info.length,
                     taxa_amostragem=info.sample_rate, canais=info.channels,
                     kbps=info.bitrate / 1000, bytes=p.stat().st_size, md5=_md5(p))
        linha.update(_sinal(p))
        linhas.append(linha)
    audio = pd.DataFrame(linhas)
    CACHE.mkdir(exist_ok=True)
    audio.to_csv(f, index=False)
    return audio


def manifesto_capas():
    """album_covers/manifest.csv, uma linha por música (a última tentativa de procura)."""
    m = pd.read_csv(MEDIA / "album_covers" / "manifest.csv")
    return m.drop_duplicates("song", keep="last").set_index("song")


# =====================================================================
# Interface para a 4.6
# =====================================================================
def verificar_media(df):
    """Uma coluna True/False por problema, para cada linha de df (mesmo índice).

    As repetições comparam com TODOS os ficheiros do pacote (não só com df), para que a
    mesma capa no treino e no teste seja vista dos dois lados. A pasta do ficheiro é usada
    só para saber se duas músicas com a mesma capa são de quadrantes diferentes: é um
    diagnóstico, nunca uma característica.
    """
    capas = inventario_capas().set_index("song")
    audio = inventario_audio().set_index("song")
    man = manifesto_capas()
    letras = {p.stem for p in (MEDIA / "lyrics").rglob("*.txt")}

    ids = df["Audio_Song"].astype(str)
    c = capas.reindex(ids)                              # NaN = música sem capa
    a = audio.reindex(ids)
    m = man.reindex(ids)

    # quantas músicas partilham cada md5 e de quantos quadrantes são
    n_md5 = capas.groupby("md5").size()
    q_md5 = capas.groupby("md5")["pasta"].nunique()
    n_ahash = capas.groupby("ahash").size()
    n_md5_audio = audio.groupby("md5").size()

    r = pd.DataFrame(index=df.index)
    # ---- áudio
    r["sem_audio"] = a["duracao"].isna().values
    r["audio_curto"] = (a["duracao"] < DURACAO_MIN).values
    r["audio_mono"] = (a["canais"] == 1).values
    r["audio_silencioso"] = ((a["frac_silencio"] > FRAC_SILENCIO_MAX) | (a["rms_db"] < RMS_MIN_DB)).values
    r["audio_repetido"] = (a["md5"].map(n_md5_audio) > 1).values
    # ---- letra
    r["sem_letra"] = (~df["Lyric_Song"].astype(str).isin(letras)).values
    # ---- capa
    r["sem_capa"] = c["md5"].isna().values
    r["capa_repetida"] = (c["md5"].map(n_md5) > 1).values
    r["capa_repetida_outro_quadrante"] = (c["md5"].map(q_md5) > 1).values
    r["capa_quase_repetida"] = ((c["ahash"].map(n_ahash) > 1) & ~(c["md5"].map(n_md5) > 1)).values
    r["capa_pequena"] = (np.minimum(c["largura"], c["altura"]) < CAPA_LADO_MIN).values
    lados = np.maximum(c["largura"], c["altura"])
    r["capa_nao_quadrada"] = ((c["largura"] - c["altura"]).abs() / lados > CAPA_DESVIO_QUADRADA).values
    r["capa_duvidosa"] = (c["md5"].notna() & ((m["artist_sim"] < SEMELHANCA_MIN)
                                             | (m["title_sim"] < SEMELHANCA_MIN))).values
    return r.fillna(False).astype(bool)
