"""Features das capas. Dois donos, uma função cada: só se mexe na sua.
  - cover_engineered -> Zé    (10.1: pelo menos 10 colunas de 3 grupos: cor, textura,
                               composição, conteúdo; prefixo cov_)
  - cover_embedding  -> André (10.2: ResNet-50 com cached_vector; prefixo cov_resnet_)

CONTRATO (igual para todos os feat_*.py):
- recebe o caminho da imagem de UMA música, ou None (nem todas as músicas têm capa);
- as MESMAS chaves para todas as músicas; capa em falta -> float("nan") em todas as chaves.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


# =====================================================================================
# Zé: cover_engineered (10.1)
# =====================================================================================
# 14 colunas de 3 grupos (cor, textura, composição). Nada é aprendido: são contas sobre os
# píxeis com parâmetros fixos. Conteúdo (caras, texto) fica de fora: precisava de um detetor
# treinado, que não está no ambiente do grupo.
#
# Pré-processamento: RGB, redimensionada para 128x128 (LANCZOS). As capas vêm quase todas a
# 600x600; 128 chega para cor e composição e torna a extração ~20x mais rápida. Cinzento =
# luminância ITU-R 601 (L de PIL). HSV de PIL, com H, S, V em [0, 1].
#
# COR
#   cov_brightness        média de V (claro vs escuro)                       eixo: valence
#   cov_dark_ratio        fração de píxeis com V < 0,2 (capa sombria)        eixo: valence (-)
#   cov_saturation        média de S (cores vivas vs desbotadas)             eixo: arousal
#   cov_saturation_std    desvio padrão de S                                 eixo: nenhum
#   cov_colourfulness     Hasler & Süsstrunk (2003): sqrt(sd_rg²+sd_yb²)
#                         + 0,3·sqrt(m_rg²+m_yb²), rg=R-G, yb=(R+G)/2-B      eixo: arousal
#   cov_warm_ratio        dos píxeis com cor (S>0,2 e V>0,2), fração com
#                         matiz quente (vermelho-amarelo: H<60° ou H>=330°)  eixo: arousal/valence
#   cov_n_colours         n.º de cores distintas depois de quantizar cada
#                         canal em 4 níveis (máx. 64): capa simples vs rica  eixo: nenhum
# TEXTURA
#   cov_edge_density      fração de píxeis com gradiente (Sobel) > 0,1       eixo: arousal
#   cov_laplacian         média de |Laplaciano| do cinzento (detalhe fino)   eixo: arousal
#   cov_grey_entropy      entropia (bits) do histograma de 64 cinzentos      eixo: nenhum
#   cov_contrast          desvio padrão do cinzento (contraste RMS)          eixo: arousal
# COMPOSIÇÃO
#   cov_symmetry_lr       1 - média |cinzento - cinzento espelhado| (1 = simétrica) eixo: nenhum
#   cov_centre_minus_border  brilho do centro (metade central) - brilho da
#                         moldura (resto): objeto iluminado ao centro        eixo: nenhum
#   cov_edge_centre_ratio fração das arestas que caem no centro: retrato/
#                         objeto central vs textura espalhada                eixo: nenhum
COVER_FEATURES = (
    "cov_brightness", "cov_dark_ratio", "cov_saturation", "cov_saturation_std",
    "cov_colourfulness", "cov_warm_ratio", "cov_n_colours",
    "cov_edge_density", "cov_laplacian", "cov_grey_entropy", "cov_contrast",
    "cov_symmetry_lr", "cov_centre_minus_border", "cov_edge_centre_ratio",
)
_COV_LADO = 128
_COV_LIMIAR_ARESTA = 0.1


def cover_engineered(cover_path=None) -> dict:
    """Zé: 14 features desenhadas da capa (prefixo cov_). Sem capa ou imagem ilegível -> NaN."""
    rgb = _cov_ler(cover_path)
    if rgb is None:
        return {nome: float("nan") for nome in COVER_FEATURES}
    return _cov_calcular(rgb)


def _cov_ler(cover_path):
    """Imagem como array float (128, 128, 3) em [0, 1], ou None."""
    if cover_path is None or not Path(cover_path).is_file():
        return None
    from PIL import Image

    try:
        with Image.open(cover_path) as im:
            im = im.convert("RGB").resize((_COV_LADO, _COV_LADO), Image.LANCZOS)
            return np.asarray(im, dtype=float) / 255.0
    except (OSError, ValueError):
        return None


def _cov_calcular(rgb: np.ndarray) -> dict:
    from PIL import Image

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).convert("HSV"), float) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cinza = 0.299 * r + 0.587 * g + 0.114 * b

    # cor
    rg, yb = r - g, (r + g) / 2 - b
    colorido = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    com_cor = (s > 0.2) & (v > 0.2)
    quente = (h < 60 / 360) | (h >= 330 / 360)
    warm = float(quente[com_cor].mean()) if com_cor.any() else 0.0
    quant = (rgb * 3.999).astype(int)
    n_cores = len(np.unique(quant[..., 0] * 16 + quant[..., 1] * 4 + quant[..., 2]))

    # textura
    gy, gx = _cov_sobel(cinza)
    grad = np.hypot(gx, gy) / 4.0                    # Sobel normalizado para [0, ~1]
    arestas = grad > _COV_LIMIAR_ARESTA
    lap = np.abs(cinza[1:-1, :-2] + cinza[1:-1, 2:] + cinza[:-2, 1:-1] + cinza[2:, 1:-1]
                 - 4 * cinza[1:-1, 1:-1])
    hist, _ = np.histogram(cinza, bins=64, range=(0, 1))
    p = hist[hist > 0] / hist.sum()

    # composição
    n = _COV_LADO
    centro = np.zeros((n, n), bool)
    centro[n // 4: 3 * n // 4, n // 4: 3 * n // 4] = True
    n_arestas = arestas.sum()

    return {
        "cov_brightness": float(v.mean()),
        "cov_dark_ratio": float((v < 0.2).mean()),
        "cov_saturation": float(s.mean()),
        "cov_saturation_std": float(s.std()),
        "cov_colourfulness": float(colorido),
        "cov_warm_ratio": warm,
        "cov_n_colours": float(n_cores),
        "cov_edge_density": float(arestas.mean()),
        "cov_laplacian": float(lap.mean()),
        "cov_grey_entropy": float(-(p * np.log2(p)).sum()),
        "cov_contrast": float(cinza.std()),
        "cov_symmetry_lr": float(1 - np.abs(cinza - cinza[:, ::-1]).mean()),
        "cov_centre_minus_border": float(cinza[centro].mean() - cinza[~centro].mean()),
        "cov_edge_centre_ratio": float(arestas[centro].sum() / n_arestas) if n_arestas else 0.0,
    }


def _cov_sobel(img: np.ndarray):
    """Gradientes de Sobel (vertical, horizontal), com as bordas replicadas."""
    p = np.pad(img, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return gy, gx


# =====================================================================================
# André: cover_embedding (10.2) - ResNet-50, pesos IMAGENET1K_V2 (ecac_extractors.CoverEmbedder)
# =====================================================================================
# A capa é convertida para RGB, redimensionada (lado menor 232), cortada ao quadrado central
# 224x224 e normalizada com as médias/desvios do ImageNet; ficam as 2048 saídas do global
# average pooling, antes da camada de classificação. Modelo congelado, nada treinado aqui.
RESNET_DIM = 2048
_RESNET_CACHE = "resnet50_IMAGENET1K_V2_pool_v1"
NOMES_RESNET = [f"cov_resnet_{i:04d}" for i in range(RESNET_DIM)]
_RESNET = None


def _resnet():
    """O modelo é carregado UMA vez, e só quando há uma capa que ainda não está na cache."""
    global _RESNET
    if _RESNET is None:
        from ecac_extractors import CoverEmbedder
        _RESNET = CoverEmbedder()
    return _RESNET


def cover_embedding(cover_path=None) -> dict:
    """André: as 2048 colunas da ResNet-50 (nan em todas se não houver capa legível)."""
    if cover_path is None or not Path(cover_path).is_file():
        return {nome: float("nan") for nome in NOMES_RESNET}
    from cache import cached_vector
    try:
        vetor = cached_vector(cover_path, lambda p: _resnet()(p), _RESNET_CACHE)
    except (OSError, ValueError, RuntimeError):  # imagem ilegível; um erro de instalação não é apanhado
        return {nome: float("nan") for nome in NOMES_RESNET}
    if vetor.shape != (RESNET_DIM,):
        return {nome: float("nan") for nome in NOMES_RESNET}
    return dict(zip(NOMES_RESNET, vetor.astype(float).tolist()))


def cover_features(cover_path=None) -> dict:
    """Junta as duas partes. É esta que o student_pipeline.py chama."""
    return {**cover_engineered(cover_path), **cover_embedding(cover_path)}
