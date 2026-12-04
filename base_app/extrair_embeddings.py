"""Extração dos embeddings pré-treinados para a cache (dono: André, secção 10.2).

Corre UMA vez, num só PC, e deixa os vetores em base_app/cache/ (que vai para o git). Depois,
os notebooks, o `python student_pipeline.py` e a app só leem a cache: não voltam a correr os modelos.

    cd base_app
    python extrair_embeddings.py                 # tudo: capas, letras (se já houver), áudio
    python extrair_embeddings.py audio           # só um domínio (audio, capas, letras)
    python extrair_embeddings.py audio --limite 20   # experimentar com 20 músicas
    python extrair_embeddings.py --restauradas   # 13: as 893 músicas que a subamostragem tirou (teto)

Pode ser interrompido (Ctrl+C) e voltado a correr: o que já está na cache é saltado.
Faz-se para TODAS as músicas do metadata.csv, teste incluído: os modelos estão congelados e cada
música é processada sozinha, por isso nada é ajustado no teste (10.6). É o que a app também faz.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

import feat_audio
import feat_cover
import feat_lyrics
from student_pipeline import AUDIO_DIR, COVERS_DIR, LYRICS_DIR, METADATA_CSV, _find_media

_SAIDA = Path(__file__).resolve().parent / "cache" / "modelos_usados.json"


def _musicas(restauradas: bool = False) -> pd.DataFrame:
    """As músicas do metadata.csv; com restauradas=True, as 893 que a subamostragem tirou (código F
    da truth/), lidas do merge_original. Só servem o teto da 13, que as junta ao treino."""
    if restauradas:
        base = METADATA_CSV.parents[1]                       # build/MERGE_ECAC
        f = pd.read_csv(base / "truth" / "truth_rows.csv", dtype=str)
        ids = set(f.loc[f["defect_code"] == "F", "song_id"])
        m = pd.read_csv(base / "merge_original" / "metadata.csv", dtype=str, keep_default_na=False)
        m = m[m["Audio_Song"].isin(ids)]
    else:
        m = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    return m.drop_duplicates("Audio_Song")[["Audio_Song", "Lyric_Song"]].reset_index(drop=True)


def _tarefas(dominio: str, musicas: pd.DataFrame):
    """(id, caminho, função) de cada ficheiro a extrair neste domínio."""
    if dominio == "audio":
        def f(p):
            feat_audio.audio_engineered(p)               # as 14 desenhadas também ficam em cache
            return feat_audio.audio_embedding(p)
        return [(s, _find_media(AUDIO_DIR, s, ".mp3"), f) for s in musicas["Audio_Song"]]
    if dominio == "capas":
        return [(s, _find_media(COVERS_DIR, s, ".jpg"), feat_cover.cover_embedding) for s in musicas["Audio_Song"]]
    if dominio == "letras":
        f = getattr(feat_lyrics, "lyric_embedding", None)
        if f is None:
            print("letras: o feat_lyrics.py ainda não tem lyric_embedding(); salto as letras.")
            return []
        return [(s, _find_media(LYRICS_DIR, s, ".txt"), f) for s in musicas["Lyric_Song"]]
    raise SystemExit(f"domínio desconhecido: {dominio} (usar audio, capas ou letras)")


def _extrair(dominio: str, limite: int | None, restauradas: bool = False) -> dict:
    tarefas = [t for t in _tarefas(dominio, _musicas(restauradas)) if t[1] is not None]
    if limite:
        tarefas = tarefas[:limite]
    print(f"\n== {dominio}: {len(tarefas)} ficheiros", flush=True)
    falhas, inicio = [], time.time()
    for i, (song, caminho, funcao) in enumerate(tarefas, 1):
        try:
            linha = funcao(caminho)
            if all(v != v for v in linha.values()):      # tudo nan: o ficheiro não se leu
                falhas.append(song)
        except KeyboardInterrupt:
            raise
        except Exception as erro:                         # um ficheiro mau não pára a noite toda
            falhas.append(song)
            print(f"   falhou {song}: {erro!r}", flush=True)
            if len(falhas) == 1:
                traceback.print_exc()
        if i % 25 == 0 or i == len(tarefas):
            dt = time.time() - inicio
            falta = dt / i * (len(tarefas) - i)
            print(f"   {i}/{len(tarefas)}  {dt / 60:.1f} min  (faltam ~{falta / 60:.0f} min)", flush=True)
    return {"ficheiros": len(tarefas), "falhas": falhas, "minutos": round((time.time() - inicio) / 60, 1)}


def _cartoes() -> dict:
    """Modelo, versão e fonte de cada extrator (10.2 pede-os; servem para a 10.3 e a 10.4)."""
    out = {}
    if feat_audio._CNN14 is not None:
        out["audio"] = feat_audio._CNN14.card()
    if feat_cover._RESNET is not None:
        out["capas"] = feat_cover._RESNET.card()
    modelo_letras = getattr(feat_lyrics, "_MINILM", None)
    if modelo_letras is not None:
        out["letras"] = modelo_letras.card()
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    limite = None
    if "--limite" in args:
        k = args.index("--limite")
        limite = int(args[k + 1])
        del args[k:k + 2]
    restauradas = "--restauradas" in args               # 13: as músicas tiradas pela subamostragem
    if restauradas:
        args.remove("--restauradas")
    dominios = args or ["capas", "letras", "audio"]    # o áudio é o mais lento: fica para o fim
    resumo = {d: _extrair(d, limite, restauradas) for d in dominios}
    if restauradas:                                     # o custo da 1.ª extração é o das músicas do dataset
        resumo = {}
    anterior = json.loads(_SAIDA.read_text(encoding="utf-8")) if _SAIDA.is_file() else {}
    anterior.setdefault("modelos", {}).update(_cartoes())
    # só a execução que calculou mesmo os vetores mede o custo: uma corrida que só leu a cache não o substitui
    custo = anterior.setdefault("primeira_extracao", {})
    for d, r in resumo.items():
        if r["ficheiros"] and (d not in custo or r["minutos"] > custo[d].get("minutos", 0)):
            custo[d] = r
    _SAIDA.parent.mkdir(parents=True, exist_ok=True)
    _SAIDA.write_text(json.dumps(anterior, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("\nresumo:", json.dumps(resumo, ensure_ascii=False))
    print(f"gravado {_SAIDA}")
