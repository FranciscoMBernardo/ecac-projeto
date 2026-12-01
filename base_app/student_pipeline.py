"""Skeleton the page calls, and the file for students to extend.

Search this file for ``STUDENT:``. Those are the main functions to extend or fill in.
The bodies of ``feature_row``, ``train`` and ``predict`` may change if the model
needs it. Their arguments stay as they are: the page calls ``predict`` with
this signature, and ``python student_pipeline.py`` calls ``train`` with none. 

predict(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict

metadata
    One row of metadata.csv, as raw strings. A blank cell is absent.
    Quadrant is the label and is not included.
    The baseline is a prototype and uses only Duration and Year.
    Artist, Title and the other columns are in the dict and ignored.
    Extend ``metadata_features`` and turn the columns you consider
    relevant into numbers.

audio_path, lyrics_path, cover_path
    Paths supplied by the page, or by ``train`` from the dataset, or None
    when that file is missing. A feature function must return the same keys
    for every song. A missing number is ``float("nan")``. A missing text
    value, for an encoder inside the pipeline, is ``""``.

The return value has ``quadrant`` and ``probabilities`` for Q1, Q2, Q3 and
Q4. The page rounds each probability to two decimals.

``train`` fits the pipeline and writes ``model.joblib``. ``predict`` loads
that file and does not fit. Run ``python student_pipeline.py`` again after
changing a feature function or the model, so the stored columns match.

Training reads only the tables and media folders under ``app_project/dataset``.
It does not read ``truth/``, ``merge_original/`` or ``av_values.csv``.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
K = 5

# 4.1.6: músicas do treino que saem por serem a mesma canção ou gravação que outra (ver limpeza.py)
REMOVER_TREINO_4_1 = frozenset({
    "MT0003503243", "MT0007132421", "MT0002294387", "MT0001284282", "MT0011957429",
    "MT0001134958", "MT0005540907", "MT0011847514", "MT0006421356", "A114-120",
})

# Cada domínio tem o seu ficheiro e o seu dono (ver README): só se mexe no seu.
#   feat_meta.py   -> metadata_features  (Zé)
#   feat_audio.py  -> audio_features     (André)
#   feat_lyrics.py -> lyric_features     (Zé)
#   feat_cover.py  -> cover_features     (Zé: desenhadas, André: embedding)
from cache import cached_vector  # noqa: E402,F401  (um vetor por ficheiro, guardado em cache/)
from feat_meta import TAG_COLUMN, make_tag_vectorizer, metadata_features  # noqa: E402
from passos_pipeline import LimparNumericasMeta  # noqa: E402
from feat_audio import audio_features  # noqa: E402
from feat_lyrics import lyric_embedding, lyric_features  # noqa: E402
from feat_cover import cover_features  # noqa: E402

_HERE = Path(__file__).resolve().parent
_DATASET = _HERE.parent / "dataset"
_TABLES = _DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
_MEDIA = _DATASET / "dataset"
METADATA_CSV = _TABLES / "metadata.csv"
TEST_CSV = _TABLES / "test_songs.csv"
AUDIO_DIR = _MEDIA / "audio"
LYRICS_DIR = _MEDIA / "lyrics"
COVERS_DIR = _MEDIA / "album_covers"
MODEL_PATH = _HERE / "model.joblib"

_EXPECTED_TREE = """\
app_project/
  base_app/
  dataset/
    build/MERGE_ECAC/merge_ecac/metadata.csv
    build/MERGE_ECAC/merge_ecac/test_songs.csv
    dataset/audio/
    dataset/lyrics/
    dataset/album_covers/
"""


def _require_dataset(metadata_csv: Path, test_csv: Path) -> None:
    """Stop with the expected tree when a folder the app needs was moved."""
    required = [metadata_csv, test_csv, AUDIO_DIR, LYRICS_DIR, COVERS_DIR]
    missing = [path for path in required if not path.exists()]
    if not missing:
        return
    lines = "\n".join(f"  {path}" for path in missing)
    raise FileNotFoundError(
        "The dataset is not where this app expects it.\n"
        f"Missing:\n{lines}\n"
        "Keep this layout, with dataset next to base_app:\n"
        f"{_EXPECTED_TREE}"
    )


def _find_media(folder: Path, song_id, suffix: str) -> Path | None:
    """File for this song id under Q1, Q2, Q3 or Q4, or None when there is none."""
    song_id = "" if song_id is None else str(song_id).strip()
    if song_id == "":
        return None
    for quadrant in QUADRANTS:
        path = folder / quadrant / f"{song_id}{suffix}"
        if path.is_file():
            return path
    return None


def _letras(lyrics_path) -> dict:
    """lyric_features (Zé) + o embedding MiniLM (André, 10.2), se a lyric_features ainda não o trouxer."""
    letras = lyric_features(lyrics_path)
    if not any(nome.startswith("lyr_minilm_") for nome in letras):
        letras = {**letras, **lyric_embedding(lyrics_path)}
    return letras


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """One song, in the order the feature functions are written.

    The body may change. The arguments stay as they are.
    A feature name may appear in only one function.
    """
    parts = [
        metadata_features(metadata),
        audio_features(audio_path),
        _letras(lyrics_path),
        cover_features(cover_path),
    ]
    row = {}
    for part in parts:
        if not isinstance(part, dict):
            raise TypeError("Each feature function must return a dict of named values.")
        overlap = set(row) & set(part)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(f"Feature name used twice: {names}. Use each name in one function.")
        row.update(part)
    return row


# === STUDENT: replace this prototype with your own model pipeline.
# Keep a scikit-learn estimator with predict and predict_proba.
def make_pipeline() -> Pipeline:
    """Pipeline-base (Kiko). Tudo o que aprende com os dados está aqui dentro, ajustado só no treino.

    - tags (10.5, Zé): o texto meta_tags passa pelo CountVectorizer binário (vocabulário do treino);
    - numéricas (todas as outras colunas): limpeza da 4.3/4.4 (decisão da 9) -> mediana -> escala;
    - kNN com k = 5 por agora: o k, a distância e a representação final saem das secções 12 e 14.
    """
    colunas = ColumnTransformer(
        [
            ("tags", make_tag_vectorizer(), TAG_COLUMN),        # string, não lista: o vectorizer quer 1D
            ("numericas", Pipeline([
                ("limpar", LimparNumericasMeta()),
                ("mediana", SimpleImputer(strategy="median")),
                ("escalar", StandardScaler()),
            ]), make_column_selector(dtype_include=np.number)),
        ],
        sparse_threshold=0,                                     # tudo denso: o kNN e o scaler juntam-se melhor
    )
    return Pipeline([("colunas", colunas), ("knn", KNeighborsClassifier(n_neighbors=K))])


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """Fit on songs outside the test partition and store the pipeline.

    The body may change. The arguments stay as they are.
    Media paths come from the dataset folders.
    A missing cover is None. The quadrant label is the target, not a feature.
    """
    metadata_csv = Path(metadata_csv or METADATA_CSV)
    test_csv = Path(test_csv or TEST_CSV)
    model_path = Path(model_path or MODEL_PATH)
    _require_dataset(metadata_csv, test_csv)
    songs = pd.read_csv(metadata_csv, dtype=str, keep_default_na=False, encoding="utf-8")
    held_out = set(pd.read_csv(test_csv, dtype=str, keep_default_na=False)["Audio_Song"])
    songs = songs.loc[~songs["Audio_Song"].isin(held_out)]
    songs = songs.loc[songs["Quadrant"].str.strip() != ""]
    # 4.1: cópias exatas e as 10 músicas da tabela 4.1.6 (as mesmas do limpeza.REMOVER_TREINO)
    songs = songs.drop_duplicates()
    songs = songs.loc[~songs["Audio_Song"].isin(REMOVER_TREINO_4_1)]
    if songs.empty:
        raise ValueError("No training songs left after holding out the test partition.")
    rows = []
    for rec in songs.to_dict(orient="records"):
        rows.append(
            feature_row(
                _song_metadata(rec),
                audio_path=_find_media(AUDIO_DIR, rec.get("Audio_Song", ""), ".mp3"),
                lyrics_path=_find_media(LYRICS_DIR, rec.get("Lyric_Song", ""), ".txt"),
                cover_path=_find_media(COVERS_DIR, rec.get("Audio_Song", ""), ".jpg"),
            )
        )
    _require_same_keys(rows)
    columns = _column_order(rows)
    frame = pd.DataFrame([{name: row.get(name, np.nan) for name in columns} for row in rows])
    pipeline = make_pipeline()
    pipeline.fit(frame, songs["Quadrant"].to_numpy())
    joblib.dump({"pipeline": pipeline, "columns": columns}, model_path)
    return model_path


def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None, model_path=None) -> dict:
    """Load the stored pipeline and score one song. Does not fit.

    The body may change. The arguments stay as they are: the page calls
    this function with metadata and the three paths.
    """
    model_path = Path(model_path or MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No stored model at {model_path}. Run python student_pipeline.py first."
        )
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    columns = list(bundle["columns"])
    row = feature_row(metadata, audio_path, lyrics_path, cover_path)
    _require_stored_columns(row, columns)
    vector = pd.DataFrame([{name: row.get(name, np.nan) for name in columns}])
    quadrant = str(pipeline.predict(vector)[0])
    probabilities = {name: 0.0 for name in QUADRANTS}
    for name, probability in zip(pipeline.classes_, pipeline.predict_proba(vector)[0]):
        label = str(name)
        if label in probabilities:
            probabilities[label] = float(probability)
    return {"quadrant": quadrant, "probabilities": probabilities}


def _require_same_keys(rows: list[dict]) -> None:
    expected = set(rows[0])
    for index, row in enumerate(rows):
        if set(row) == expected:
            continue
        raise ValueError(
            "Feature functions must return the same keys for every song. "
            f"Row 0 has {sorted(expected)}. Row {index} has {sorted(row)}."
        )


def _require_stored_columns(row: dict, columns: list[str]) -> None:
    if set(row) == set(columns):
        return
    current = ", ".join(row) if row else "(none)"
    stored = ", ".join(columns) if columns else "(none)"
    raise ValueError(
        "Feature columns changed since the model was stored. "
        "Run `python student_pipeline.py` again so model.joblib matches the feature functions.\n"
        f"Stored: {stored}\n"
        f"Current: {current}"
    )


def _song_metadata(record: dict | None) -> dict:
    """Every metadata column except the quadrant label. A blank cell is omitted."""
    sent = {}
    for key, value in (record or {}).items():
        if str(key) == "Quadrant":
            continue
        if value is None:
            continue
        text = value if isinstance(value, str) else str(value)
        if text.strip() == "":
            continue
        sent[str(key)] = text
    return sent


def _column_order(rows: list[dict]) -> list[str]:
    columns = []
    seen = set()
    for row in rows:
        for name in row:
            if name not in seen:
                seen.add(name)
                columns.append(name)
    return columns


if __name__ == "__main__":
    # Train the imported module. A class or function defined in this file is
    # then stored as student_pipeline.X. Calling train() here would store it
    # as __main__.X, and the page could not load the file.
    import student_pipeline

    path = student_pipeline.train()
    print(f"wrote {path}")
