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

import hashlib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
K = 5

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
_CACHE_DIR = _HERE / "cache"

_YEAR = re.compile(r"\d{4}")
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


# === STUDENT: extend this function. The body below is a working prototype:
# it uses Duration and Year only. metadata also holds the other columns of
# metadata.csv, except Quadrant. Keep the columns you consider relevant.
# A number you cannot compute is float("nan"). A text column for an encoder
# in the pipeline is "" when the cell is blank, never NaN.
# Return the same keys for every song.
def metadata_features(metadata: dict | None) -> dict:
    """Prototype: duration and year, plus an indicator when each one is missing."""
    metadata = metadata or {}
    
    duration = _duration(metadata.get("Duration"))
    year = _year(metadata.get("Year"))
    return {
        "duration_sec": duration,
        "year": year,
        "duration_missing": float(np.isnan(duration)),
        "year_missing": float(np.isnan(year)),
    }


def cached_vector(path, compute, cache_name: str) -> np.ndarray:
    """Vector for this file. Computed once per ``cache_name`` and file contents.

    ``compute(path)`` returns a one-dimensional array. ``cache_name`` is the
    model name and version: change it when the model changes, or an old vector
    is reused. The same bytes, from the dataset or from an upload, share one entry.
    """
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(cache_name.encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    folder = _CACHE_DIR / _cache_folder(cache_name)
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / f"{digest.hexdigest()}.npy"
    if stored.is_file():
        return np.load(stored)
    vector = np.asarray(compute(path), dtype=float).reshape(-1)
    np.save(stored, vector)
    return vector


def _cache_folder(cache_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in cache_name.strip())
    return cleaned or "embedding"


# === STUDENT: fill in this function to extract features from the audio file.
# Return {} to leave audio unused.
def audio_features(audio_path=None) -> dict:
    """No audio columns yet. Return {} to leave audio unused.

    Return the same keys for every song. Use ``float("nan")`` when ``audio_path``
    is None or the file cannot be read.
    """
    del audio_path
    return {}


# === STUDENT: fill in this function to extract features from the lyrics file.
# Return {} to leave lyrics unused.
def lyric_features(lyrics_path=None) -> dict:
    """No lyric columns yet. Return {} to leave lyrics unused.

    Return the same keys for every song. Use ``float("nan")`` for a missing
    number. Use ``""`` for missing text that an encoder in the pipeline will read.
    """
    del lyrics_path
    return {}


# === STUDENT: fill in this function to extract features from the cover image.
# Return {} to leave the cover unused.
def cover_features(cover_path=None) -> dict:
    """No cover columns yet. Return {} to leave the cover unused.

    Return the same keys for every song. Use ``float("nan")`` when ``cover_path``
    is None or the file cannot be read.
    """
    del cover_path
    return {}


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """One song, in the order the feature functions are written.

    The body may change. The arguments stay as they are.
    A feature name may appear in only one function.
    """
    parts = [
        metadata_features(metadata),
        audio_features(audio_path),
        lyric_features(lyrics_path),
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
    """Median imputation, then k nearest neighbours. Both are fit in ``train``."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("knn", KNeighborsClassifier(n_neighbors=K)),
        ]
    )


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


def _duration(value) -> float:
    if value is None:
        return np.nan
    text = str(value).strip()
    if text == "":
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _year(value) -> float:
    if value is None:
        return np.nan
    text = str(value).strip()
    match = _YEAR.search(text)
    if match is None:
        return np.nan
    return float(match.group(0))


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
