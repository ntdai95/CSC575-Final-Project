import ast
import io
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PROCESSED = PROJECT / "data" / "processed"
NOTEBOOK = PROJECT / "Objective_3_Tan_Dai_Ngo.ipynb"
CACHE = HERE / "model.joblib"
WANTED = ["marker_pattern", "clean_lines", "flatten"]
SEED = 42


def borrow(path, names):
    # Lifted out of the notebook, not copied, so the cleaning cannot drift.
    book = json.load(io.open(path, encoding="utf-8"))
    pieces = []
    for cell in book["cells"]:
        if cell["cell_type"] != "code":
            continue

        body = "".join(cell["source"])
        try:
            tree = ast.parse(body)
        except SyntaxError:
            continue

        for node in tree.body:
            taken = None
            if isinstance(node, ast.FunctionDef) and node.name in names:
                taken = node
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in names:
                    taken = node
            if taken is not None:
                pieces.append(ast.get_source_segment(body, taken))

    space = {}
    exec("import re\n" + "\n".join(pieces), space)
    missing = [name for name in names if name not in space]
    if missing:
        raise RuntimeError(f"{path.name} no longer defines {missing}")

    return space


space = borrow(NOTEBOOK, WANTED)
flatten = space["flatten"]


def build():
    lyrics_dir = PROJECT / "music4all-en" / "lyrics"
    if not lyrics_dir.exists():
        raise FileNotFoundError("Could not find music4all-en/lyrics. Unzip the subset to the repo root.")
    
    splits = pd.read_csv(PROCESSED / "splits.csv", dtype={"id": str})
    tags_frame = pd.read_csv(PROCESSED / "tags_normalised.csv", dtype={"id": str})
    vocabulary = list(pd.read_csv(PROCESSED / "shared_vocabulary_50.csv")["tag"])
    winning = pd.read_csv(PROCESSED / "tfidf_vs_bow.csv").set_index("split")
    settings = winning.loc["random"]

    track_ids = list(splits["id"])
    rows = np.flatnonzero(splits["random_split"] == "train")
    documents = []
    for row in rows:
        raw = (lyrics_dir / (track_ids[row] + ".txt")).read_text(
            encoding="utf-8", errors="replace")
        documents.append(flatten(raw))

    place = {}
    for i in range(len(vocabulary)):
        place[vocabulary[i]] = i

    lookup = dict(zip(tags_frame["id"], tags_frame["tags"]))
    target = np.zeros((len(rows), len(vocabulary)), dtype=np.int8)
    for i in range(len(rows)):
        value = lookup.get(track_ids[rows[i]])
        if isinstance(value, str) and value != "":
            for tag in value.split(","):
                if tag in place:
                    target[i, place[tag]] = 1

    vectoriser = TfidfVectorizer(
        ngram_range=tuple(int(part) for part
                          in settings["best_ngram_range"].strip("()").split(",")),
        min_df=int(settings["best_min_df"]),
        max_df=float(settings["best_max_df"]),
    )

    X_train = vectoriser.fit_transform(documents)
    # Only the weights, as float32, to hold the cache near ten megabytes.
    coefficients = np.zeros((len(vocabulary), X_train.shape[1]), dtype=np.float32)
    intercepts = np.zeros(len(vocabulary), dtype=np.float32)
    for j in range(len(vocabulary)):
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        model.fit(X_train, target[:, j])
        coefficients[j] = model.coef_[0]
        intercepts[j] = model.intercept_[0]

    bundle = {
        "vectoriser": vectoriser,
        "coefficients": coefficients,
        "intercepts": intercepts,
        "tags": vocabulary,
        "terms": X_train.shape[1],
        "songs": len(documents),
    }

    joblib.dump(bundle, CACHE, compress=3)
    return bundle


def load():
    if CACHE.exists():
        return joblib.load(CACHE)

    return build()


def rank(bundle, text, limit=5):
    document = flatten(text)
    if document == "":
        return []

    matrix = bundle["vectoriser"].transform([document])
    scores = matrix @ bundle["coefficients"].T + bundle["intercepts"]
    chances = 1.0 / (1.0 + np.exp(-np.asarray(scores).ravel()))
    order = np.argsort(chances)[::-1][:limit]
    found = []
    for index in order:
        found.append((bundle["tags"][index], float(chances[index])))

    return found


def thresholds():
    table = pd.read_csv(PROCESSED / "per_tag_thresholds_random.csv")
    return table.set_index("tag")


def top_terms():
    table = pd.read_csv(PROCESSED / "top_terms_random.csv")
    return table


def per_tag_scores():
    table = pd.read_csv(PROCESSED / "per_tag_n50_random.csv")
    return table.set_index("tag")


if __name__ == "__main__":
    ready = load()
    print(f"terms: {ready['terms']}, training songs: {ready['songs']}, "
          f"tags: {len(ready['tags'])}")
    print(f"cache: {CACHE} ({CACHE.stat().st_size / 1e6:.1f} MB)")
