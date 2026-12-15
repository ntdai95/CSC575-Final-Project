import ast
import io
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PROCESSED = PROJECT / "data" / "processed"
NOTEBOOK = PROJECT / "Objective_3_Tan_Dai_Ngo.ipynb"
WANTED = ["marker_pattern", "clean_lines", "flatten"]
SEED = 42

LEARNERS = ["naive Bayes", "logistic regression", "linear SVM"]
SPLITS = {"random": "random_split", "artist": "artist_split"}
HEADING = "chance it fits, 0 to 1"
# The SVM reports how far a song sits from its boundary, not a chance. Platt
# scaling fits a sigmoid to those distances on the validation part, which turns
# them into chances without disturbing the order they came in.
CALIBRATED = "linear SVM"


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


def cache_for(learner, split):
    stem = learner.replace(" ", "_") + "_" + split
    return HERE / ("model_" + stem + ".joblib")


def weights(learner, X, y):
    # All three are linear, so each one reduces to a weight per term plus an
    # intercept, which is all the demo has to carry.
    if learner == "naive Bayes":
        model = MultinomialNB()
        model.fit(X, y)
        coefficient = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        intercept = model.class_log_prior_[1] - model.class_log_prior_[0]
        return coefficient, intercept

    if learner == "logistic regression":
        model = LogisticRegression(max_iter=2000, random_state=SEED)
    else:
        model = LinearSVC(max_iter=2000, random_state=SEED)
    model.fit(X, y)
    return model.coef_[0], model.intercept_[0]


def read_part(lyrics_dir, track_ids, rows):
    documents = []
    for row in rows:
        raw = (lyrics_dir / (track_ids[row] + ".txt")).read_text(
            encoding="utf-8", errors="replace")
        documents.append(flatten(raw))

    return documents


def labels(lookup, track_ids, rows, vocabulary):
    place = {}
    for i in range(len(vocabulary)):
        place[vocabulary[i]] = i

    target = np.zeros((len(rows), len(vocabulary)), dtype=np.int8)
    for i in range(len(rows)):
        value = lookup.get(track_ids[rows[i]])
        if isinstance(value, str) and value != "":
            for tag in value.split(","):
                if tag in place:
                    target[i, place[tag]] = 1

    return target


def platt(distances, truth):
    # One sigmoid over the raw distances, so the order is left alone.
    if len(set(truth.tolist())) < 2:
        return 1.0, 0.0

    fitted = LogisticRegression()
    fitted.fit(distances.reshape(-1, 1), truth)
    return float(fitted.coef_[0][0]), float(fitted.intercept_[0])


def build(split):
    lyrics_dir = PROJECT / "music4all-en" / "lyrics"
    if not lyrics_dir.exists():
        raise FileNotFoundError("Could not find music4all-en/lyrics. "
                                "Unzip the subset to the repo root.")

    splits = pd.read_csv(PROCESSED / "splits.csv", dtype={"id": str})
    tags_frame = pd.read_csv(PROCESSED / "tags_normalised.csv", dtype={"id": str})
    vocabulary = list(pd.read_csv(PROCESSED / "shared_vocabulary_50.csv")["tag"])
    winning = pd.read_csv(PROCESSED / "tfidf_vs_bow.csv").set_index("split")
    settings = winning.loc[split]

    track_ids = list(splits["id"])
    column = splits[SPLITS[split]]
    train_rows = np.flatnonzero(column == "train")
    valid_rows = np.flatnonzero(column == "valid")
    lookup = dict(zip(tags_frame["id"], tags_frame["tags"]))
    target = labels(lookup, track_ids, train_rows, vocabulary)
    held = labels(lookup, track_ids, valid_rows, vocabulary)

    vectoriser = TfidfVectorizer(
        ngram_range=tuple(int(part) for part
                          in settings["best_ngram_range"].strip("()").split(",")),
        min_df=int(settings["best_min_df"]),
        max_df=float(settings["best_max_df"]),
    )
    X_train = vectoriser.fit_transform(
        read_part(lyrics_dir, track_ids, train_rows))
    X_valid = vectoriser.transform(
        read_part(lyrics_dir, track_ids, valid_rows))

    made = {}
    for learner in LEARNERS:
        # Only the weights, as float32, to hold each cache near ten megabytes.
        coefficients = np.zeros((len(vocabulary), X_train.shape[1]),
                                dtype=np.float32)
        intercepts = np.zeros(len(vocabulary), dtype=np.float32)
        sigmoids = np.zeros((len(vocabulary), 2), dtype=np.float32)
        for j in range(len(vocabulary)):
            coefficient, intercept = weights(learner, X_train, target[:, j])
            coefficients[j] = coefficient
            intercepts[j] = intercept
            if learner == CALIBRATED:
                reached = np.asarray(X_valid @ coefficient).ravel() + intercept
                sigmoids[j] = platt(reached, held[:, j])
            else:
                sigmoids[j] = (1.0, 0.0)

        bundle = {
            "vectoriser": vectoriser,
            "coefficients": coefficients,
            "intercepts": intercepts,
            "sigmoids": sigmoids,
            "tags": vocabulary,
            "terms": X_train.shape[1],
            "songs": len(train_rows),
            "learner": learner,
            "split": split,
            "calibrated": learner == CALIBRATED,
        }
        joblib.dump(bundle, cache_for(learner, split), compress=3)
        made[learner] = bundle

    return made


def ready(learner, split):
    return cache_for(learner, split).exists()


def load(learner="logistic regression", split="random"):
    path = cache_for(learner, split)
    if not path.exists():
        # Fitting 150 models takes minutes, so never do it behind the demo.
        raise FileNotFoundError(f"{path.name} is missing. Run python tagger.py "
                                f"to train the six caches first.")

    return joblib.load(path)


def rank(bundle, text, limit=5):
    document = flatten(text)
    if document == "":
        return []

    matrix = bundle["vectoriser"].transform([document])
    totals = matrix @ bundle["coefficients"].T + bundle["intercepts"]
    totals = np.asarray(totals).ravel()
    slope = bundle["sigmoids"][:, 0]
    offset = bundle["sigmoids"][:, 1]
    chances = 1.0 / (1.0 + np.exp(-(slope * totals + offset)))

    order = np.argsort(chances)[::-1][:limit]
    found = []
    for index in order:
        found.append((bundle["tags"][index], float(chances[index])))

    return found


def top_terms(bundle, tag, limit=10):
    row = bundle["coefficients"][bundle["tags"].index(tag)]
    order = np.argsort(row)[::-1][:limit]
    names = bundle.get("features")
    if names is None:
        names = bundle["vectoriser"].get_feature_names_out()

    return pd.DataFrame({
        "rank": range(1, len(order) + 1),
        "term": [names[i] for i in order],
        "weight": [round(float(row[i]), 3) for i in order],
    })


if __name__ == "__main__":
    for split in SPLITS:
        build(split)
        for learner in LEARNERS:
            path = cache_for(learner, split)
            print(f"{learner} / {split}: {path.name} "
                  f"({path.stat().st_size / 1e6:.1f} MB)")
