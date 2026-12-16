"""Audio descriptor comparison (Maki).

Trains one logistic regression per tag using only the Spotify audio numbers
(no lyrics) and scores it with evaluation.py, so it can be compared with
Tan's lyrics model tag by tag.

Usage:  python audio_comparison.py path/to/id_metadata.csv
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluation import per_tag_report, save_report, ci_widening


# the six Spotify descriptors. key is a category (0-11), the rest are numbers
NUMERIC_DESCRIPTORS = ["danceability", "energy", "mode", "valence", "tempo"]
CATEGORICAL_DESCRIPTORS = ["key"]
ALL_DESCRIPTORS = NUMERIC_DESCRIPTORS + CATEGORICAL_DESCRIPTORS

THRESHOLD_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
GLOBAL_THRESHOLD = 0.15    # same single cut Tan used for the lyrics model
RANDOM_SEED = 42


def build_label_matrix(track_ids, tags_frame, tag_vocabulary):
    """0/1 matrix, one row per song and one column per tag in the vocabulary."""
    # song id -> comma separated tag string
    tag_lookup = dict(zip(tags_frame["id"], tags_frame["tags"].fillna("")))

    # tag name -> column number
    tag_to_index = {}
    for i in range(len(tag_vocabulary)):
        tag_to_index[tag_vocabulary[i]] = i

    label_matrix = np.zeros((len(track_ids), len(tag_vocabulary)), dtype=np.int8)

    for row_index in range(len(track_ids)):
        raw_tags = tag_lookup.get(track_ids[row_index], "")
        if raw_tags == "":
            continue
        for tag in raw_tags.split(","):
            if tag in tag_to_index:
                label_matrix[row_index, tag_to_index[tag]] = 1

    return label_matrix


def get_shared_vocabulary(splits_frame, tags_frame, vocab_size, processed_dir):
    """The top `vocab_size` tags, counted on the songs that are in train for BOTH
    splits (same idea as Tan). For N=50 we just read Tan's saved file."""
    if vocab_size == 50:
        shared_path = processed_dir / "shared_vocabulary_50.csv"
        if shared_path.exists():
            return pd.read_csv(shared_path)["tag"].tolist()

    in_both_train = (splits_frame["random_split"] == "train") & \
                    (splits_frame["artist_split"] == "train")
    shared_train_ids = set(splits_frame.loc[in_both_train, "id"])
    filtered_tags = tags_frame[tags_frame["id"].isin(shared_train_ids)]

    # count how many songs carry each tag
    tag_counts = {}
    for raw_tags in filtered_tags["tags"].fillna(""):
        if raw_tags == "":
            continue
        for tag in set(raw_tags.split(",")):
            if tag != "":
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

    # biggest count first, alphabetical if there is a tie
    ranked_tags = sorted(tag_counts.items(), key=lambda item: (-item[1], item[0]))
    top_tags = []
    for tag, count in ranked_tags[:vocab_size]:
        top_tags.append(tag)
    return top_tags


def build_preprocessor():
    # numbers: fill missing with the median, then standardise (mean 0, std 1)
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    # key: fill missing with the most common key, then one-hot encode it
    # (key 11 isn't "more" than key 2, so it can't be a plain number)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_DESCRIPTORS),
        ("categorical", categorical_pipeline, CATEGORICAL_DESCRIPTORS),
    ])


def tune_per_tag_thresholds(y_true, y_scores):
    """For each tag, try every cut in THRESHOLD_GRID and keep the one with the
    best f1 (on the data we pass in, which is validation)."""
    num_tags = y_true.shape[1]
    best_thresholds = np.full(num_tags, GLOBAL_THRESHOLD, dtype=float)

    for tag_index in range(num_tags):
        best_f1 = -1.0
        best_cut = GLOBAL_THRESHOLD
        truth_column = y_true[:, tag_index]
        score_column = y_scores[:, tag_index]

        for cut in THRESHOLD_GRID:
            preds = (score_column >= cut).astype(np.int8)
            true_pos = int(np.sum((preds == 1) & (truth_column == 1)))
            false_pos = int(np.sum((preds == 1) & (truth_column == 0)))
            false_neg = int(np.sum((preds == 0) & (truth_column == 1)))

            # f1 = 2tp / (2tp + fp + fn), and 0 if nothing is predicted or true
            denom = 2 * true_pos + false_pos + false_neg
            if denom > 0:
                f1 = 2 * true_pos / denom
            else:
                f1 = 0.0

            if f1 > best_f1:
                best_f1 = f1
                best_cut = cut

        best_thresholds[tag_index] = best_cut

    return best_thresholds


def main():
    if len(sys.argv) < 2:
        print("Usage: python audio_comparison.py path/to/id_metadata.csv")
        sys.exit(1)

    metadata_path = Path(sys.argv[1])
    repo_root = Path(__file__).resolve().parent
    processed_dir = repo_root / "data" / "processed"
    output_dir = repo_root / "results" / "audio"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_frame = pd.read_csv(metadata_path, sep="\t", dtype={"id": str})

    # data quality check: how many songs have all six descriptors?
    complete_count = int(metadata_frame[ALL_DESCRIPTORS].notna().all(axis=1).sum())
    zero_tempo_count = int((metadata_frame["tempo"] == 0).sum())
    print(f"Songs with all six descriptors: {complete_count} of {len(metadata_frame)}")
    print(f"Songs with tempo == 0 (treated as missing): {zero_tempo_count}")

    # Spotify uses tempo 0 when it couldn't find a tempo, so treat it as missing
    metadata_frame.loc[metadata_frame["tempo"] == 0, "tempo"] = np.nan

    splits_frame = pd.read_csv(processed_dir / "splits.csv", dtype={"id": str})
    tags_frame = pd.read_csv(processed_dir / "tags_normalised.csv", dtype={"id": str})

    # attach the audio numbers to each song in Tan's splits (same row order)
    merged_frame = splits_frame.merge(
        metadata_frame[["id"] + ALL_DESCRIPTORS],
        on="id",
        how="left",
    )

    sweep_rows = []
    bootstrap_rows = []

    for vocab_size in [20, 50, 100]:
        tag_vocabulary = get_shared_vocabulary(
            splits_frame, tags_frame, vocab_size, processed_dir
        )
        label_matrix = build_label_matrix(
            merged_frame["id"].tolist(), tags_frame, tag_vocabulary
        )

        for split_name in ["random", "artist"]:
            split_column = split_name + "_split"
            train_mask = (merged_frame[split_column] == "train").values
            valid_mask = (merged_frame[split_column] == "valid").values
            test_mask = (merged_frame[split_column] == "test").values

            # fit the preprocessing on train only, so valid/test don't leak in
            preprocessor = build_preprocessor()
            x_train = preprocessor.fit_transform(merged_frame.loc[train_mask, ALL_DESCRIPTORS])
            x_valid = preprocessor.transform(merged_frame.loc[valid_mask, ALL_DESCRIPTORS])
            x_test = preprocessor.transform(merged_frame.loc[test_mask, ALL_DESCRIPTORS])

            y_train = label_matrix[train_mask]
            y_valid = label_matrix[valid_mask]
            y_test = label_matrix[test_mask]

            valid_scores = np.zeros((x_valid.shape[0], vocab_size), dtype=float)
            test_scores = np.zeros((x_test.shape[0], vocab_size), dtype=float)

            # one logistic regression per tag (binary relevance)
            for tag_index in range(vocab_size):
                classifier = LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)
                classifier.fit(x_train, y_train[:, tag_index])
                valid_scores[:, tag_index] = classifier.predict_proba(x_valid)[:, 1]
                test_scores[:, tag_index] = classifier.predict_proba(x_test)[:, 1]

            # per tag cuts are chosen on validation only
            tuned_thresholds = tune_per_tag_thresholds(y_valid, valid_scores)

            for part_name, y_part, scores_part in [
                ("valid", y_valid, valid_scores),
                ("test", y_test, test_scores),
            ]:
                global_preds = (scores_part >= GLOBAL_THRESHOLD).astype(np.int8)
                tuned_preds = (scores_part >= tuned_thresholds[None, :]).astype(np.int8)

                global_report = per_tag_report(y_part, global_preds, tag_vocabulary, scores_part)
                tuned_report = per_tag_report(y_part, tuned_preds, tag_vocabulary, scores_part)

                for cut_kind, report_frame in [("global", global_report), ("tuned", tuned_report)]:
                    micro_f1 = float(report_frame.loc[report_frame["tag"] == "micro", "f1"].iloc[0])
                    macro_f1 = float(report_frame.loc[report_frame["tag"] == "macro", "f1"].iloc[0])
                    sweep_rows.append({
                        "split": split_name,
                        "tags": vocab_size,
                        "part": part_name,
                        "cut_kind": cut_kind,
                        "micro_f1": round(micro_f1, 4),
                        "macro_f1": round(macro_f1, 4),
                    })

                # only save the full per tag tables for N = 50
                if vocab_size == 50:
                    save_report(
                        global_report,
                        output_dir / ("audio_per_tag_n50_" + split_name + "_" + part_name + ".csv"),
                    )
                    save_report(
                        tuned_report,
                        output_dir / ("audio_per_tag_n50_" + split_name + "_" + part_name + "_tuned.csv"),
                    )

            # artist bootstrap on validation (N = 50 only).
            # NOTE: this compares the audio model with a model that always says
            # "no", so it only shows how much wider the artist interval is.
            # It does NOT compare lyrics against audio.
            if vocab_size == 50:
                valid_artists = merged_frame.loc[valid_mask, "artist"].values
                valid_global_preds = (valid_scores >= GLOBAL_THRESHOLD).astype(np.int8)
                zero_baseline = np.zeros_like(valid_global_preds)
                widening_info = ci_widening(
                    y_valid, valid_global_preds, zero_baseline, groups=valid_artists
                )
                bootstrap_rows.append({"split": split_name, **widening_info})

            print(f"Finished {split_name} split for N={vocab_size}")

    pd.DataFrame(sweep_rows).to_csv(output_dir / "audio_vocabulary_sweep.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(output_dir / "audio_bootstrap_n50.csv", index=False)
    print(f"Saved all audio results to {output_dir}")


if __name__ == "__main__":
    main()
