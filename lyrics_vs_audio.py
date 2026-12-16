"""Lyrics vs audio (Maki).

audio_comparison.py only had audio predictions, so its bootstrap compared audio
with a model that always says "no". This script does the real comparison.

What it does:
 1. Rebuilds Tan's lyrics model (same settings, same splits, same seed) and my
    audio model, and checks they match the tables we already saved.
 2. Paired bootstrap of (lyrics - audio), by song and by artist (95% interval).
 3. Gives audio its own best global cut instead of reusing the lyrics cut of 0.15.
 4. Scores both models by tag category (results/category_rubric.csv) at N=50 and N=100.

Everything here uses the VALIDATION set only. The test set is not touched.

Usage (from the repo root):
    python lyrics_vs_audio.py music4all-en
The folder needs lyrics/ and id_metadata.csv inside it. Results go in results/.
"""
import argparse
import re
from collections import Counter
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

import audio_comparison as audio
from evaluation import bootstrap_compare

SEED = 42
GLOBAL_CUT = 0.15
# same cuts, in the same order, as Tan's Objective 3 notebook
TAN_CUTS = [0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02]
SMALL_GROUP = 5     # a group with fewer tags than this is just an anecdote


# ---------- cleaning (copied from Tan's notebooks so the text matches) ----------
marker_pattern = re.compile(r"^\s*\[[^\]]{1,30}\]\s*$")


def clean_lines(text):
    kept = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.rstrip()
        if not line.strip():
            continue
        if marker_pattern.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def flatten(text):
    return re.sub(r"\s+", " ", clean_lines(text).lower()).strip()


# ---------- metrics ----------
# sklearn's f1 is slow when we call it 1000s of times in the bootstrap, so these
# do the same thing with numpy. (main() checks they match sklearn.)
def count_tp_fp_fn(Y, P):
    Y = Y.astype(np.int64)
    P = P.astype(np.int64)
    tp = (Y * P).sum(axis=0)
    fp = ((1 - Y) * P).sum(axis=0)
    fn = (Y * (1 - P)).sum(axis=0)
    return tp, fp, fn


def f1_per_tag(Y, P):
    tp, fp, fn = count_tp_fp_fn(Y, P)
    denom = 2 * tp + fp + fn
    # if a tag has no positives and is never predicted, f1 is 0 (same as sklearn zero_division=0)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def macro_f1(Y, P):
    return float(f1_per_tag(Y, P).mean())


def micro_f1(Y, P):
    tp, fp, fn = count_tp_fp_fn(Y, P)
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    if denom == 0:
        return 0.0
    return float(2 * tp.sum() / denom)


def apply_cuts(scores, cuts):
    # cuts has one number per tag, so it is lined up with the columns of scores
    return (scores >= np.asarray(cuts)[None, :]).astype(np.int8)


def tune_cuts_like_tan(Y, scores):
    """Best cut for each tag, tried in Tan's order. On a tie the earlier cut wins,
    which is what his notebook does."""
    cuts = np.full(Y.shape[1], GLOBAL_CUT)
    for j in range(Y.shape[1]):
        best_f1 = -1.0
        for cut in TAN_CUTS:
            preds = (scores[:, [j]] >= cut).astype(np.int8)
            f1 = f1_per_tag(Y[:, [j]], preds)[0]
            if f1 > best_f1:
                best_f1 = f1
                cuts[j] = cut
    return cuts


def best_global_cut(Y, scores):
    """One cut for all tags, picked by the best micro-F1 (the way Tan picked 0.15)."""
    best_value = -1.0
    best_cut = TAN_CUTS[0]
    for cut in TAN_CUTS:
        value = micro_f1(Y, (scores >= cut).astype(np.int8))
        if value > best_value:
            best_value = value
            best_cut = cut
    return best_cut


# ---------- data ----------
def find_data_folder(path):
    """Accept the folder, or a parent folder (unzipping sometimes nests it)."""
    path = Path(path)
    if (path / "lyrics").is_dir():
        return path
    for found in path.rglob("id_metadata.csv"):
        print("Using data folder:", found.parent)
        return found.parent
    raise SystemExit("Could not find lyrics/ and id_metadata.csv under " + str(path))


def check_lyrics_exist(lyrics_dir, ids):
    missing = []
    for track_id in ids:
        if not (lyrics_dir / (track_id + ".txt")).exists():
            missing.append(track_id)
    if len(missing) > 0:
        print("Missing lyrics files:", len(missing), "of", len(ids))
        print("First few:", missing[:3])
        raise SystemExit("Your lyrics folder is incomplete (the dataset has 84,103 files). "
                         "Get a full copy (e.g. Tan's) and run this again.")


def shared_ranking(splits, tags):
    """All tags ranked by how many songs have them, counting only the songs that
    are in train for BOTH splits (this is how Tan got his shared vocabulary)."""
    in_both = (splits["random_split"] == "train") & (splits["artist_split"] == "train")
    shared_ids = set(splits.loc[in_both, "id"])
    counts = Counter()
    for track_id, tag_string in zip(tags["id"], tags["tags"].fillna("")):
        if track_id in shared_ids and tag_string != "":
            for tag in tag_string.split(","):
                counts[tag] += 1
    ranked = []
    for tag, count in counts.most_common():
        ranked.append(tag)
    return ranked


def read_lyrics(lyrics_dir, ids):
    docs = []
    for i in range(len(ids)):
        raw = (lyrics_dir / (ids[i] + ".txt")).read_text(encoding="utf-8", errors="replace")
        docs.append(flatten(raw))
        if (i + 1) % 20000 == 0:
            print("  read", i + 1, "lyrics files")
    return np.array(docs, dtype=object)


# ---------- models ----------
def fit_lyrics(docs, labels, rows, settings, n_tags):
    """Tan's model: TF-IDF, then one logistic regression per tag. Returns validation scores."""
    ngram_text = settings["best_ngram_range"].strip("()")
    ngram_range = tuple(int(x) for x in ngram_text.split(","))
    vectoriser = TfidfVectorizer(ngram_range=ngram_range,
                                 min_df=int(settings["best_min_df"]),
                                 max_df=float(settings["best_max_df"]))
    x_train = vectoriser.fit_transform(docs[rows["train"]])
    x_valid = vectoriser.transform(docs[rows["valid"]])
    y_train = labels[rows["train"]]

    valid_scores = np.zeros((x_valid.shape[0], n_tags))
    for j in range(n_tags):
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x_train, y_train[:, j])
        valid_scores[:, j] = model.predict_proba(x_valid)[:, 1]
    return valid_scores


def fit_audio(merged, labels, rows, n_tags):
    """My audio model, using the preprocessing from audio_comparison.py."""
    preprocessor = audio.build_preprocessor()
    x_train = preprocessor.fit_transform(merged.loc[rows["train"], audio.ALL_DESCRIPTORS])
    x_valid = preprocessor.transform(merged.loc[rows["valid"], audio.ALL_DESCRIPTORS])
    y_train = labels[rows["train"]]

    valid_scores = np.zeros((x_valid.shape[0], n_tags))
    for j in range(n_tags):
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        model.fit(x_train, y_train[:, j])
        valid_scores[:, j] = model.predict_proba(x_valid)[:, 1]
    return valid_scores


def summarise_groups(frame, column, n_tags, split):
    """Mean F1 per category (or family), and how many tags each model wins."""
    rows = []
    for name, group in frame.groupby(column):
        diff = group["lyrics_f1"] - group["audio_f1"]
        rows.append({
            "split": split,
            "tags_in_vocabulary": n_tags,
            "group": name,
            "tags": len(group),
            "lyrics_f1": group["lyrics_f1"].mean(),
            "audio_f1": group["audio_f1"].mean(),
            "lyrics_wins": int((diff > 0).sum()),
            "audio_wins": int((diff < 0).sum()),
            "anecdote_only": len(group) < SMALL_GROUP,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", help="the music4all-en folder")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    processed = repo_root / "data" / "processed"
    out = repo_root / "results"
    out.mkdir(exist_ok=True)

    splits = pd.read_csv(processed / "splits.csv", dtype={"id": str})
    tags = pd.read_csv(processed / "tags_normalised.csv", dtype={"id": str})
    tfidf_settings = pd.read_csv(processed / "tfidf_vs_bow.csv").set_index("split")
    best_model = pd.read_csv(processed / "linear_best_overall.csv").set_index("split")
    rubric = pd.read_csv(out / "category_rubric.csv")

    # the vocabulary: top 100 tags, and the first 50 must be Tan's shared vocabulary
    ranking = shared_ranking(splits, tags)
    vocab = ranking[:100]
    tan_vocab50 = pd.read_csv(processed / "shared_vocabulary_50.csv")["tag"].tolist()
    assert vocab[:50] == tan_vocab50, "top 50 is not Tan's shared vocabulary"

    not_in_rubric = sorted(set(vocab) - set(rubric["tag"]))
    assert len(not_in_rubric) == 0, "tags missing from category_rubric.csv: " + str(not_in_rubric)
    assert float(best_model.loc["random", "best_cut"]) == GLOBAL_CUT
    assert float(best_model.loc["artist", "best_cut"]) == GLOBAL_CUT

    ids = splits["id"].tolist()
    data_dir = find_data_folder(args.dataset_dir)
    check_lyrics_exist(data_dir / "lyrics", ids)

    print("Reading lyrics (this is the slow part)...")
    docs = read_lyrics(data_dir / "lyrics", ids)

    metadata = pd.read_csv(data_dir / "id_metadata.csv", sep="\t", dtype={"id": str})
    metadata.loc[metadata["tempo"] == 0, "tempo"] = np.nan    # same rule as audio_comparison.py
    merged = splits.merge(metadata[["id"] + audio.ALL_DESCRIPTORS], on="id", how="left")
    assert merged["id"].tolist() == ids       # rows must line up with the lyrics

    labels = audio.build_label_matrix(ids, tags, vocab)
    artists = splits["artist"].values

    # check that my numpy f1 functions agree with sklearn before we rely on them
    rng = np.random.default_rng(0)
    fake_y = (rng.random((3000, 12)) < 0.1).astype(np.int8)
    fake_p = (rng.random((3000, 12)) < 0.15).astype(np.int8)
    sk_macro = precision_recall_fscore_support(fake_y, fake_p, average="macro", zero_division=0)[2]
    sk_micro = precision_recall_fscore_support(fake_y, fake_p, average="micro", zero_division=0)[2]
    assert abs(macro_f1(fake_y, fake_p) - sk_macro) < 1e-12
    assert abs(micro_f1(fake_y, fake_p) - sk_micro) < 1e-12

    check_rows = []
    boot_rows = []
    cut_rows = []
    category_rows = []
    family_rows = []

    for split in ["random", "artist"]:
        print("=== " + split + " split ===")
        column = splits[split + "_split"]
        rows = {}
        for part in ["train", "valid"]:
            rows[part] = np.flatnonzero(column == part)
        y_valid = labels[rows["valid"]]

        print("fitting the lyrics models (100 tags)...")
        lyrics_scores = fit_lyrics(docs, labels, rows, tfidf_settings.loc[split], 100)
        print("fitting the audio models (100 tags)...")
        audio_scores = fit_audio(merged, labels, rows, 100)

        # ---- check 1: do we get Tan's numbers back? (N = 50) ----
        y50 = y_valid[:, :50]
        tan_global = pd.read_csv(processed / ("per_tag_n50_" + split + ".csv")).set_index("tag")
        mine = np.round(f1_per_tag(y50, apply_cuts(lyrics_scores[:, :50], [GLOBAL_CUT] * 50)), 3)
        matched = int((mine == tan_global.loc[tan_vocab50, "f1"].values).sum())
        check_rows.append({"split": split, "check": "lyrics F1 per tag at cut 0.15 vs Tan's per_tag_n50",
                           "matched": matched, "of": 50})

        lyrics_cuts50 = tune_cuts_like_tan(y50, lyrics_scores[:, :50])
        tan_cuts = pd.read_csv(processed / ("per_tag_thresholds_" + split + ".csv")).set_index("tag")
        matched = int((lyrics_cuts50 == tan_cuts.loc[tan_vocab50, "tuned_cut"].values).sum())
        check_rows.append({"split": split, "check": "lyrics tuned cut per tag vs Tan's thresholds file",
                           "matched": matched, "of": 50})

        audio_cuts50 = audio.tune_per_tag_thresholds(y50, audio_scores[:, :50])
        audio_tuned_f1 = f1_per_tag(y50, apply_cuts(audio_scores[:, :50], audio_cuts50))
        saved_audio = pd.read_csv(out / "audio" / ("audio_per_tag_n50_" + split + "_valid_tuned.csv")).set_index("tag")
        close = np.isclose(audio_tuned_f1, saved_audio.loc[tan_vocab50, "f1"].values, atol=1e-9)
        check_rows.append({"split": split, "check": "audio tuned F1 per tag vs my saved audio csv",
                           "matched": int(close.sum()), "of": 50})

        # ---- audio's own global cut ----
        audio_own_cut = best_global_cut(y50, audio_scores[:, :50])
        lyrics_preds = apply_cuts(lyrics_scores[:, :50], [GLOBAL_CUT] * 50)
        audio_preds_shared = apply_cuts(audio_scores[:, :50], [GLOBAL_CUT] * 50)
        audio_preds_own = apply_cuts(audio_scores[:, :50], [audio_own_cut] * 50)
        cut_rows.append({
            "split": split,
            "audio_own_cut": audio_own_cut,
            "lyrics_micro_at_0.15": micro_f1(y50, lyrics_preds),
            "lyrics_macro_at_0.15": macro_f1(y50, lyrics_preds),
            "audio_micro_at_0.15": micro_f1(y50, audio_preds_shared),
            "audio_macro_at_0.15": macro_f1(y50, audio_preds_shared),
            "audio_micro_at_own_cut": micro_f1(y50, audio_preds_own),
            "audio_macro_at_own_cut": macro_f1(y50, audio_preds_own),
        })

        # ---- the bootstrap: lyrics minus audio, N = 50, validation ----
        # three ways of choosing the cuts, each as (lyrics cuts, audio cuts)
        cut_settings = {
            "shared_cut_0.15": ([GLOBAL_CUT] * 50, [GLOBAL_CUT] * 50),
            "audio_own_cut": ([GLOBAL_CUT] * 50, [audio_own_cut] * 50),
            "tuned_per_tag": (lyrics_cuts50, audio_cuts50),
        }
        valid_artists = artists[rows["valid"]]
        for setting_name in cut_settings:
            lyrics_cuts, audio_cuts = cut_settings[setting_name]
            pred_lyrics = apply_cuts(lyrics_scores[:, :50], lyrics_cuts)
            pred_audio = apply_cuts(audio_scores[:, :50], audio_cuts)
            for metric_name, metric in [("macro_f1", macro_f1), ("micro_f1", micro_f1)]:
                for scheme, groups in [("song", None), ("artist", valid_artists)]:
                    result = bootstrap_compare(y50, pred_lyrics, pred_audio, n_boot=args.n_boot,
                                               groups=groups, metric=metric)
                    boot_rows.append({
                        "split": split, "cuts": setting_name, "metric": metric_name,
                        "resampling": scheme, "lyrics_minus_audio": result["diff"],
                        "ci_low": result["lo"], "ci_high": result["hi"],
                        "excludes_zero": result["excludes_zero"],
                    })
        print("bootstrap done for the", split, "split")

        # ---- scores by category, N = 50 and N = 100 ----
        for n_tags in [50, 100]:
            y_n = y_valid[:, :n_tags]
            lyrics_cuts = tune_cuts_like_tan(y_n, lyrics_scores[:, :n_tags])
            audio_cuts = audio.tune_per_tag_thresholds(y_n, audio_scores[:, :n_tags])
            table = pd.DataFrame({
                "tag": vocab[:n_tags],
                "support": y_n.sum(axis=0),
                "lyrics_f1": f1_per_tag(y_n, apply_cuts(lyrics_scores[:, :n_tags], lyrics_cuts)),
                "audio_f1": f1_per_tag(y_n, apply_cuts(audio_scores[:, :n_tags], audio_cuts)),
            })
            table["prevalence"] = table["support"] / len(y_n)
            table = table.merge(rubric[["tag", "category", "family"]], on="tag", how="left")
            table["lyrics_minus_audio"] = table["lyrics_f1"] - table["audio_f1"]
            table.to_csv(out / ("compare_tuned_n" + str(n_tags) + "_" + split + "_v2.csv"), index=False)

            category_rows += summarise_groups(table, "category", n_tags, split)
            genre_only = table[table["category"] == "genre"]
            family_rows += summarise_groups(genre_only, "family", n_tags, split)

    # ---- save and print ----
    checks = pd.DataFrame(check_rows)
    checks.to_csv(out / "repro_check.csv", index=False)
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(out / "lyrics_vs_audio_bootstrap_n50.csv", index=False)
    pd.DataFrame(cut_rows).to_csv(out / "audio_own_cut_n50.csv", index=False)
    pd.DataFrame(category_rows).to_csv(out / "category_scores_v2.csv", index=False)
    pd.DataFrame(family_rows).to_csv(out / "family_scores_v2.csv", index=False)

    print()
    print("===== CHECK: do we reproduce the saved tables? (want 50 of 50) =====")
    print(checks.to_string(index=False))
    if (checks["matched"] < checks["of"] - 2).any():
        print("WARNING: these do not match, so do NOT use the new numbers yet.")
    else:
        print("OK: matches Tan's lyrics tables and my saved audio tables.")

    print()
    print("===== lyrics minus audio, macro F1, validation, 95% interval =====")
    shown = boot[boot["metric"] == "macro_f1"].drop(columns=["metric"])
    print(shown.round(4).to_string(index=False))
    print()
    print("===== audio's own global cut =====")
    print(pd.DataFrame(cut_rows).round(4).to_string(index=False))
    print()
    print("Files written to", out)


if __name__ == "__main__":
    main()