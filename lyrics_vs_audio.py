"""Lyrics vs audio, head to head (Maki). Covers three things:

1. A paired bootstrap of lyrics minus audio, ordinary and artist-clustered, on the
   SAME resamples (README: "95% bootstrap interval on the classifier comparison").
2. Audio's own global cut, chosen the way Tan chose the lyrics cut (best validation
   micro-F1 over the same cut grid), instead of inheriting the lyrics cut of 0.15.
3. The category rubric (results/category_rubric.csv) applied at N = 50 AND N = 100.

It reuses Tan's settings (tfidf_vs_bow.csv, linear_best_overall.csv, the splits and
seed 42) and the existing audio pipeline in audio_comparison.py. Before anything is
reported it re-derives Tan's per-tag lyrics scores and your saved audio scores and
prints whether they match. If they do not match, do not quote the new numbers.

Run from the repo root:
    python lyrics_vs_audio.py path/to/music4all-en
(the folder that holds lyrics/ and id_metadata.csv). Writes only to results/.
"""
import argparse
import re
import time
import warnings
from collections import Counter
from pathlib import Path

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
# Same cuts, in the same order, as Objective_3 (ties keep the earlier cut).
TAN_CUTS = [0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02]
SMALL_CATEGORY = 5   # fewer tags than this and a category mean is an anecdote

MARKER = re.compile(r"^\s*\[[^\]]{1,30}\]\s*$")


def clock(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


# ---------- text cleaning, copied from the notebooks ----------
def clean_lines(text):
    kept = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.rstrip()
        if not line.strip() or MARKER.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def flatten(text):
    return re.sub(r"\s+", " ", clean_lines(text).lower()).strip()


# ---------- fast metrics (checked against scikit-learn below) ----------
def _counts(Y, P):
    Y = Y.astype(np.int64)
    P = P.astype(np.int64)
    tp = (Y * P).sum(axis=0)
    fp = ((1 - Y) * P).sum(axis=0)
    fn = (Y * (1 - P)).sum(axis=0)
    return tp, fp, fn


def f1_per_tag(Y, P):
    tp, fp, fn = _counts(Y, P)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def macro_f1(Y, P):
    return float(f1_per_tag(Y, P).mean())


def micro_f1(Y, P):
    tp, fp, fn = _counts(Y, P)
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    return float(2 * tp.sum() / denom) if denom > 0 else 0.0


def tan_tuned_cuts(Y, S):
    """Per-tag cut exactly as Objective_3 chose it."""
    cuts = np.full(Y.shape[1], GLOBAL_CUT)
    for j in range(Y.shape[1]):
        best = -1.0
        for cut in TAN_CUTS:
            f1 = f1_per_tag(Y[:, [j]], (S[:, [j]] >= cut).astype(np.int8))[0]
            if f1 > best:
                best, cuts[j] = f1, cut
    return cuts


def best_global_cut(Y, S):
    """Cut with the best validation micro-F1, the criterion Tan used."""
    best, chosen = -1.0, TAN_CUTS[0]
    for cut in TAN_CUTS:
        value = micro_f1(Y, (S >= cut).astype(np.int8))
        if value > best:
            best, chosen = value, cut
    return chosen


# ---------- data ----------
def shared_ranking(splits, tags):
    """Tags ranked by support on songs that train under BOTH splits (Tan's method)."""
    shared = set(splits.loc[(splits["random_split"] == "train")
                            & (splits["artist_split"] == "train"), "id"])
    counts = Counter()
    for track_id, value in zip(tags["id"], tags["tags"].fillna("")):
        if track_id in shared and value:
            for tag in value.split(","):
                counts[tag] += 1
    return [tag for tag, _ in counts.most_common()]


def read_documents(lyrics_dir, ids):
    docs = []
    for k, track_id in enumerate(ids):
        raw = (lyrics_dir / (track_id + ".txt")).read_text(encoding="utf-8", errors="replace")
        docs.append(flatten(raw))
        if (k + 1) % 20000 == 0:
            clock(f"  read {k + 1} lyrics files")
    return np.array(docs, dtype=object)


def fit_lyrics(documents, labels, masks, settings, n_tags):
    """Tan's TF-IDF + one logistic regression per tag. Returns valid and test scores."""
    vectoriser = TfidfVectorizer(
        ngram_range=tuple(int(p) for p in settings["best_ngram_range"].strip("()").split(",")),
        min_df=int(settings["best_min_df"]),
        max_df=float(settings["best_max_df"]),
    )
    X_train = vectoriser.fit_transform(documents[masks["train"]])
    X_valid = vectoriser.transform(documents[masks["valid"]])
    X_test = vectoriser.transform(documents[masks["test"]])
    y_train = labels[masks["train"]]
    valid = np.zeros((X_valid.shape[0], n_tags))
    test = np.zeros((X_test.shape[0], n_tags))
    for j in range(n_tags):
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X_train, y_train[:, j])
        valid[:, j] = model.predict_proba(X_valid)[:, 1]
        test[:, j] = model.predict_proba(X_test)[:, 1]
    return valid, test


def fit_audio(merged, labels, masks, n_tags):
    """The existing audio pipeline from audio_comparison.py, unchanged."""
    pre = audio.build_preprocessor()
    X_train = pre.fit_transform(merged.loc[masks["train"], audio.ALL_DESCRIPTORS])
    X_valid = pre.transform(merged.loc[masks["valid"], audio.ALL_DESCRIPTORS])
    X_test = pre.transform(merged.loc[masks["test"], audio.ALL_DESCRIPTORS])
    y_train = labels[masks["train"]]
    valid = np.zeros((X_valid.shape[0], n_tags))
    test = np.zeros((X_test.shape[0], n_tags))
    for j in range(n_tags):
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        model.fit(X_train, y_train[:, j])
        valid[:, j] = model.predict_proba(X_valid)[:, 1]
        test[:, j] = model.predict_proba(X_test)[:, 1]
    return valid, test


def predict(scores, cuts):
    return (scores >= np.asarray(cuts)[None, :]).astype(np.int8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", help="the music4all-en folder")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    processed = root / "data" / "processed"
    out = root / "results"
    out.mkdir(exist_ok=True)
    data_dir = Path(args.dataset_dir)

    splits = pd.read_csv(processed / "splits.csv", dtype={"id": str})
    tags = pd.read_csv(processed / "tags_normalised.csv", dtype={"id": str})
    winning = pd.read_csv(processed / "tfidf_vs_bow.csv").set_index("split")
    best = pd.read_csv(processed / "linear_best_overall.csv").set_index("split")
    rubric = pd.read_csv(out / "category_rubric.csv")

    ranking = shared_ranking(splits, tags)
    vocab100 = ranking[:100]
    vocab50 = pd.read_csv(processed / "shared_vocabulary_50.csv")["tag"].tolist()
    assert vocab100[:50] == vocab50, "top-50 of the ranking is not Tan's shared vocabulary"
    gaps = sorted(set(vocab100) - set(rubric["tag"]))
    assert not gaps, f"tags missing from results/category_rubric.csv: {gaps}"
    assert float(best.loc["random", "best_cut"]) == GLOBAL_CUT == float(best.loc["artist", "best_cut"])

    ids = splits["id"].tolist()
    clock("reading lyrics (the slow part, a few minutes)")
    documents = read_documents(data_dir / "lyrics", ids)

    metadata = pd.read_csv(data_dir / "id_metadata.csv", sep="\t", dtype={"id": str})
    metadata.loc[metadata["tempo"] == 0, "tempo"] = np.nan   # same rule as audio_comparison.py
    merged = splits.merge(metadata[["id"] + audio.ALL_DESCRIPTORS], on="id", how="left")
    assert merged["id"].tolist() == ids

    labels = audio.build_label_matrix(ids, tags, vocab100)
    artists = splits["artist"].values

    # fast metrics must agree with scikit-learn before anything is bootstrapped
    rng = np.random.default_rng(0)
    probe_y = (rng.random((3000, 12)) < 0.1).astype(np.int8)
    probe_p = (rng.random((3000, 12)) < 0.15).astype(np.int8)
    ref = precision_recall_fscore_support(probe_y, probe_p, average="macro", zero_division=0)[2]
    assert abs(macro_f1(probe_y, probe_p) - ref) < 1e-12
    ref = precision_recall_fscore_support(probe_y, probe_p, average="micro", zero_division=0)[2]
    assert abs(micro_f1(probe_y, probe_p) - ref) < 1e-12

    repro_rows, boot_rows, cut_rows = [], [], []
    compare_frames = {}
    summary = []

    for split in ["random", "artist"]:
        clock(f"=== {split} split ===")
        column = splits[f"{split}_split"]
        masks = {part: np.flatnonzero(column == part) for part in ["train", "valid", "test"]}
        y = {part: labels[masks[part]] for part in masks}

        clock("fitting lyrics models (100 tags)")
        lyr_valid, lyr_test = fit_lyrics(documents, labels, masks, winning.loc[split], 100)
        clock("fitting audio models (100 tags)")
        aud_valid, aud_test = fit_audio(merged, labels, masks, 100)

        # ---- reproduction checks at N = 50 ----
        lyr_global_f1 = f1_per_tag(y["valid"][:, :50], predict(lyr_valid[:, :50], [GLOBAL_CUT] * 50))
        theirs = pd.read_csv(processed / f"per_tag_n50_{split}.csv").set_index("tag")
        ok = int((np.round(lyr_global_f1, 3) == theirs.loc[vocab50, "f1"].values).sum())
        repro_rows.append(dict(split=split, check="lyrics per-tag F1 at cut 0.15 vs per_tag_n50", matched=ok, of=50))

        lyr_cuts50 = tan_tuned_cuts(y["valid"][:, :50], lyr_valid[:, :50])
        thr = pd.read_csv(processed / f"per_tag_thresholds_{split}.csv").set_index("tag")
        ok = int((lyr_cuts50 == thr.loc[vocab50, "tuned_cut"].values).sum())
        repro_rows.append(dict(split=split, check="lyrics tuned cut vs per_tag_thresholds", matched=ok, of=50))

        aud_cuts50 = audio.tune_per_tag_thresholds(y["valid"][:, :50], aud_valid[:, :50])
        aud_tuned_f1 = f1_per_tag(y["valid"][:, :50], predict(aud_valid[:, :50], aud_cuts50))
        saved = pd.read_csv(out / "audio" / f"audio_per_tag_n50_{split}_valid_tuned.csv").set_index("tag")
        ok = int(np.isclose(aud_tuned_f1, saved.loc[vocab50, "f1"].values, atol=1e-9).sum())
        repro_rows.append(dict(split=split, check="audio tuned per-tag F1 vs saved audio csv", matched=ok, of=50))

        # ---- audio's own global cut ----
        own_cut = best_global_cut(y["valid"][:, :50], aud_valid[:, :50])
        for part, Y, S_l, S_a in [("valid", y["valid"], lyr_valid, aud_valid), ("test", y["test"], lyr_test, aud_test)]:
            Yn = Y[:, :50]
            pl = predict(S_l[:, :50], [GLOBAL_CUT] * 50)
            pa_shared = predict(S_a[:, :50], [GLOBAL_CUT] * 50)
            pa_own = predict(S_a[:, :50], [own_cut] * 50)
            cut_rows.append(dict(
                split=split, part=part, audio_own_cut=own_cut,
                lyrics_micro=micro_f1(Yn, pl), lyrics_macro=macro_f1(Yn, pl),
                audio_micro_at_0_15=micro_f1(Yn, pa_shared), audio_macro_at_0_15=macro_f1(Yn, pa_shared),
                audio_micro_own_cut=micro_f1(Yn, pa_own), audio_macro_own_cut=macro_f1(Yn, pa_own)))

        # ---- paired bootstrap, lyrics minus audio, N = 50 ----
        lyr_tuned_cuts = lyr_cuts50
        aud_tuned_cuts = aud_cuts50
        kinds = {
            "shared_cut_0.15": ([GLOBAL_CUT] * 50, [GLOBAL_CUT] * 50),
            "audio_own_cut": ([GLOBAL_CUT] * 50, [own_cut] * 50),
            "tuned_per_tag": (lyr_tuned_cuts, aud_tuned_cuts),
        }
        for part, S_l, S_a in [("valid", lyr_valid, aud_valid), ("test", lyr_test, aud_test)]:
            Yn = y[part][:, :50]
            groups = artists[masks[part]]
            for kind, (cl, ca) in kinds.items():
                pl = predict(S_l[:, :50], cl)
                pa = predict(S_a[:, :50], ca)
                for metric_name, metric in [("macro_f1", macro_f1), ("micro_f1", micro_f1)]:
                    for scheme, g in [("song", None), ("artist_clustered", groups)]:
                        r = bootstrap_compare(Yn, pl, pa, n_boot=args.n_boot, groups=g, metric=metric)
                        boot_rows.append(dict(split=split, part=part, cut_kind=kind, metric=metric_name,
                                              resampling=scheme, lyrics_minus_audio=r["diff"],
                                              ci_low=r["lo"], ci_high=r["hi"],
                                              excludes_zero=r["excludes_zero"]))
            clock(f"bootstrap done for {split} {part}")

        # ---- category scoring at N = 50 and N = 100 (validation, tuned per tag) ----
        for n_tags in [50, 100]:
            Yv = y["valid"][:, :n_tags]
            lc = tan_tuned_cuts(Yv, lyr_valid[:, :n_tags])
            ac = audio.tune_per_tag_thresholds(Yv, aud_valid[:, :n_tags])
            frame = pd.DataFrame({
                "tag": vocab100[:n_tags],
                "support": Yv.sum(axis=0),
                "lyrics_f1": f1_per_tag(Yv, predict(lyr_valid[:, :n_tags], lc)),
                "audio_f1": f1_per_tag(Yv, predict(aud_valid[:, :n_tags], ac)),
            })
            frame["prevalence"] = frame["support"] / len(Yv)
            frame = frame.merge(rubric[["tag", "category", "family"]], on="tag", how="left")
            frame["lyrics_minus_audio"] = frame["lyrics_f1"] - frame["audio_f1"]
            frame.to_csv(out / f"compare_tuned_n{n_tags}_{split}_v2.csv", index=False)
            compare_frames[(split, n_tags)] = frame
            summary.append(dict(split=split, tags=n_tags,
                                lyrics_macro_f1=frame["lyrics_f1"].mean(), audio_macro_f1=frame["audio_f1"].mean(),
                                tags_lyrics_win=int((frame["lyrics_minus_audio"] > 0).sum()),
                                tags_audio_win=int((frame["lyrics_minus_audio"] < 0).sum())))

    # ---- write everything ----
    repro = pd.DataFrame(repro_rows)
    repro.to_csv(out / "repro_check.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "lyrics_vs_audio_bootstrap_n50.csv", index=False)
    pd.DataFrame(cut_rows).to_csv(out / "audio_own_cut_n50.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "lyrics_vs_audio_summary.csv", index=False)

    cat_rows, fam_rows = [], []
    for (split, n_tags), frame in compare_frames.items():
        for level, key, store in [("category", "category", cat_rows), ("family", "family", fam_rows)]:
            sub = frame if key == "category" else frame[frame["category"] == "genre"]
            grouped = sub.groupby(key).agg(tags=("tag", "count"), lyrics_f1=("lyrics_f1", "mean"),
                                           audio_f1=("audio_f1", "mean"),
                                           audio_wins=("lyrics_minus_audio", lambda s: int((s < 0).sum())),
                                           lyrics_wins=("lyrics_minus_audio", lambda s: int((s > 0).sum())))
            grouped = grouped.reset_index().rename(columns={key: "group"})
            grouped.insert(0, "level", level)
            grouped.insert(0, "tags_in_vocabulary", n_tags)
            grouped.insert(0, "split", split)
            grouped["anecdote_only"] = grouped["tags"] < SMALL_CATEGORY
            store.append(grouped)
    pd.concat(cat_rows).to_csv(out / "category_scores_v2.csv", index=False)
    pd.concat(fam_rows).to_csv(out / "family_scores_v2.csv", index=False)

    print("\n================ REPRODUCTION CHECKS (must be 50 of 50, or close) ================")
    print(repro.to_string(index=False))
    if (repro["matched"] < repro["of"] - 2).any():
        print("\nWARNING: your retrained models do not reproduce the saved tables.")
        print("Do NOT quote the new numbers until that is understood.")
    else:
        print("\nOK: these runs reproduce Tan's lyrics tables and your saved audio tables.")

    boot = pd.DataFrame(boot_rows)
    show = boot[(boot["part"] == "valid") & (boot["metric"] == "macro_f1")]
    print("\n================ lyrics minus audio, macro-F1, validation, 95% CI ================")
    print(show.drop(columns=["part", "metric"]).round(4).to_string(index=False))
    print("\n================ audio's own global cut ================")
    print(pd.DataFrame(cut_rows).round(4).to_string(index=False))
    print("\n================ per-tag win counts ================")
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(f"\nAll files written to {out}")


if __name__ == "__main__":
    main()
