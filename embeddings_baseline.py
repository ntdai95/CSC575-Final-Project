# torch has to come before pandas on Windows. Both ship their own OpenMP
# runtime, and whichever loads second fails to initialise its DLLs.
import torch
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModel, AutoTokenizer

PROJECT = Path(__file__).resolve().parent
PROCESSED = PROJECT / "data" / "processed"
CACHE = PROJECT / "data" / "embeddings_minilm.npy"

sys.path.insert(0, str(PROJECT / "demo"))
import tagger

SEED = 42
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 256
BATCH = 64
GLOBAL_CUT = 0.15
CANDIDATE_CUTS = [0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02]
SPLITS = {"random": "random_split", "artist": "artist_split"}


def read_corpus(track_ids):
    lyrics_dir = PROJECT / "music4all-en" / "lyrics"
    if not lyrics_dir.exists():
        raise FileNotFoundError("Could not find music4all-en/lyrics. "
                                "Unzip the subset to the repo root.")

    documents = []
    for track_id in track_ids:
        raw = (lyrics_dir / (track_id + ".txt")).read_text(
            encoding="utf-8", errors="replace")
        documents.append(tagger.flatten(raw))

    return documents


def embed(documents):
    # Mean pooling over the last hidden state and an L2 norm afterwards is what
    # this checkpoint was trained to be read with, so it reproduces the
    # sentence-transformers output without pulling in that package.
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 2)))
    tokeniser = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()

    out = np.zeros((len(documents), model.config.hidden_size), dtype=np.float32)
    started = time.time()
    for start in range(0, len(documents), BATCH):
        batch = documents[start:start + BATCH]
        encoded = tokeniser(batch, padding=True, truncation=True,
                            max_length=MAX_TOKENS, return_tensors="pt")
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state

        mask = encoded["attention_mask"].unsqueeze(-1).type_as(hidden)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        out[start:start + len(batch)] = pooled.numpy()

        done = start + len(batch)
        if done % (BATCH * 50) == 0 or done == len(documents):
            rate = done / (time.time() - started)
            left = (len(documents) - done) / max(rate, 1e-9)
            print(f"  embedded {done}/{len(documents)}"
                  f"  {rate:.0f}/s  about {left / 60:.1f} min left", flush=True)

    return out


def vectors(track_ids):
    if CACHE.exists():
        held = np.load(CACHE)
        if len(held) == len(track_ids):
            print(f"Reusing {CACHE.name}, {held.shape[0]} by {held.shape[1]}")
            return held

        print("Cache does not match the split file, rebuilding")

    print(f"Reading {len(track_ids)} lyrics files", flush=True)
    documents = read_corpus(track_ids)
    print(f"Embedding with {MODEL} at {MAX_TOKENS} tokens", flush=True)
    built = embed(documents)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(CACHE, built)
    print(f"Wrote {CACHE}", flush=True)
    return built


def micro_macro(truth, predicted):
    micro = precision_recall_fscore_support(
        truth, predicted, average="micro", zero_division=0)
    macro = precision_recall_fscore_support(
        truth, predicted, average="macro", zero_division=0)
    return micro[0], micro[1], micro[2], macro[2]


def score_split(split, embeddings, splits_frame, lookup, vocabulary):
    track_ids = list(splits_frame["id"])
    column = splits_frame[SPLITS[split]]
    train_rows = np.flatnonzero(column == "train")
    valid_rows = np.flatnonzero(column == "valid")

    y_train = tagger.labels(lookup, track_ids, train_rows, vocabulary)
    y_valid = tagger.labels(lookup, track_ids, valid_rows, vocabulary)
    X_train = embeddings[train_rows]
    X_valid = embeddings[valid_rows]
    print(f"{split}: {len(train_rows)} train rows, {len(valid_rows)} validation rows",
          flush=True)

    chances = np.zeros_like(y_valid, dtype=np.float64)
    for j in range(len(vocabulary)):
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        model.fit(X_train, y_train[:, j])
        chances[:, j] = model.predict_proba(X_valid)[:, 1]
        if (j + 1) % 10 == 0:
            print(f"  fitted {j + 1}/{len(vocabulary)} tags", flush=True)

    shared = micro_macro(y_valid, (chances >= GLOBAL_CUT).astype(np.int8))

    rows = []
    tuned = np.zeros_like(y_valid)
    for j, tag in enumerate(vocabulary):
        best_cut, best_f1 = GLOBAL_CUT, -1.0
        at_global = 0.0
        for cut in CANDIDATE_CUTS:
            hit = (chances[:, j] >= cut).astype(np.int8)
            f1 = precision_recall_fscore_support(
                y_valid[:, j], hit, average="binary", zero_division=0)[2]
            if cut == GLOBAL_CUT:
                at_global = f1
            if f1 > best_f1:
                best_cut, best_f1 = cut, f1

        tuned[:, j] = (chances[:, j] >= best_cut).astype(np.int8)
        rows.append({"split": split, "tag": tag,
                     "support": int(y_valid[:, j].sum()),
                     "global_cut": GLOBAL_CUT, "f1_global": round(at_global, 3),
                     "tuned_cut": best_cut, "f1_tuned": round(best_f1, 3),
                     "change": round(best_f1 - at_global, 3)})

    per_tag = micro_macro(y_valid, tuned)
    summary = {"split": split, "features": "minilm embeddings",
               "model": "logistic", "dimensions": int(embeddings.shape[1]),
               "cut": GLOBAL_CUT,
               "micro_precision": round(shared[0], 3),
               "micro_recall": round(shared[1], 3),
               "micro_f1": round(shared[2], 3),
               "macro_f1": round(shared[3], 3),
               "micro_f1_tuned": round(per_tag[2], 3),
               "macro_f1_tuned": round(per_tag[3], 3)}
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed-only", action="store_true",
                        help="build the embedding cache and stop")
    options = parser.parse_args()

    splits_frame = pd.read_csv(PROCESSED / "splits.csv", dtype={"id": str})
    tags_frame = pd.read_csv(PROCESSED / "tags_normalised.csv", dtype={"id": str})
    vocabulary = list(pd.read_csv(PROCESSED / "shared_vocabulary_50.csv")["tag"])
    lookup = dict(zip(tags_frame["id"], tags_frame["tags"]))

    embeddings = vectors(list(splits_frame["id"]))
    if options.embed_only:
        return

    summaries, per_tag = [], []
    for split in SPLITS:
        summary, rows = score_split(split, embeddings, splits_frame,
                                    lookup, vocabulary)
        summaries.append(summary)
        per_tag.extend(rows)
        print(f"{split}: micro {summary['micro_f1']} at the shared cut, "
              f"macro {summary['macro_f1']}, "
              f"macro {summary['macro_f1_tuned']} at a cut per tag")

    pd.DataFrame(summaries).to_csv(
        PROCESSED / "embeddings_summary.csv", index=False)
    pd.DataFrame(per_tag).to_csv(
        PROCESSED / "embeddings_per_tag.csv", index=False)

    # Put the new row next to the TF-IDF numbers the notebooks already wrote,
    # so the comparison lives in one file rather than in the README alone.
    reference = pd.read_csv(PROCESSED / "vocabulary_sweep.csv")
    reference = reference[(reference["tags"] == 50)
                          & (reference["model"] == "logistic")]
    merged = []
    for summary in summaries:
        row = reference[reference["split"] == summary["split"]].iloc[0]
        merged.append({"split": summary["split"],
                       "tfidf_micro_f1": row["micro_f1"],
                       "tfidf_macro_f1": row["macro_f1"],
                       "embedding_micro_f1": summary["micro_f1"],
                       "embedding_macro_f1": summary["macro_f1"],
                       "micro_change": round(summary["micro_f1"] - row["micro_f1"], 3),
                       "macro_change": round(summary["macro_f1"] - row["macro_f1"], 3)})
    pd.DataFrame(merged).to_csv(
        PROCESSED / "embeddings_vs_tfidf.csv", index=False)
    print("Wrote embeddings_summary.csv, embeddings_per_tag.csv "
          "and embeddings_vs_tfidf.csv")


if __name__ == "__main__":
    main()
