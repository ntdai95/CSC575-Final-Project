import sys
from pathlib import Path
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tagger


EXAMPLE_TAGS = ["rap", "hip-hop", "death metal", "country", "80s", "shoegaze",
                "dream pop", "jazz"]


@st.cache_resource
def model():
    return tagger.load()


@st.cache_data
def tables():
    return tagger.thresholds(), tagger.top_terms(), tagger.per_tag_scores()


@st.cache_data
def examples():
    lyrics_dir = tagger.PROJECT / "music4all-en" / "lyrics"
    information = tagger.PROJECT / "music4all-en" / "id_information.csv"
    if not lyrics_dir.exists() or not information.exists():
        return {}

    splits = pd.read_csv(tagger.PROCESSED / "splits.csv", dtype={"id": str})
    tags_frame = pd.read_csv(tagger.PROCESSED / "tags_normalised.csv", dtype={"id": str})
    names = pd.read_csv(information, sep="\t", dtype={"id": str}).set_index("id")
    # Test rows only, so nothing the demo is asked about was fitted on.
    held = set(splits[splits["random_split"] == "test"]["id"])
    lookup = {}
    for record in tags_frame.itertuples(index=False):
        if record.id in held and isinstance(record.tags, str) and record.tags != "":
            lookup[record.id] = record.tags.split(",")

    picked = {}
    for wanted in EXAMPLE_TAGS:
        for track_id in lookup:
            if wanted in lookup[track_id] and track_id not in picked:
                label = (f"{names.loc[track_id, 'artist']} - "
                         f"{names.loc[track_id, 'song']} ({wanted})")
                picked[track_id] = label
                break

    chosen = {}
    for track_id in picked:
        path = lyrics_dir / (track_id + ".txt")
        if path.exists():
            chosen[picked[track_id]] = (
                path.read_text(encoding="utf-8", errors="replace"),
                sorted(lookup[track_id]),
            )
    return chosen


st.set_page_config(page_title="Social tags from lyrics", layout="wide")
st.title("Predicting Social Tags from Song Lyrics")
bundle = model()
cuts, terms, scores = tables()
st.caption(f"Logistic regression on TF-IDF, {bundle['terms']:,} terms, fitted on "
           f"{bundle['songs']:,} training songs, predicting {len(bundle['tags'])} "
           f"Last.fm tags. Trained on the random split.")

ready = examples()
left, right = st.columns([3, 2])
with left:
    st.subheader("A song")
    actual = []
    start = ""
    if ready:
        pick = st.selectbox("Pick a held-out song, or clear the box and paste your own",
                            ["(type my own)"] + sorted(ready))
        if pick != "(type my own)":
            start, actual = ready[pick]
    else:
        st.info("Unzip music4all-en to the repo root to get the held-out examples.")

    words = st.text_area("Lyrics", value=start, height=320)

with right:
    st.subheader("What the model says")
    if not words.strip():
        st.write("Paste some lyrics to see the five tags it scores highest.")
    else:
        found = tagger.rank(bundle, words, limit=5)
        rows = []
        for tag, chance in found:
            tuned = float(cuts.loc[tag, "tuned_cut"])
            rows.append({
                "tag": tag,
                "score": round(chance, 3),
                "its tuned cut": tuned,
                "clears it": "yes" if chance >= tuned else "no",
                "validation F1": scores.loc[tag, "f1"],
            })

        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, width="stretch")
        st.bar_chart(table.set_index("tag")["score"])
        if actual:
            inside = [t for t in actual if t in bundle["tags"]]
            hits = [t for t, _ in found if t in actual]
            st.write(f"Its real tags inside the fifty: {', '.join(inside) or 'none'}")
            st.write(f"Caught in the top five: {', '.join(hits) or 'none'}")
            st.caption(f"It carries {len(actual)} tags in all, so most of what a "
                       f"listener wrote is outside the fifty this model predicts.")

st.divider()
st.subheader("The words behind each tag")
st.caption("The highest weighted terms per tag, from the advanced indicator. None of "
           "them turned out to be an artist name.")
choice = st.selectbox("Tag", bundle["tags"])
seen = terms[terms["tag"] == choice].sort_values("rank")
one, two = st.columns([2, 1])
with one:
    st.dataframe(seen[["rank", "term", "weight"]], hide_index=True,
                 width="stretch")

with two:
    st.metric("validation F1", f"{scores.loc[choice, 'f1']:.3f}")
    st.metric("validation support", int(scores.loc[choice, "support"]))
    st.metric("tuned cut", f"{float(cuts.loc[choice, 'tuned_cut']):.2f}")
    st.caption(f"A single cut for every tag would use "
               f"{float(cuts.loc[choice, 'global_cut']):.2f}, scoring "
               f"{cuts.loc[choice, 'f1_global']:.3f} against "
               f"{cuts.loc[choice, 'f1_tuned']:.3f} here.")
