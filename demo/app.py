import sys
from pathlib import Path
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tagger


EXAMPLE_TAGS = ["rap", "hip-hop", "death metal", "country", "80s", "shoegaze",
                "dream pop", "jazz"]


@st.cache_resource
def model(learner, split):
    return tagger.load(learner, split)


@st.cache_data
def words_for(learner, split, tag):
    return tagger.top_terms(model(learner, split), tag)


@st.cache_data
def examples(split):
    lyrics_dir = tagger.PROJECT / "music4all-en" / "lyrics"
    information = tagger.PROJECT / "music4all-en" / "id_information.csv"
    if not lyrics_dir.exists() or not information.exists():
        return {}

    splits = pd.read_csv(tagger.PROCESSED / "splits.csv", dtype={"id": str})
    tags_frame = pd.read_csv(tagger.PROCESSED / "tags_normalised.csv", dtype={"id": str})
    names = pd.read_csv(information, sep="\t", dtype={"id": str}).set_index("id")
    # Test rows only, so nothing the demo is asked about was fitted on.
    held = set(splits[splits[tagger.SPLITS[split]] == "test"]["id"])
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
            chosen[picked[track_id]] = path.read_text(encoding="utf-8",
                                                      errors="replace")
    return chosen


st.set_page_config(page_title="Social tags from lyrics", layout="wide")
st.title("Predicting Social Tags from Song Lyrics")
one, two = st.columns(2)
with one:
    learner = st.selectbox("Model", tagger.LEARNERS, index=1)

with two:
    split = st.selectbox("Split", list(tagger.SPLITS),
                         format_func=lambda name: {"random": "random",
                                                   "artist": "by artist"}[name])

if not tagger.ready(learner, split):
    st.error(f"No trained {learner} for the {split} split yet. "
             f"Run `python tagger.py` in the demo folder first.")
    st.stop()

bundle = model(learner, split)
st.write(f"**One {bundle['learner']} per tag, on TF-IDF word counts.** "
         f"{bundle['terms']:,} terms, fitted on {bundle['songs']:,} training songs, "
         f"predicting {len(bundle['tags'])} tags.")
st.caption("Every song goes into one of three parts: 70 percent the model learns "
           "from, 15 percent for setting the cut-offs, 15 percent kept back to "
           "test it on. random shuffles the songs first, so one artist can land "
           "in the learning part and the test part at once. by artist keeps all "
           "of an artist's songs in the same part, so every artist it is tested "
           "on is one it has never seen.")

ready = examples(split)
left, right = st.columns([3, 2])
with left:
    st.subheader("A song")
    start = ""
    if ready:
        pick = st.selectbox("Pick a song from the test part, which the model has "
                            "never seen, or clear the box and paste your own",
                            ["(type my own)"] + sorted(ready))
        if pick != "(type my own)":
            start = ready[pick]
    else:
        st.info("Unzip music4all-en to the repo root to get the example songs.")

    words = st.text_area("Lyrics", value=start, height=320)

with right:
    st.subheader("What the model says")
    if not words.strip():
        st.write("Paste some lyrics to see the five tags it scores highest.")
    else:
        found = tagger.rank(bundle, words, limit=5)
        table = pd.DataFrame([{"tag": tag, tagger.HEADING: round(value, 3)}
                              for tag, value in found])
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"How sure this {bundle['learner']} is that the tag belongs "
                   f"on this song.")
        if bundle["calibrated"]:
            st.caption("The SVM reports a distance from its boundary rather than "
                       "a chance, so each tag has a sigmoid fitted to its "
                       "validation distances to put it on the same scale. The "
                       "order of the five is untouched.")
        st.bar_chart(table.set_index("tag")[tagger.HEADING])

st.divider()
st.subheader("The words behind each tag")
pick_tag, pick_split = st.columns(2)
with pick_tag:
    choice = st.selectbox("Tag", bundle["tags"])

with pick_split:
    seen = st.selectbox("Split", list(tagger.SPLITS), key="words_split",
                        format_func=lambda name: {"random": "random",
                                                  "artist": "by artist"}[name])

st.caption("The ten words each model weights highest for this tag. Weight is how "
           "hard a word pushes: the higher it is, the more that word raises the "
           "score. The three learners measure weight differently, so compare which "
           "words they pick, not how big the numbers are.")
for column, name in zip(st.columns(len(tagger.LEARNERS)), tagger.LEARNERS):
    with column:
        st.markdown(f"**{name}**")
        if tagger.ready(name, seen):
            st.dataframe(words_for(name, seen, choice), hide_index=True,
                         width="stretch")
        else:
            st.write("Not trained yet.")

if seen == "random":
    st.caption("I read all 500 of the logistic regression words, ten for each of "
               "the fifty tags. None is an artist name.")
