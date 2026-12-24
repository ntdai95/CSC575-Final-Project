# Predicting Social Tags from Song Lyrics

![Tests](https://github.com/ntdai95/CSC575-Final-Project/actions/workflows/tests.yml/badge.svg)

This project was completed by a team of two for Music Retrieval Techniques (CSC 575) at the
University of Victoria. I built the lyrics and tag pipeline, the features, the three
classifiers, and the vocabulary and threshold study. Maki Akinkunmi built the evaluation
module, the audio descriptor comparison, and the error analysis.

- Trained 50 binary classifiers per configuration over 84,103 song lyrics, comparing Naive
  Bayes, logistic regression and a linear SVM on TF-IDF and bag of words at 20, 50 and 100
  tag vocabularies.
- Traced a near total failure of micro F1 0.067 to the default 0.5 decision threshold rather
  than the model, then tuned one cut per tag and lifted macro F1 from 0.169 to 0.233 across
  44 of 50 tags.
- Built an artist-disjoint split holding out 1,723 unseen artists, which cost only 0.011 micro
  F1 and showed the models keyed on vocabulary rather than on artist identity.

[**Final Report (PDF)**](papers/Final%20Report.pdf)

```bash
pip install -r requirements.txt
python test_evaluation.py     # the evaluation checks run on their own, no data download
python embeddings_baseline.py # the transformer baseline, needs music4all-en/ at the repo root
```

---

## Headline result

Which of the tags a listener attaches to a song can be recovered from the words of that song
alone, and how far does the answer depend on how many tags you ask for? The data is
Music4All-EN: 84,103 tracks, 11,877 artists and 14,126 distinct tags once normalised. Each tag
gets its own binary classifier, so a song can carry any number of them, and everything is
scored at vocabularies of 20, 50 and 100 tags on two splits, an ordinary random one and an
artist-disjoint one that puts no artist on both sides.

Validation scores at 50 tags. The two reference rows are the baselines the project set out to
beat, and each model sits at the cut that is best for it.

| Features | Model | Micro F1, random | Micro F1, artist-disjoint |
|---|---|---:|---:|
| Bag of words | Naive Bayes (reference) | 0.260 | 0.239 |
| TF-IDF | Naive Bayes (reference) | 0.273 | 0.267 |
| TF-IDF | Linear SVM | 0.285 | 0.262 |
| TF-IDF | Logistic regression | **0.320** | **0.309** |
| MiniLM embeddings | Logistic regression | 0.315 | 0.308 |
| 22 line statistics | Logistic regression | 0.257 | 0.250 |

How many tags you ask for moves the score far more than which learner you pick. Logistic
regression on TF-IDF, random split:

| Tags | Smallest support | Micro F1 | Macro F1 |
|---:|---:|---:|---:|
| 20 | 1,509 | 0.359 | 0.308 |
| 50 | 641 | 0.320 | 0.169 |
| 100 | 238 | 0.298 | 0.103 |

---

## What the experiments showed

**The decision threshold matters more than the model.** Logistic regression on TF-IDF scores a
micro F1 of 0.067 at the scikit-learn default cut of 0.5 and 0.320 at a cut of 0.15, from the
same fitted model. Tuning one cut per tag on validation then lifts macro F1 from 0.169 to 0.233
on the random split and from 0.149 to 0.219 on the artist-disjoint one, improving 44 and 43 of
the 50 tags. Across both splits and all three vocabulary sizes the spread between the three
learners never reaches 0.05 micro F1, so the first comparison the project ran was reading a
threshold artefact rather than a difference between models.

**The models learn vocabulary rather than artists.** The artist-disjoint split holds out 1,723
artists whose songs appear nowhere in training, and costs the best model 0.011 micro F1, 0.320
against 0.309. That holds partly because the tag list is filtered first: any tag carried by at
least 20 songs where a single artist accounts for more than half of them is dropped as
artist-dominated, and together with hand-written listener tags such as `seen live` and `albums i
own` that takes 239 tags out before any model is fitted. A second check reached the same place
from another direction, finding no artist name among the 500 top-weighted terms across the 50
tags.

**A sentence-embedding model matches the bag of words rather than beating it.** MiniLM-L6-v2
embeddings, 384 dimensions against 53,828 TF-IDF terms, reach micro F1 0.315 on the random split
and 0.308 on the artist-disjoint one, each at its own best cut, against 0.320 and 0.309 for
TF-IDF. At the shared cut of 0.15 the embeddings do look better on macro F1, 0.188 against 0.169
and 0.170 against 0.149, but that gap is calibration and not representation: give every tag its
own cut and the two land within 0.005 of each other, 0.228 against 0.233 and 0.216 against
0.219. The embeddings take 15 of the 50 tags on the random split and 22 on the artist-disjoint
one, with no tilt towards the rare tags a richer representation was meant to help. Reading only
the first 256 tokens truncates 54 percent of the songs, which is the fair objection to the
comparison, though the median song keeps 93 percent of its words.

**Tag noise sets the ceiling, not the classifier.** 13,841 of the 14,126 distinct tags carry
fewer than 100 songs. Macro F1 falls by a factor of three between 20 and 100 tags while micro F1
moves 0.06, so most of what a longer tag list adds is tags with too little signal to learn.

**Structure does not substitute for words.** The 22 line statistics from Mayer et al. [4], which
count words per line, characters per word and the ratio between them, reach 0.257 micro F1
against 0.320 for the 53,828 TF-IDF terms, and beat TF-IDF on 2 of the 19 rare tags.

**Six audio descriptors recover most of the lyrics score.** Logistic regression on the six
Spotify descriptors reaches micro F1 0.274 and 0.275, which is 86 and 89 percent of what the
lyrics models manage, and it wins on the tags that describe how a record sounds rather than what
it says.

**Naive Bayes scales linearly and the linear SVM does not.** Training time against data size
fits a power law with slope 0.96 to 1.07 for Naive Bayes and 1.58 to 1.72 for the SVM, measured
at 10, 25, 50 and 100 percent of the training rows.

### Figures

Per-tag F1 at 50 tags on the artist-disjoint split, lyrics against audio. Lyrics win on 35 of
the 50 tags, and the ones audio takes cluster on how a record sounds.

![Per-tag F1, lyrics against audio](figs/per_tag_f1.png)

F1 against how common a tag is, coloured by hand-assigned category. The relationship with
prevalence is strong but not the whole story: `rap` and `hip-hop` sit far above the trend and
`acoustic` and `lo-fi` far below it.

![F1 against tag prevalence](figs/f1_vs_prevalence.png)

Tag frequency over the whole subset, which is where the 100-song cutoff comes from.

![Tag frequency](data/processed/tag_frequency.png)

---

## How it works

- lyrics are cleaned, blank lines stripped and exact duplicates dropped, then tags are
  normalised and filtered against an exclusion list that catches both tags describing the
  listener and tags one artist dominates
- two seeded 70/15/15 splits are built, random and artist-disjoint, and both draw on one
  shared vocabulary, so the feature space never changes between them
- features are bag of words or TF-IDF, with `min_df`, `max_df` and the n-gram range swept on
  validation
- one binary classifier per tag, from Naive Bayes, logistic regression and a linear SVM
- scoring is per-tag precision, recall, F1, support and average precision, with micro and
  macro means and a 95 percent bootstrap interval on the difference between any two models,
  optionally clustered on artist so that songs by the same artist are resampled together

---

## Repository layout

| Path | What it holds |
|---|---|
| `Objective_1_Tan_Dai_Ngo.ipynb` | lyrics and tag pipeline, both splits, the shared vocabulary |
| `Objective_2_Tan_Dai_Ngo.ipynb` | features, the three classifiers, timing and line statistics |
| `Objective_3_Tan_Dai_Ngo.ipynb` | vocabulary sweep, per-tag thresholds, top-weighted terms |
| `embeddings_baseline.py` | the MiniLM sentence-embedding baseline on the same splits and tags |
| `evaluation.py` | per-tag scoring, micro and macro means, bootstrap intervals |
| `test_evaluation.py` | checks the metrics against scikit-learn and the intervals against known behaviour |
| `audio_comparison.py` | the six Spotify descriptors trained and scored on the same splits |
| `lyrics_vs_audio.py` | the two sources compared tag by tag |
| `categories_and_figures.py` | the category rubric and both figures |
| `demo/` | Streamlit front end and the model cache it builds |
| `data/processed/` | every table the notebooks write, committed so the results can be checked without running anything |
| `results/` | the audio comparison and the category tables |

Tests run on their own, with no data download:

    python test_evaluation.py

---

## Tech stack

Python 3.11, NumPy, pandas, scikit-learn, Hugging Face Transformers, PyTorch, matplotlib,
Streamlit, joblib, Jupyter.

---

## Installing and Running

Python 3.11, which is what the notebooks were run under. From the repo root:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

On macOS or Linux the second line is `source .venv/bin/activate`.

Then unzip Music4All-EN so that `music4all-en/lyrics` and the five CSVs sit at the repo
root. The subset is not in version control, since it is 84,103 songs.

The three notebooks run top to bottom and have to run in order, because objective 1
writes the splits and the tag vocabulary that the other two read out of `data/processed`.
Every table they produce is already committed, so the figures in the report can be
checked without running anything.

---

## Demo

`demo/app.py` is a small Streamlit front end for the presentation, not one of the
indicators above. It takes the lyrics of a song and shows the five tags the model scores
highest. Either split and any of the three learners can be chosen, and the examples it
offers come from the test part of whichever split is selected, so nothing it is asked
about was trained on.

Both screenshots below are the running app.

```bash
python demo/tagger.py
streamlit run demo/app.py --server.address 127.0.0.1
```

### Scoring a song the model has never seen

![Scoring a song](docs/demo/01_predict.png)

*Arch Enemy, Bury Me an Angel, held out of training on the random split. The five tags the
logistic regression scores highest are metal, heavy metal, alternative, death metal and
rock. The song's own tag is death metal, which lands fourth of fifty.*

### The words behind each tag

![The words behind each tag](docs/demo/02_terms.png)

*The ten terms each of the three learners weights most heavily for a tag, side by side.
This is the view that made the artist-name check easy to read: the models key on words
like `guitar` and `gonna try`, not on who recorded the song.*

It reads the cleaning functions straight out of `Objective_3_Tan_Dai_Ngo.ipynb` and the
settings out of the tables in `data/processed`, so the demo cannot drift away from the
work it shows. Nothing in it writes to `data/processed` or to the notebooks.

    python demo/tagger.py
    streamlit run demo/app.py --server.address 127.0.0.1

The first command fits fifty classifiers for each learner on each split, three hundred in
all, and caches them as `demo/model_*.joblib`, which are not worth committing. Give it
twenty minutes or so, since it reads the training and validation songs of both splits off
disk, and do it well before you need it. The second opens the page. It scores the five
tags rather than applying a cut because macro F1 is 0.233 with a tuned cut per tag, so a
hard threshold prints very little.

All six use TF-IDF. The SVM reports a distance from its boundary rather than a chance, so
each of its tags carries a sigmoid fitted to the validation distances, which puts it on
the same nought to one scale as the other two without changing the order.

---

## Limitations

- Every score in this README is on validation. The per-tag cuts were chosen on validation
  too, so the tuned numbers are the optimistic end of the range. Only the audio baseline was
  also scored on the held-back test part, where it moved by at most 0.003.
- One seed and one split of each kind, so the bootstrap intervals describe resampling the
  held-out songs rather than the variation that comes from refitting.
- Additive smoothing was held at one throughout. A diagnostic run at 0.01 lifted Naive Bayes
  to a micro F1 of 0.302, so the comparison between the three learners is not airtight until
  all three are tuned on equal terms.
- The embedding baseline reads the first 256 word pieces of a song, which is the sequence
  length this checkpoint was trained at. More than half of the songs are longer than that,
  though the cut typically removes under a tenth of a median song.
- The subset ships no audio, so the audio side is six Spotify descriptors rather than
  anything computed from a waveform.
- The fifty tags were chosen by how many training songs carry them, which favours neither
  lyrics nor audio but does leave the rare half of the tag list untested.

---

## Project Design Specification

- Project Title: Predicting Social Tags from Song Lyrics
- Default Project: DP1_A
- Tools: Python, Jupyter Notebook, NumPy, pandas, matplotlib, scikit-learn, NLTK
- Datasets: Music4All-EN [2], the English lyrics subset of Music4All, from
  <https://drive.google.com/file/d/1Z9GiOCju9go-TnnJA1g5mQQsNbYlblz0/view>: 84,103 tracks,
  11,877 artists, 14,507 Last.fm tags, 671 genre tags, full lyrics, and six Spotify audio
  descriptors per track. No audio clips, so everything here is text plus metadata. The data is
  not committed to this repository; download it and unzip it to `music4all-en/`
- Team: Tan Dai Ngo (data, features, models), Maki Akinkunmi (evaluation, audio, reporting)
- Approach: TF-IDF and bag-of-words features, binary relevance over Naive Bayes, logistic
  regression and a linear SVM, scored per tag at `N` = 20, 50 and 100 tags
- Splits: two seeded 70/15/15 splits, random and artist-disjoint, sharing one vocabulary

### Related Work

Turnbull et al. [6] model music and words with a multi-class Naive Bayes approach, treating
semantic annotation as one M-class problem rather than M binary one-versus-all problems, where M
is the size of the vocabulary. Binary relevance is the second of those routes and it is the one
we take, so we keep per-tag scores and tune thresholds. Levy and Sandler [3] derive a semantic
space from social tags and observe that such tags unavoidably contain a great deal of irrelevant
content, which matters because many of the 14,507 tags here describe the listener rather than
the music. The Million Song Dataset [7] set the scale of tagging research, but Music4All [2]
ships lyrics and tags together.

On lyrics, Kleedorfer et al. [8] clustered song lyrics to detect recurring topics, and Mayer et
al. [4] added rhyme and text statistics over 397 song lyrics in ten genres; we take their line
statistics but not the phoneme work. Mayer and Rauber [9] combined audio and lyrics through
classifier ensembles rather than concatenating features. Hu et al. [10] found part-of-speech
features and function words are not as good as bag-of-words for mood, and Hu and Downie [1] then
showed lyric features significantly outperformed audio spectral features in seven of 18 mood
categories, with audio ahead in one. McKay et al. [11] ranked lyrical features weakest against
audio, symbolic and cultural ones for genre. Fell and Sporleder [12] modelled style and
structure, and Tsaptsinos [13] used a hierarchical attention network on a 117-genre dataset and
a reduced 20-genre one, where the attention network won on 117 but a plain LSTM beat it on 20.
Choi et al. [14] introduced a convolutional recurrent network for music tagging. Rennie et al.
[15] document the poor assumptions of multinomial Naive Bayes on text, Fan et al. [16] describe
the LIBLINEAR solver behind our linear SVM, and the implementations come from scikit-learn [5].
None of these ask, tag by tag, which of the Last.fm tags on Music4All lyrics can predict as the
vocabulary size varies.

### Tan Dai Ngo

- Objective: Music4All lyrics and tag pipeline (Oct 30)
  - (basic) load the five CSVs and the 84,103 lyrics files, reconcile the row counts
  - (basic) clean lyrics, strip blank lines, drop exact duplicates
  - (expected) normalise tags, apply the exclusion list, build the target matrix
  - (expected) build both splits, pick the shared vocabulary, report per-tag counts
  - (advanced) compare the splits on artist coverage and lost test positives
- Objective: Features and the three classifiers (Nov 20)
  - (basic) bag-of-words plus Naive Bayes per tag, micro-F1 on validation
  - (basic) switch to TF-IDF, sweep min_df, max_df and n-gram range
  - (expected) add logistic regression and linear SVM, compare against both references
  - (expected) time training and prediction at 10, 25, 50 and 100 percent of the data
  - (advanced) add the line statistics from Mayer et al. [4], test the rare tags
- Objective: Vocabulary sweep and thresholds (Dec 4)
  - (basic) plot tag frequency, count how many of the 14,507 tags fall under 100 songs
  - (basic) per-tag table at `N` = 50, name the five best and worst tags
  - (expected) run the comparison at `N` = 20, 50 and 100, where support on the shared
    training rows runs from 9,818 songs down to 238
  - (expected) tune per-tag thresholds on validation, report the macro-F1 change
  - (advanced) extract top-weighted terms per tag, flag artist-name leakage

### Maki Akinkunmi

- Objective: Evaluation module (Nov 13)
  - (basic) write per-tag precision, recall, F1 and support scoring to CSV
  - (basic) add micro and macro averages plus label-wise accuracy
  - (expected) add average precision per tag and its macro mean
  - (expected) add a 95% bootstrap interval on the classifier comparison
  - (advanced) check how much the interval widens when clustered on artist
- Objective: Audio descriptor comparison (Nov 27)
  - (basic) load the six Spotify descriptors, report how many songs have all six
  - (basic) one-hot encode key, standardise the rest, impute the median
  - (expected) train logistic regression on the same splits, produce the per-tag table
  - (expected) compare against the lyrics models tag by tag
  - (advanced) write the category rubric, annotate `N` = 100, score by category
- Objective: Error analysis, figures and the report (Dec 4)
  - (basic) produce the per-tag F1 chart and tag frequency plot
  - (basic) read lyrics from the worst tags and describe what is missed
  - (expected) separate tag noise from model error using the top terms
  - (expected) convert the README into the ISMIR LaTeX template
  - (advanced) scatter per-tag F1 against prevalence, coloured by category

Progress report due Nov 13. Final report and presentation Dec 4. Code review, the reading
above and the presentation are shared. Stretch items if the schedule holds: classifier chains,
a sentence-embedding comparison, and words-per-minute from the `duration_ms` field. The subset
ships no audio, so spectrogram work is out of scope.

---

## References

[1] X. Hu and J. S. Downie, "When lyrics outperform audio for music mood classification: a feature analysis," ISMIR, Utrecht, 2010, pp. 619-624.

[2] I. A. P. Santana, F. Pinhelli, J. Donini, L. Catharin, R. B. Mangolin, Y. M. G. da Costa, V. D. Feltrim, and M. A. Domingues, "Music4All: a new music database and its applications," IWSSIP, Niteroi, 2020.

[3] M. Levy and M. Sandler, "A semantic space for music derived from social tags," ISMIR, Vienna, 2007.

[4] R. Mayer, R. Neumayer, and A. Rauber, "Rhyme and style features for musical genre classification by song lyrics," ISMIR, Philadelphia, 2008, pp. 337-342.

[5] F. Pedregosa et al., "Scikit-learn: machine learning in Python," J. Machine Learning Research, 12, pp. 2825-2830, 2011.

[6] D. Turnbull, L. Barrington, and G. Lanckriet, "Modeling music and words using a multi-class naive Bayes approach," ISMIR, Victoria, 2006.

[7] T. Bertin-Mahieux, D. P. W. Ellis, B. Whitman, and P. Lamere, "The million song dataset," ISMIR, Miami, 2011, pp. 591-596.

[8] F. Kleedorfer, P. Knees, and T. Pohle, "Oh oh oh whoah! Towards automatic topic detection in song lyrics," ISMIR, Philadelphia, 2008, pp. 287-292.

[9] R. Mayer and A. Rauber, "Music genre classification by ensembles of audio and lyrics features," ISMIR, Miami, 2011, pp. 675-680.

[10] X. Hu, J. S. Downie, and A. F. Ehmann, "Lyric text mining in music mood classification," ISMIR, Kobe, 2009, pp. 411-416.

[11] C. McKay, J. A. Burgoyne, J. Hockman, J. B. L. Smith, G. Vigliensoni, and I. Fujinaga, "Evaluating the genre classification performance of lyrical features relative to audio, symbolic and cultural features," ISMIR, Utrecht, 2010, pp. 213-218.

[12] M. Fell and C. Sporleder, "Lyrics-based analysis and classification of music," COLING, Dublin, 2014, pp. 620-631.

[13] A. Tsaptsinos, "Lyrics-based music genre classification using a hierarchical attention network," ISMIR, Suzhou, 2017, pp. 694-701.

[14] K. Choi, G. Fazekas, M. Sandler, and K. Cho, "Convolutional recurrent neural networks for music classification," ICASSP, New Orleans, 2017.

[15] J. D. M. Rennie, L. Shih, J. Teevan, and D. R. Karger, "Tackling the poor assumptions of naive Bayes text classifiers," ICML, Washington DC, 2003.

[16] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, and C.-J. Lin, "LIBLINEAR: a library for large linear classification," J. Machine Learning Research, 9, pp. 1871-1874, 2008.
