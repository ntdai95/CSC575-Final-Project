"""Evaluation module (Maki). Scores multi-label tag predictions.

Input format (agreed with Tan):
    Y_true  : (n_songs, n_tags) array of 0/1, columns in the same order as `tags`
    Y_pred  : (n_songs, n_tags) array of 0/1 hard predictions
    Y_score : (n_songs, n_tags) float scores (predict_proba or decision_function), optional
    tags    : list of tag names, e.g. shared_vocabulary_50.csv["tag"]
    groups  : artist for each song, only needed for the artist bootstrap
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def per_tag_report(Y_true, Y_pred, tags, Y_score=None):
    """One row per tag (precision, recall, f1, support, label_accuracy, ap),
    then a 'micro' row and a 'macro' row at the bottom.

    A tag with no positives in Y_true can't get an ap (it's undefined), so its ap
    is NaN and it is skipped when we average ap for the macro row.
    """
    Y_true = np.asarray(Y_true)
    Y_pred = np.asarray(Y_pred)

    # average=None gives one number per tag. zero_division=0 means a tag that
    # is never predicted gets precision 0 instead of an error.
    p, r, f, s = precision_recall_fscore_support(
        Y_true, Y_pred, average=None, zero_division=0)

    # label accuracy = fraction of songs where we got this tag right (yes or no)
    acc = (Y_true == Y_pred).mean(axis=0)

    df = pd.DataFrame({"tag": list(tags), "precision": p, "recall": r, "f1": f,
                       "support": s.astype(int), "label_accuracy": acc})

    if Y_score is not None:
        Y_score = np.asarray(Y_score)
        ap_list = []
        for j in range(len(tags)):
            if Y_true[:, j].any():
                ap_list.append(average_precision_score(Y_true[:, j], Y_score[:, j]))
            else:
                ap_list.append(np.nan)
        df["ap"] = ap_list

    # micro pools every (song, tag) decision, macro averages the per-tag scores
    micro = precision_recall_fscore_support(
        Y_true, Y_pred, average="micro", zero_division=0)[:3]
    macro = precision_recall_fscore_support(
        Y_true, Y_pred, average="macro", zero_division=0)[:3]

    # note: support in these two rows is the total number of positives
    micro_row = dict(tag="micro", precision=micro[0], recall=micro[1], f1=micro[2],
                     support=int(Y_true.sum()), label_accuracy=acc.mean())
    macro_row = dict(tag="macro", precision=macro[0], recall=macro[1], f1=macro[2],
                     support=int(Y_true.sum()), label_accuracy=acc.mean())

    if Y_score is not None:
        micro_row["ap"] = average_precision_score(Y_true, Y_score, average="micro")
        macro_row["ap"] = np.nanmean(df["ap"])

    totals = [micro_row, macro_row]
    return pd.concat([df, pd.DataFrame(totals)], ignore_index=True)


def save_report(report, path):
    report.to_csv(path, index=False)


def _macro_f1(Y_true, Y_pred):
    # [2] is the f1 value out of (precision, recall, f1, support)
    return precision_recall_fscore_support(
        Y_true, Y_pred, average="macro", zero_division=0)[2]


def bootstrap_compare(Y_true, pred_a, pred_b, n_boot=1000, groups=None,
                      metric=_macro_f1, seed=0, alpha=0.05):
    """95% bootstrap interval for metric(A) - metric(B).

    A and B are scored on the SAME resampled songs each time (paired), so the
    difference isn't just luck of which songs got picked.
    groups=None   -> resample songs
    groups=artist -> resample whole artists (clustered bootstrap), because songs
                     by the same artist aren't independent.
    Returns a dict with diff, lo, hi and excludes_zero.
    """
    Y_true = np.asarray(Y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)

    rng = np.random.default_rng(seed)
    n = len(Y_true)

    if groups is not None:
        # for each artist, the row numbers of their songs
        codes, uniq = pd.factorize(np.asarray(groups))
        members = []
        for k in range(len(uniq)):
            members.append(np.flatnonzero(codes == k))

    diffs = np.empty(n_boot)
    for b in range(n_boot):
        if groups is None:
            # pick n songs with replacement
            idx = rng.integers(0, n, n)
        else:
            # pick artists with replacement, then take all of their songs
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[k] for k in pick])
        score_a = metric(Y_true[idx], pred_a[idx])
        score_b = metric(Y_true[idx], pred_b[idx])
        diffs[b] = score_a - score_b

    # the 2.5th and 97.5th percentiles of the differences are the 95% interval
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    # diff is on the original data (not resampled)
    diff = metric(Y_true, pred_a) - metric(Y_true, pred_b)
    return dict(diff=diff, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0))


def ci_widening(Y_true, pred_a, pred_b, groups, **kw):
    """Advanced item: how much wider is the artist-clustered interval
    compared to the normal song-level one?"""
    song = bootstrap_compare(Y_true, pred_a, pred_b, **kw)
    artist = bootstrap_compare(Y_true, pred_a, pred_b, groups=groups, **kw)

    song_width = song["hi"] - song["lo"]
    artist_width = artist["hi"] - artist["lo"]
    return dict(song_width=song_width, artist_width=artist_width,
                ratio=artist_width / song_width)