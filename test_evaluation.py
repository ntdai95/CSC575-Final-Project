"""Sanity checks for evaluation.py using fake data. Run: python test_evaluation.py"""
import numpy as np
from sklearn.metrics import f1_score
from evaluation import per_tag_report, bootstrap_compare, ci_widening

rng = np.random.default_rng(1)
n, k = 2000, 5
tags = ["t" + str(i) for i in range(k)]

# 5 fake tags, from common (40%) down to very rare (1%)
prev = np.array([0.4, 0.2, 0.1, 0.03, 0.01])
Y = (rng.random((n, k)) < prev).astype(int)

good = np.clip(Y + rng.normal(0, 0.4, Y.shape), 0, 1)   # scores that carry information
bad = rng.random((n, k))                                 # random scores
pred_good = (good > 0.5).astype(int)
pred_bad = (bad > 0.5).astype(int)

# 1. macro f1 from my report should equal sklearn's, and support = column sums
rep = per_tag_report(Y, pred_good, tags, good)
mine = rep.loc[rep.tag == "macro", "f1"].item()
theirs = f1_score(Y, pred_good, average="macro")
assert abs(mine - theirs) < 1e-12
assert (rep.loc[:k - 1, "support"].values == Y.sum(0)).all()

# 2. rare tag: always predicting 0 has high accuracy but f1 = 0
zero = np.zeros_like(Y)
r0 = per_tag_report(Y, zero, tags)
assert r0.label_accuracy[k - 1] > 0.98
assert r0.f1[k - 1] == 0

# 3. ap of random scores should be close to the prevalence (0.4 for tag 0),
#    and ap of informative scores should be much higher
assert rep.ap[0] > 0.9
rep_bad = per_tag_report(Y, pred_bad, tags, bad)
assert abs(rep_bad.ap[0] - 0.4) < 0.05

# 4. bootstrap: a clearly better classifier should exclude 0,
#    comparing a classifier with itself should not
assert bootstrap_compare(Y, pred_good, pred_bad, 300)["excludes_zero"]
assert not bootstrap_compare(Y, pred_good, pred_good, 300)["excludes_zero"]

# 5. interval should get narrower with more test songs
widths = []
for m in (250, 1000, 2000):
    r = bootstrap_compare(Y[:m], pred_good[:m], pred_bad[:m], 300)
    widths.append(r["hi"] - r["lo"])
assert widths[0] > widths[1] > widths[2], widths

# 6. artist bootstrap should be wider when songs from one artist are alike.
#    Here each fake artist flips the same labels for all of their songs.
art = rng.integers(0, 100, n)
Yc = Y.copy()
noise = rng.random((100, k)) < 0.3
Yc = np.where(noise[art], 1 - Yc, Yc)
cw = ci_widening(Yc, pred_good, pred_bad, art, n_boot=300)

print("widths", widths, "clustered ratio", round(cw["ratio"], 2))
assert cw["ratio"] > 1
print("all checks passed")
