"""Category scores and figures (Maki).

Puts each of the 50 tags in a category, compares lyrics and audio F1 by
category, and makes the two figures for the report.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Hand labelled tags. Any tag that is not listed here is counted as "genre"
# (39 of the 50 tags), so the small categories only have 1 or 2 tags each.
TAG_CATEGORIES = {
    "60s": "era", "70s": "era", "80s": "era", "90s": "era",
    "british": "place",
    "female vocalists": "performer", "singer-songwriter": "performer",
    "acoustic": "sound/mood", "lo-fi": "sound/mood",
    "cover": "non-musical", "fip": "non-musical",
}

CATEGORY_COLORS = {
    "genre": "#1f77b4",
    "era": "#ff7f0e",
    "place": "#2ca02c",
    "performer": "#9467bd",
    "sound/mood": "#d62728",
    "non-musical": "#7f7f7f",
}


def assign_category(tag_name):
    if tag_name in TAG_CATEGORIES:
        return TAG_CATEGORIES[tag_name]
    return "genre"


def main():
    repo_root = Path(__file__).resolve().parent
    processed_dir = repo_root / "data" / "processed"
    audio_dir = repo_root / "results" / "audio"
    figures_dir = repo_root / "figs"
    figures_dir.mkdir(parents=True, exist_ok=True)

    category_rows = []
    artist_merged = None

    # number of validation songs in each split (used for prevalence)
    for split_name, valid_size in [("random", 12421), ("artist", 12424)]:
        # lyrics results come from Tan's per tag thresholds table
        lyrics_frame = pd.read_csv(processed_dir / ("per_tag_thresholds_" + split_name + ".csv"))
        # audio results come from audio_comparison.py (tuned, validation)
        audio_frame = pd.read_csv(audio_dir / ("audio_per_tag_n50_" + split_name + "_valid_tuned.csv"))
        # drop the micro and macro rows, we only want the 50 tags here
        audio_frame = audio_frame[~audio_frame["tag"].isin(["micro", "macro"])]

        merged = lyrics_frame.merge(
            audio_frame[["tag", "f1", "ap"]],
            on="tag",
            how="inner",
        ).rename(columns={"f1_tuned": "lyrics_f1", "f1": "audio_f1"})

        merged["category"] = merged["tag"].apply(assign_category)
        merged["prevalence"] = merged["support"] / valid_size
        merged.to_csv(audio_dir / ("compare_tuned_n50_" + split_name + ".csv"), index=False)

        # average f1 for each category
        grouped = (
            merged.groupby("category", as_index=False)
            .agg(
                tags=("tag", "count"),
                lyrics_f1=("lyrics_f1", "mean"),
                audio_f1=("audio_f1", "mean"),
            )
        )
        grouped.insert(0, "split", split_name)
        category_rows.append(grouped)

        # keep the artist split for the figures
        if split_name == "artist":
            artist_merged = merged

    category_summary = pd.concat(category_rows, ignore_index=True)
    category_summary.to_csv(repo_root / "results" / "category_scores_n50.csv", index=False)

    # Figure 1: per tag F1, lyrics vs audio (artist disjoint split)
    sorted_frame = artist_merged.sort_values("lyrics_f1", ascending=True)
    y_positions = np.arange(len(sorted_frame))
    bar_height = 0.4

    fig, ax = plt.subplots(figsize=(7.5, 10.5))
    ax.barh(y_positions + bar_height / 2, sorted_frame["lyrics_f1"], height=bar_height,
            label="Lyrics (TF-IDF LogReg)", color="#1f77b4")
    ax.barh(y_positions - bar_height / 2, sorted_frame["audio_f1"], height=bar_height,
            label="Audio (6 Spotify features)", color="#ff7f0e")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(sorted_frame["tag"], fontsize=8)
    ax.set_xlabel("Tuned Validation F1 (Artist-Disjoint Split)")
    ax.set_title("Per-Tag F1: Lyrics vs. Audio at N=50")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "per_tag_f1.pdf")
    plt.close(fig)

    # Figure 2: lyrics F1 against how common the tag is, coloured by category
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for category, group in artist_merged.groupby("category"):
        ax.scatter(
            group["prevalence"],
            group["lyrics_f1"],
            label=category,
            color=CATEGORY_COLORS[category],
            s=45,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.5,
        )

    # only label a few tags so the plot doesn't get messy
    for tag_to_label in ["rap", "hip-hop", "rock", "pop", "death metal", "fip", "lo-fi", "cover", "acoustic"]:
        row = artist_merged[artist_merged["tag"] == tag_to_label]
        if not row.empty:
            ax.annotate(
                tag_to_label,
                (row["prevalence"].iloc[0], row["lyrics_f1"].iloc[0]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7.5,
            )

    ax.set_xscale("log")
    ax.set_xticks([0.02, 0.05, 0.1, 0.2])
    ax.set_xticklabels(["2%", "5%", "10%", "20%"])
    ax.minorticks_off()
    ax.set_xlabel("Validation Tag Prevalence (log scale)")
    ax.set_ylabel("Lyrics Tuned F1 (Artist-Disjoint)")
    ax.set_title("Lyrics F1 vs. Tag Prevalence by Category (N=50)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "f1_vs_prevalence.pdf")
    plt.close(fig)

    print("Saved category table and figures to " + str(figures_dir))


if __name__ == "__main__":
    main()