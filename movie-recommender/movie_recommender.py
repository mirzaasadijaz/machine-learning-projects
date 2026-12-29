"""Content-based movie recommendations from MovieLens genres and tags.

Usage:
    python movie_recommender.py title "Toy Story (1995)"
    python movie_recommender.py keywords "space opera"
    python movie_recommender.py search "star wars"
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ZIP = PROJECT_DIR / "dataset.zip"
CLEANED_FILE = PROJECT_DIR / "cleaned_movies.csv"
RESULT_COLUMNS = ["title", "content", "rating", "similarity"]
NO_GENRES = "(no genres listed)"


def load_raw_table(name: str, zip_path: str | Path = DATASET_ZIP) -> pd.DataFrame:
    """Read one MovieLens table (movies, tags, ratings or links) straight from the zip."""
    with zipfile.ZipFile(zip_path) as archive, archive.open(f"dataset/{name}.csv") as file:
        return pd.read_csv(file)


def build_cleaned_movies(
    movies: pd.DataFrame, tags: pd.DataFrame, ratings: pd.DataFrame, links: pd.DataFrame
) -> pd.DataFrame:
    """Return one row per movie with its mean rating and a genres-plus-tags text field.

    Tags and ratings are aggregated before joining, so rows are never multiplied.
    """
    tag_text = tags.groupby("movieId")["tag"].agg(lambda x: " ".join(sorted(set(x.astype(str)))))
    mean_rating = ratings.groupby("movieId")["rating"].mean().round(2)

    df = movies.merge(links, on="movieId", how="left").sort_values("movieId", ignore_index=True)
    genres = df["genres"].fillna("").str.replace("|", " ", regex=False)
    df["rating"] = df["movieId"].map(mean_rating)
    df["content"] = genres + " " + df["movieId"].map(tag_text).fillna("")
    return df[["movieId", "title", "rating", "imdbId", "tmdbId", "content"]]


class MovieRecommendationSystem:
    """TF-IDF and cosine-similarity recommender.

    Similarities are computed per query, which avoids holding a dense
    movies-by-movies matrix (about 0.76 GB for this dataset) in memory.
    """

    def __init__(self, movies: pd.DataFrame | str | Path = CLEANED_FILE) -> None:
        if not isinstance(movies, pd.DataFrame):
            movies = pd.read_csv(movies)
        self.movies = movies.reset_index(drop=True).copy()
        self.movies["content"] = (
            self.movies["content"].fillna("").str.replace(NO_GENRES, "", regex=False).str.strip()
        )
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=10000, ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies["content"])

    def _find(self, title: str) -> int:
        """Return the row of an exact title, ignoring case. Raise KeyError if absent."""
        matches = np.flatnonzero(self.movies["title"].str.casefold() == title.strip().casefold())
        if len(matches) == 0:
            suggestions = self.search_movies(title, max_results=5)["title"].tolist()
            hint = f" Did you mean one of {suggestions}?" if suggestions else ""
            raise KeyError(f"Movie '{title}' not found.{hint}")
        # A few MovieLens titles appear twice; use the entry with the most content.
        return int(max(matches, key=lambda i: len(self.movies.at[i, "content"])))

    def _rank(self, scores: np.ndarray, top_n: int, min_score: float = 0.0) -> pd.DataFrame:
        """Sort by similarity, then mean rating, then title."""
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        ranked = self.movies.assign(similarity=scores)
        ranked = ranked[ranked["similarity"] > min_score]
        ranked = ranked.sort_values(
            ["similarity", "rating", "title"], ascending=[False, False, True]
        )
        return ranked[RESULT_COLUMNS].head(top_n)

    def _title_scores(self, index: int) -> np.ndarray:
        scores = linear_kernel(self.tfidf_matrix[index], self.tfidf_matrix).ravel().round(9)
        scores[index] = 0.0  # never recommend the query movie itself
        return scores

    def _keyword_scores(self, keywords: str) -> np.ndarray:
        if not keywords.strip():
            raise ValueError("Provide at least one keyword, for example 'romantic comedy'")
        return linear_kernel(self.tfidf.transform([keywords]), self.tfidf_matrix).ravel().round(9)

    def recommend_by_title(self, title: str, top_n: int = 5) -> pd.DataFrame:
        """Return the movies most similar to ``title``."""
        return self._rank(self._title_scores(self._find(title)), top_n)

    def recommend_by_keywords(self, keywords: str, top_n: int = 5) -> pd.DataFrame:
        """Return the movies matching free-text keywords (empty when nothing matches)."""
        return self._rank(self._keyword_scores(keywords), top_n, min_score=0.1)

    def recommend_hybrid(self, title: str, keywords: str, top_n: int = 5) -> pd.DataFrame:
        """Rank by the average of title similarity and keyword similarity."""
        index = self._find(title)
        scores = (self._title_scores(index) + self._keyword_scores(keywords)) / 2
        scores[index] = 0.0
        return self._rank(scores, top_n)

    def get_movie_info(self, title: str) -> dict[str, object]:
        """Return the title, content text and mean rating of one movie."""
        return self.movies.loc[self._find(title), ["title", "content", "rating"]].to_dict()

    def search_movies(self, query: str, max_results: int = 10) -> pd.DataFrame:
        """Return movies whose title contains ``query`` (plain text, any case)."""
        mask = self.movies["title"].str.contains(query.strip(), case=False, na=False, regex=False)
        return self.movies.loc[mask, ["title", "content", "rating"]].head(max_results)


def evaluate_recommender(
    recommender: MovieRecommendationSystem,
    ratings: pd.DataFrame,
    top_n: int = 10,
    liked_threshold: float = 4.0,
) -> pd.DataFrame:
    """Compare content-based, popularity and random recommendations.

    For each user, one randomly chosen liked movie is the query and the user's other
    liked movies are the relevant items. Popularity excludes the user's own ratings.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    row_of = pd.Series(recommender.movies.index, index=recommender.movies["movieId"])
    ratings = ratings.assign(row=ratings["movieId"].map(row_of)).dropna(subset=["row"])
    ratings["row"] = ratings["row"].astype(int)
    n_movies = len(recommender.movies)
    popularity = np.bincount(ratings["row"], minlength=n_movies)
    mean_rating = recommender.movies["rating"].fillna(0).to_numpy()

    results: dict[str, list[tuple[float, float]]] = {"Content-based": [], "Popularity": [], "Random": []}
    for _, user in ratings.groupby("userId"):
        liked = user.loc[user["rating"] >= liked_threshold, "row"].to_numpy()
        if len(liked) < 2:
            continue
        query = int(rng.choice(liked))
        relevant = np.setdiff1d(liked, [query])
        others = popularity.copy()
        others[user["row"]] -= 1
        scores = {
            "Content-based": np.lexsort((-mean_rating, -recommender._title_scores(query))),
            "Popularity": np.argsort(-others, kind="stable"),
            "Random": rng.permutation(n_movies),
        }
        for name, order in scores.items():
            top = order[order != query][:top_n]
            hits = np.isin(top, relevant).sum()
            results[name].append((hits / top_n, float(hits > 0)))

    return pd.DataFrame(
        {name: np.mean(values, axis=0) for name, values in results.items()},
        index=[f"precision@{top_n}", f"hit_rate@{top_n}"],
    ).T.assign(users=len(results["Random"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Content-based movie recommender (educational)")
    parser.add_argument("mode", choices=["title", "keywords", "search"])
    parser.add_argument("query")
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args(argv)

    recommender = MovieRecommendationSystem()
    actions = {
        "title": recommender.recommend_by_title,
        "keywords": recommender.recommend_by_keywords,
        "search": recommender.search_movies,
    }
    try:
        result = actions[args.mode](args.query, args.top_n)
    except (KeyError, ValueError) as error:
        parser.error(str(error.args[0]))
    print(result.to_string(index=False) if len(result) else "No matching movies found.")


if __name__ == "__main__":
    main()
