# Content-Based Movie Recommender

Recommends movies whose genres and tags resemble a given movie or a set of keywords, using TF-IDF and cosine similarity.

> **Educational experiment.** The evaluation below shows that a simple popularity list predicts user preferences much better.

## Files

| File | Purpose |
|---|---|
| `cleaned_data.ipynb` | Part 1: explore MovieLens and build `cleaned_movies.csv` |
| `movie_recommendation.ipynb` | Part 2: recommendations and evaluation |
| `movie_recommender.py` | Reusable data preparation, recommender, evaluation and command line |
| `dataset.zip` | MovieLens ml-latest-small, read directly by the code |
| `cleaned_movies.csv` | One row per movie: title, mean rating, ids and content text |

## How it works

1. Genres and user tags are joined into one `content` text per movie.
2. `TfidfVectorizer` turns each text into a vector over single words and word pairs.
3. Movies are ranked by cosine similarity, then by mean rating, then by title.

| Method | Input |
|---|---|
| `recommend_by_title` | An exact title, in any letter case |
| `recommend_by_keywords` | Free text, such as `space opera` |
| `recommend_hybrid` | Both; scores are averaged |
| `search_movies` | Part of a title |

## Results

For each of 608 users, one randomly chosen liked movie (rated 4.0 or higher) is the query, and the user's other liked movies are the relevant items.

| Method | Precision@10 | Hit rate@10 |
|---|---|---|
| Popularity (most-rated movies) | 0.332 | 0.829 |
| **Content-based (this project)** | **0.031** | **0.211** |
| Random | 0.009 | 0.084 |

Genres and tags carry some signal, but far less than popularity. This kind of offline test favours popular movies, because users can only like what they have rated.

## Usage

Install the dependencies from the [repository root](../README.md#installation), then run from this folder:

```bash
python movie_recommender.py title "Toy Story (1995)"
python movie_recommender.py keywords "space opera"
python movie_recommender.py search "star wars"
```

Run `cleaned_data.ipynb` only if you want to rebuild `cleaned_movies.csv`.

## Limitations

- Only 16% of the movies have tags. The rest are described by genres alone, so many scores are tied.
- Ties are broken by mean rating, which favours obscure movies with one or two high ratings.
- Recommendations depend on a query, not on a user's history.

## Data source and terms

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

The dataset may not be used commercially without permission from GroupLens, and any redistribution must keep the same terms. The full terms are in `dataset/README.txt` inside `dataset.zip`.
