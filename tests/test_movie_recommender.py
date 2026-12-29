import movie_recommender as mr
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def recommender():
    return mr.MovieRecommendationSystem()


def test_build_cleaned_movies_aggregates_without_repeating_rows():
    movies = pd.DataFrame({"movieId": [2, 1], "title": ["B", "A"], "genres": ["Drama", "Action|Comedy"]})
    tags = pd.DataFrame({"movieId": [1, 1, 1], "tag": ["fun", "fun", "cars"]})
    ratings = pd.DataFrame({"movieId": [1, 1], "rating": [3.0, 4.0]})
    links = pd.DataFrame({"movieId": [1, 2], "imdbId": [10, 20], "tmdbId": [100, 200]})

    cleaned = mr.build_cleaned_movies(movies, tags, ratings, links)

    assert cleaned["title"].tolist() == ["A", "B"]
    assert cleaned.loc[0, "content"] == "Action Comedy cars fun"
    assert cleaned.loc[0, "rating"] == 3.5
    assert pd.isna(cleaned.loc[1, "rating"])


def test_committed_table_matches_the_raw_data():
    tables = [mr.load_raw_table(name) for name in ("movies", "tags", "ratings", "links")]
    pd.testing.assert_frame_equal(mr.build_cleaned_movies(*tables), pd.read_csv(mr.CLEANED_FILE))


def test_title_recommendations_ignore_case_and_exclude_the_query(recommender):
    result = recommender.recommend_by_title("toy story (1995)", top_n=5)
    assert len(result) == 5
    assert "Toy Story (1995)" not in result["title"].tolist()
    assert result["similarity"].is_monotonic_decreasing


def test_title_shared_by_two_movies_works(recommender):
    assert (recommender.movies["title"] == "Emma (1996)").sum() == 2
    assert len(recommender.recommend_by_title("Emma (1996)")) == 5


def test_unknown_title_suggests_matches(recommender):
    with pytest.raises(KeyError, match="Toy Story 2"):
        recommender.recommend_by_title("toy story")


def test_movie_info_returns_content_and_rating(recommender):
    info = recommender.get_movie_info("Heat (1995)")
    assert info == {"title": "Heat (1995)", "content": "Action Crime Thriller", "rating": 3.95}


def test_search_treats_the_query_as_plain_text(recommender):
    assert "(500) Days of Summer (2009)" in recommender.search_movies("(500")["title"].tolist()


def test_keywords_change_the_hybrid_ranking(recommender):
    by_title = recommender.recommend_by_title("Toy Story (1995)")["title"].tolist()
    hybrid = recommender.recommend_hybrid("Toy Story (1995)", "robots")["title"].tolist()
    assert hybrid != by_title


def test_keyword_edge_cases(recommender):
    assert recommender.recommend_by_keywords("zzzzunknownword").empty
    assert recommender.recommend_by_keywords("genres listed").empty
    with pytest.raises(ValueError, match="keyword"):
        recommender.recommend_by_keywords("  ")
    with pytest.raises(ValueError, match="top_n"):
        recommender.recommend_by_keywords("action", top_n=0)
