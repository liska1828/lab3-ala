import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
import os


folder_path = os.path.dirname(__file__)

ratings_file_path = os.path.join(folder_path, "ratings.csv")
movies_file_path = os.path.join(folder_path, "movies.csv")

ratings_data = pd.read_csv(ratings_file_path)
movies_data = pd.read_csv(movies_file_path)


print("First rows of ratings:")
print(ratings_data.head())

print("\nNumber of ratings:", len(ratings_data))
print("Number of users:", ratings_data["userId"].nunique())
print("Number of movies:", ratings_data["movieId"].nunique())


ratings_matrix = ratings_data.pivot(
    index="userId",
    columns="movieId",
    values="rating"
)

print("\nOriginal ratings matrix:")
print(ratings_matrix.shape)


ratings_matrix = ratings_matrix.dropna(thresh=10, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=20, axis=1)

print("\nRatings matrix after filtering:")
print(ratings_matrix.shape)


original_ratings_matrix = ratings_matrix.copy()

ratings_matrix_filled = ratings_matrix.fillna(2.5)

ratings_array = ratings_matrix_filled.values

user_ratings_mean = np.mean(ratings_array, axis=1)

ratings_array_centered = ratings_array - user_ratings_mean.reshape(-1, 1)


k_values = [3, 10, 20]

for k in k_values:

    left_singular_vectors, singular_values, right_singular_vectors_transposed = svds(
        ratings_array_centered,
        k=k
    )

    sigma = np.diag(singular_values)

    predicted_ratings = np.dot(
        np.dot(left_singular_vectors, sigma),
        right_singular_vectors_transposed
    )

    predicted_ratings = predicted_ratings + user_ratings_mean.reshape(-1, 1)

    predicted_ratings_matrix = pd.DataFrame(
        predicted_ratings,
        columns=ratings_matrix.columns,
        index=ratings_matrix.index
    )

    actual_values = original_ratings_matrix.values
    predicted_values = predicted_ratings_matrix.values

    existing_ratings = ~np.isnan(actual_values)

    difference = actual_values[existing_ratings] - predicted_values[existing_ratings]

    mean_squared_error = np.mean(difference ** 2)
    root_mean_squared_error = np.sqrt(mean_squared_error)

    print("\nResults for k =", k)
    print("Mean squared error:", mean_squared_error)
    print("Root mean squared error:", root_mean_squared_error)


k = 20

left_singular_vectors, singular_values, right_singular_vectors_transposed = svds(
    ratings_array_centered,
    k=k
)

sigma = np.diag(singular_values)

predicted_ratings = np.dot(
    np.dot(left_singular_vectors, sigma),
    right_singular_vectors_transposed
)

predicted_ratings = predicted_ratings + user_ratings_mean.reshape(-1, 1)


predicted_ratings_matrix = pd.DataFrame(
    predicted_ratings,
    columns=ratings_matrix.columns,
    index=ratings_matrix.index
)

print("\nPredicted ratings matrix:")
print(predicted_ratings_matrix.head())


predicted_ratings_only = predicted_ratings_matrix.where(
    original_ratings_matrix.isna()
)

print("\nOnly predicted ratings:")
print(predicted_ratings_only.head())


def recommend_movies(user_id):

    if user_id not in predicted_ratings_only.index:
        print("User not found.")
        return

    user_predictions = predicted_ratings_only.loc[user_id]

    recommended_ratings = user_predictions.dropna()

    recommended_ratings = recommended_ratings.sort_values(
        ascending=False
    )

    recommended_ratings = recommended_ratings.head(10)

    recommended_movies = pd.DataFrame({
        "movieId": recommended_ratings.index,
        "predicted_rating": recommended_ratings.values
    })

    recommended_movies = recommended_movies.merge(
        movies_data,
        on="movieId"
    )

    recommended_movies = recommended_movies[
        ["movieId", "title", "genres", "predicted_rating"]
    ]

    print("\nRecommended movies for user", user_id)
    print(recommended_movies.to_string(index=False))


recommend_movies(1)
recommend_movies(2)
recommend_movies(3)
