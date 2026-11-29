import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds
import os


folder_path = os.path.dirname(__file__)

ratings_file_path = os.path.join(folder_path, "ratings.csv")

ratings_data = pd.read_csv(ratings_file_path)

print("First rows of the dataset:")
print(ratings_data.head())

print("\nDataset information:")
ratings_data.info()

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


ratings_matrix = ratings_matrix.dropna(thresh=50, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=50, axis=1)

print("\nRatings matrix after filtering:")
print(ratings_matrix.shape)

print("Number of users after filtering:", ratings_matrix.shape[0])
print("Number of movies after filtering:", ratings_matrix.shape[1])


ratings_matrix_filled = ratings_matrix.fillna(2.5)

ratings_array = ratings_matrix_filled.values

user_ratings_mean = np.mean(ratings_array, axis=1)

ratings_array_centered = ratings_array - user_ratings_mean.reshape(-1, 1)


left_singular_vectors, singular_values, right_singular_vectors_transposed = svds(
    ratings_array_centered,
    k=3
)


print("\nMatrix U:")
print(left_singular_vectors.shape)

print("\nSingular values:")
print(singular_values)

print("\nMatrix VT:")
print(right_singular_vectors_transposed.shape)


figure = plt.figure(figsize=(10, 7))
axes = figure.add_subplot(111, projection="3d")

axes.scatter(
    left_singular_vectors[:20, 0],
    left_singular_vectors[:20, 1],
    left_singular_vectors[:20, 2]
)

axes.set_title("Users")
axes.set_xlabel("Feature 1")
axes.set_ylabel("Feature 2")
axes.set_zlabel("Feature 3")

plt.show()


movies_coordinates = right_singular_vectors_transposed.T

figure = plt.figure(figsize=(10, 7))
axes = figure.add_subplot(111, projection="3d")

axes.scatter(
    movies_coordinates[:20, 0],
    movies_coordinates[:20, 1],
    movies_coordinates[:20, 2]
)

axes.set_title("Movies")
axes.set_xlabel("Feature 1")
axes.set_ylabel("Feature 2")
axes.set_zlabel("Feature 3")

plt.show()
