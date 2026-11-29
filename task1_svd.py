import numpy as np


def find_orthogonal_vector(existing_vectors, size):
    for i in range(size):
        new_vector = np.zeros(size)
        new_vector[i] = 1

        for vector in existing_vectors:
            new_vector = new_vector - np.dot(new_vector, vector) * vector

        vector_length = np.linalg.norm(new_vector)

        if vector_length > 0.0000001:
            new_vector = new_vector / vector_length
            return new_vector

    return None


def svd_decomposition(matrix):
    matrix = np.array(matrix, dtype=float)

    rows = matrix.shape[0]
    columns = matrix.shape[1]

    number_of_values = min(rows, columns)

    matrix_transposed = matrix.T
    multiplied_matrix = np.dot(matrix_transposed, matrix)

    eigenvalues, eigenvectors = np.linalg.eigh(multiplied_matrix)

    sorted_indexes = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[sorted_indexes]
    eigenvectors = eigenvectors[:, sorted_indexes]

    singular_values = np.sqrt(np.maximum(eigenvalues[:number_of_values], 0))

    V = eigenvectors[:, :number_of_values]

    U = np.zeros((rows, number_of_values))

    for i in range(number_of_values):
        if singular_values[i] > 0.0000001:
            U[:, i] = np.dot(matrix, V[:, i]) / singular_values[i]

    existing_vectors = []

    for i in range(number_of_values):
        if singular_values[i] > 0.0000001:
            existing_vectors.append(U[:, i])

    for i in range(number_of_values):
        if singular_values[i] <= 0.0000001:
            new_vector = find_orthogonal_vector(existing_vectors, rows)
            U[:, i] = new_vector
            existing_vectors.append(new_vector)

    sigma = np.zeros((number_of_values, number_of_values))

    for i in range(number_of_values):
        sigma[i, i] = singular_values[i]

    VT = V.T

    return U, sigma, VT


matrix = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

U, sigma, VT = svd_decomposition(matrix)

reconstructed_matrix = np.dot(np.dot(U, sigma), VT)

print("Original matrix:")
print(matrix)

print("\nMatrix U:")
print(U)

print("\nMatrix Sigma:")
print(sigma)

print("\nMatrix VT:")
print(VT)

print("\nReconstructed matrix:")
print(reconstructed_matrix)

print("\nIs the decomposition correct?")
print(np.allclose(matrix, reconstructed_matrix))
