"""Feature schema and inductive manifold projections."""
import numpy as np
from scipy.optimize import curve_fit
from scipy.sparse import coo_matrix
from sklearn.manifold import TSNE
from sklearn.manifold import spectral_embedding
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]
SEED = 42


def landmark_rows(x, y, limit):
    if len(x) <= limit:
        return np.arange(len(x))
    # Preserve scarce labelled positives in the landmark set.
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.default_rng(SEED)
    return rng.permutation(np.r_[positive, rng.choice(negative, limit - len(positive), replace=False)])


class TSNEProjection:
    def fit(self, x, y):
        rows = landmark_rows(x, y, 2500)
        landmarks = x[rows]
        embedding = TSNE(n_components=2, perplexity=30, init="pca",
                         random_state=SEED, n_jobs=4).fit_transform(landmarks)
        self.projector = KNeighborsRegressor(n_neighbors=12, weights="distance", n_jobs=4)
        self.projector.fit(landmarks, embedding)
        return self

    def transform(self, x):
        return self.projector.predict(x)


def memberships(distances, target):
    """Set the local radius and solve the smooth k-NN bandwidth per row."""
    radius = np.min(np.where(distances > 0, distances, np.inf), axis=1)
    radius[~np.isfinite(radius)] = 0
    gaps = np.maximum(distances - radius[:, None], 0)
    low = np.full((len(distances), 1), 1e-6)
    high = np.maximum(np.max(distances, axis=1, keepdims=True) * 64, 1e-5)
    for _ in range(24):
        midpoint = (low + high) / 2
        above = np.exp(-gaps / midpoint).sum(axis=1, keepdims=True) > target
        high = np.where(above, midpoint, high)
        low = np.where(above, low, midpoint)
    return np.exp(-gaps / high)


class LandmarkUMAP:
    """CPU UMAP variant with a fuzzy landmark graph and barycentric transform."""

    def fit(self, x, y):
        landmarks = x[landmark_rows(x, y, 4000)]
        self.neighbors = NearestNeighbors(n_neighbors=15, n_jobs=4).fit(landmarks)
        distances, indices = self.neighbors.kneighbors()
        weights = memberships(distances, np.log2(indices.shape[1]))
        directed = coo_matrix((weights.ravel(),
                               (np.repeat(np.arange(len(landmarks)), indices.shape[1]), indices.ravel())),
                              shape=(len(landmarks), len(landmarks))).tocsr()
        fuzzy = (directed + directed.T - directed.multiply(directed.T)).tocoo()
        embedding = spectral_embedding(fuzzy.tocsr(), n_components=8, random_state=SEED,
                                       drop_first=True)
        span = max(float(np.max(np.abs(embedding))), 1e-9)
        embedding = np.asarray(embedding * (10 / span), dtype=np.float64, order="C")

        def similarity(distance, a, b):
            return 1 / (1 + a * distance ** (2 * b))

        grid = np.linspace(0, 3, 300)
        target = np.exp(-np.maximum(grid - .1, 0))
        a, b = curve_fit(similarity, grid, target, p0=(1, 1))[0]
        self.embedding = self._optimize(embedding, fuzzy, a, b)
        return self

    @staticmethod
    def _optimize(embedding, edges, a, b):
        rng = np.random.default_rng(SEED)
        probabilities = edges.data / edges.data.sum()
        epochs = 160
        batch_size = 2048
        for epoch in range(epochs):
            chosen = rng.choice(len(probabilities), batch_size, p=probabilities)
            source, dest = edges.row[chosen], edges.col[chosen]
            learning_rate = .85 * (1 - epoch / epochs)
            difference = embedding[source] - embedding[dest]
            square = np.maximum(np.einsum("ij,ij->i", difference, difference), 1e-8)
            attraction = -2 * a * b * square ** (b - 1) / (1 + a * square ** b)
            movement = np.clip(attraction[:, None] * difference, -4, 4) * learning_rate
            np.add.at(embedding, source, movement)
            np.add.at(embedding, dest, -movement)

            source = np.repeat(source, 5)
            dest = rng.integers(len(embedding), size=len(source))
            difference = embedding[source] - embedding[dest]
            square = np.einsum("ij,ij->i", difference, difference)
            repulsion = 2 * b / ((.001 + square) * (1 + a * square ** b))
            movement = np.clip(repulsion[:, None] * difference, -4, 4) * learning_rate
            np.add.at(embedding, source, movement)
        return embedding

    def transform(self, x):
        distances, indices = self.neighbors.kneighbors(x)
        weights = memberships(distances, np.log2(indices.shape[1]))
        embedding = np.einsum("ij,ijk->ik", weights, self.embedding[indices])
        return embedding / weights.sum(axis=1, keepdims=True)


class PackageUMAP:
    def fit(self, x, y):
        from umap import UMAP

        rows = landmark_rows(x, y, 4000)
        self.estimator = UMAP(n_components=8, n_neighbors=15, min_dist=.1,
                              random_state=SEED, transform_seed=SEED, n_jobs=1)
        self.estimator.fit(x[rows])
        return self

    def transform(self, x):
        return self.estimator.transform(x)


def make_umap():
    try:
        from umap import UMAP
    except ImportError:
        return LandmarkUMAP()
    return PackageUMAP()

