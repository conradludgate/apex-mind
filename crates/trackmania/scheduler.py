"""Game-independent clustering and discounted linear Thompson sampling."""
import numpy as np


def clusters(windows, k, seed=0):
    """Fit PCA and k-means to observation sequences. No outcomes or labels."""
    x = np.asarray(windows, dtype=float)
    if x.ndim < 3 or x.shape[1] < 2 or not 1 <= k <= len(x):
        raise ValueError("expected multiple observations per window and a valid arm count")
    x = x.reshape(len(x), x.shape[1], -1)
    features = np.column_stack((x.mean(axis=1), x[:, -1] - x[:, 0]))
    return cluster_features(features, k, seed)


def cluster_features(features, k, seed=0):
    """Project already summarised experiences and return arm IDs."""
    features = np.array(features, dtype=float, copy=True)
    if features.ndim != 2 or not 1 <= k <= len(features):
        raise ValueError("expected one vector per experience and a valid arm count")
    features -= features.mean(axis=0)
    u, s, _ = np.linalg.svd(features, full_matrices=False)
    points = u[:, :8] * s[:8]
    if len(np.unique(points, axis=0)) < k:
        raise ValueError("too few distinct windows")
    rng = np.random.default_rng(seed)
    best = np.inf
    labels = None
    for _ in range(20):
        centres = points[rng.choice(len(features), k, replace=False)]
        for _ in range(50):
            distances = ((points[:, None] - centres) ** 2).sum(axis=2)
            ids = distances.argmin(axis=1)
            if len(np.unique(ids)) < k:
                break
            updated = np.stack([points[ids == i].mean(axis=0) for i in range(k)])
            if np.array_equal(centres, updated):
                loss = distances.min(axis=1).sum()
                if loss < best:
                    best, labels = loss, ids
                break
            centres = updated
    if labels is None:
        raise ValueError("could not form nonempty clusters")
    return labels


class Scheduler:
    """Select unvisited examples, sharing evidence across arms via difficulty."""

    def __init__(self, labels, success, seed, discount=.9):
        self.labels = np.asarray(labels)
        self.success = np.asarray(success, dtype=float)
        self.available = np.ones(len(labels), dtype=bool)
        self.k = int(self.labels.max()) + 1
        self.rng = np.random.default_rng(seed)
        self.discount = discount
        self.precision = np.eye(self.k + 1)
        self.target = np.zeros(self.k + 1)
        # A weak prior that spending time on difficult examples can help.
        self.prior = np.zeros(self.k + 1)
        self.prior[-1] = .1

    def select(self, uniform=False, *, cover=False):
        remaining = np.flatnonzero(self.available)
        if not len(remaining):
            raise ValueError("practice pool exhausted")
        if uniform:
            index = self.rng.choice(remaining)
        else:
            context = np.eye(self.k, self.k + 1)
            for arm in np.unique(self.labels[remaining]):
                mask = self.available & (self.labels == arm)
                context[arm, -1] = 1 - self.success[mask].mean()
            covariance = np.linalg.inv(self.precision)
            mean = covariance @ (self.prior + self.target)
            sample = self.rng.multivariate_normal(mean, .1 ** 2 * covariance)
            active = np.unique(self.labels[remaining])
            if cover:
                unseen = np.setdiff1d(active, self.labels[~self.available])
                if len(unseen):
                    active = unseen
            arm = active[(context[active] @ sample).argmax()]
            self.context = context[arm]
            index = self.rng.choice(remaining[self.labels[remaining] == arm])
        self.available[index] = False
        return int(index)

    def update(self, gain):
        x = self.context
        prior = np.eye(len(x))
        self.precision = prior + self.discount * (self.precision - prior) + np.outer(x, x)
        self.target = self.discount * self.target + gain * x
