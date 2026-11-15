"""A self-organizing map (Kohonen map) that learns what kinds of jobs arrive.

The map is a grid of rows x cols cells. Each cell holds a weight vector of
length d: a "typical job" in feature space. For each arriving job (a vector x):
  1. Best-matching unit (BMU): the cell whose weights are closest to x.
     Cost: rows x cols x d subtractions and squares per job.
  2. Update: every cell moves toward x by
         rate x h x (x - weights),   h = exp(-grid_distance^2 / (2 x radius^2)),
     where grid_distance is how far the cell is from the BMU on the grid.
     So the BMU moves most, its grid neighbours a little less, far cells
     hardly at all. This is what makes neighbouring cells hold similar jobs
     ("topology preserving").
  3. rate and radius shrink over the first decay_steps jobs (big moves early,
     fine tuning later), then stay at their final values so the map keeps
     following the workload as it changes.
"""

import numpy as np


class SOM:
    def __init__(self, rows, cols, dim, seed=0, rate=(0.5, 0.01), radius_end=0.5, decay_steps=20_000):
        rng = np.random.default_rng(seed)
        self.rows, self.cols, self.dim = rows, cols, dim
        self.weights = rng.uniform(0.0, 1.0, size=(rows * cols, dim))
        r, c = np.divmod(np.arange(rows * cols), cols)
        grid = np.stack([r, c], axis=1).astype(float)
        # Squared grid distance between every pair of cells, computed once.
        self.grid_dist2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(axis=2)
        self.rate_start, self.rate_end = rate
        self.radius_start = max(max(rows, cols) / 2, radius_end)
        self.radius_end = radius_end
        self.decay_steps = decay_steps
        self.steps = 0

    @property
    def cells(self):
        return self.rows * self.cols

    def bmu(self, x):
        """Index of the cell whose weights are closest to x (ties: lowest index)."""
        return int(np.argmin(((self.weights - x) ** 2).sum(axis=1)))

    def schedule(self):
        """Current (rate, radius): exponential decay from start to end over decay_steps jobs."""
        f = min(self.steps, self.decay_steps) / self.decay_steps
        rate = self.rate_start * (self.rate_end / self.rate_start) ** f
        radius = self.radius_start * (self.radius_end / self.radius_start) ** f
        return rate, radius

    def update(self, x):
        """Train on one job: find its BMU, pull the BMU and its neighbours toward x.

        Returns the BMU (found before the update).
        """
        cell = self.bmu(x)
        rate, radius = self.schedule()
        h = np.exp(-self.grid_dist2[cell] / (2 * radius ** 2))
        self.weights += rate * h[:, None] * (x - self.weights)
        self.steps += 1
        return cell

    def cells_by_distance(self, cell):
        """All cells, nearest on the grid first (the cell itself first; ties: lowest index)."""
        return np.argsort(self.grid_dist2[cell], kind="stable")
