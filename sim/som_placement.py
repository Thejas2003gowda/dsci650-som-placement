"""Place jobs using groups: a learned SOM (SomPlacer) or fixed size groups (SizeRulePlacer).

Idea: put similar jobs on the same machines. Jobs of similar size and
similar expected runtime then tend to finish around the same time, so whole
machines free up together and big jobs find a free machine more often.
Plain best-fit packs jobs tightly but ignores how long they will run.

How it works (both placers):
  1. On arrival, each job is given a group ("cell") and adds its expected
     demand, GPUs x estimated runtime, to that cell.
  2. Every hour of simulated time, machines are re-divided among cells in
     proportion to each cell's recent demand (demand is halved after each
     re-division, so old jobs count less). Cells are ordered by their
     typical job size and machines by size, so cells of big jobs get big
     machines.
  3. To place a job: best-fit among its own cell's machines; if none has
     room, the nearest cells' machines, then further ones. The groups cover
     every machine, so a job waits only if no machine at all has room.

SomPlacer learns the cells with a SOM over 3 features (decision D5):
  log2(GPUs), log10(estimated runtime in s), log2(user's mean GPUs so far),
  each scaled to [0, 1] with fixed bounds (128 GPUs, 10^7 s), so no future data.
"""

import numpy as np

from sim.som import SOM

REBALANCE_EVERY = 3600   # seconds of simulated time
MAX_LOG2_GPUS = 7.0      # 128 GPUs, the largest job in the trace
MAX_LOG10_SECONDS = 7.0  # about 116 days


def features(num_gpus, estimated_runtime, user_mean_gpus):
    """The job as a vector of 3 numbers in [0, 1]."""
    x = np.array([
        np.log2(num_gpus) / MAX_LOG2_GPUS,
        np.log10(max(estimated_runtime, 1.0)) / MAX_LOG10_SECONDS,
        np.log2(max(user_mean_gpus, 1.0)) / MAX_LOG2_GPUS,
    ])
    return np.clip(x, 0.0, 1.0)


class GroupPlacer:
    """Shared machinery: cells own machines by demand; preference = own cell, then nearest."""

    def __init__(self, machines, cells):
        self.capacity = dict(machines)
        self.total = sum(machines.values())
        self.machine_order = sorted(machines, key=lambda m: (machines[m], m))   # small machines first
        self.cells = cells
        self.demand = np.ones(cells)          # equal shares until jobs arrive
        self.owned = [[] for _ in range(cells)]
        self.cell_of_job = {}
        self.next_rebalance = None
        self._preference_cache = {}

    # Each subclass says which cell a job belongs to, how cells are ordered
    # for handing out machines, and which cells are "near" each other.
    def assign(self, job, estimate):
        raise NotImplementedError

    def size_order(self):
        raise NotImplementedError

    def nearest(self, cell):
        raise NotImplementedError

    def on_arrival(self, i, job, estimator):
        """Give job i its cell and add its expected demand to that cell."""
        estimate = estimator.estimate(job.get("user"))
        cell = self.assign(job, estimate)
        self.cell_of_job[i] = cell
        self.demand[cell] += job["num_gpus"] * estimate

    def set_machines(self, machines):
        """The machines changed (multi-agent re-balancing): re-divide them among cells now."""
        self.capacity = dict(machines)
        self.total = sum(machines.values())
        self.machine_order = sorted(machines, key=lambda m: (machines[m], m))
        self.rebalance()

    def maybe_rebalance(self, now):
        """Re-divide machines among cells once every REBALANCE_EVERY seconds."""
        if self.next_rebalance is not None and now < self.next_rebalance:
            return
        self.rebalance()
        self.demand *= 0.5
        self.next_rebalance = now + REBALANCE_EVERY

    def rebalance(self):
        """Hand out machines (small first) to cells (small jobs first) in proportion to demand.

        Each cell gets the machines whose middle GPU falls inside the cell's
        share of the cluster's GPUs, counted along the two orders.
        """
        order = self.size_order()
        if not self.machine_order:
            self.owned = [[] for _ in range(self.cells)]
            self._preference_cache = {}
            return
        shares = self.demand[order] / self.demand.sum()
        upper = np.cumsum(shares) * self.total        # where each cell's share ends
        owned = [[] for _ in range(self.cells)]
        position = 0
        for machine in self.machine_order:
            middle = position + self.capacity[machine] / 2
            k = min(int(np.searchsorted(upper, middle, side="right")), len(order) - 1)
            owned[order[k]].append(machine)
            position += self.capacity[machine]
        self.owned = owned
        self._preference_cache = {}

    def preference(self, i):
        """Machine groups for job i: its cell's machines, then nearest cells' machines."""
        cell = self.cell_of_job[i]
        if cell not in self._preference_cache:
            self._preference_cache[cell] = [self.owned[c] for c in self.nearest(cell) if self.owned[c]]
        return self._preference_cache[cell]


class SomPlacer(GroupPlacer):
    """Cells learned online by a rows x cols SOM."""

    def __init__(self, machines, rows=10, cols=10, seed=0):
        super().__init__(machines, rows * cols)
        self.som = SOM(rows, cols, dim=3, seed=seed)
        self.user_gpus = {}    # user -> (GPUs added up, jobs) over jobs that already arrived
        self._nearest = {}

    def assign(self, job, estimate):
        user, gpus = job.get("user"), job["num_gpus"]
        total, count = self.user_gpus.get(user, (0, 0))
        mean_gpus = total / count if count else gpus   # GPU counts are known at arrival
        self.user_gpus[user] = (total + gpus, count + 1)
        return self.som.update(features(gpus, estimate, mean_gpus))

    def size_order(self):
        """Cells by their typical job's GPUs, then runtime."""
        w = self.som.weights
        return np.lexsort((w[:, 1], w[:, 0]))

    def nearest(self, cell):
        if cell not in self._nearest:
            self._nearest[cell] = self.som.cells_by_distance(cell)
        return self._nearest[cell]


class SizeRulePlacer(GroupPlacer):
    """Ablation: 4 fixed cells by job size (1, 2-4, 5-8, >8 GPUs), no learning, no runtime."""

    LIMITS = (1, 4, 8)

    def __init__(self, machines):
        super().__init__(machines, len(self.LIMITS) + 1)

    def assign(self, job, estimate):
        return int(np.searchsorted(self.LIMITS, job["num_gpus"], side="left"))

    def size_order(self):
        return np.arange(self.cells)

    def nearest(self, cell):
        return sorted(range(self.cells), key=lambda c: (abs(c - cell), c))
