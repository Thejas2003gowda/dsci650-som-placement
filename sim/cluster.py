"""The cluster's state while the simulation runs: free GPUs on each machine.

The scheduler asks the cluster two things:
  place(num_gpus)    -> which machines a job gets, or None if it can't start now
  release(placement) -> give a finished job's GPUs back

Two options change how place() chooses:
  locality=True  A job that fits on one machine (at most as many GPUs as the
                 largest machine) must run on one machine, as 96.5% of such
                 attempts did in the trace. Larger jobs may still be split.
                 With locality=False, any job may be split over any machines.
  fit="least_loaded"  On one machine: the one with the most free GPUs.
  fit="best_fit"      On one machine: the one with the fewest free GPUs that
                      still has room. This packs small jobs together and keeps
                      whole machines free for big jobs.
  fit="random"        Sparrow-style sampling (Ousterhout et al., SOSP 2013): look
                      at PROBES machines picked at random and take the one with
                      the most free GPUs, if it has room. It knows nothing about
                      the other machines. Always one machine for jobs that fit on
                      one (as with locality=True). Simplification: jobs bigger
                      than any machine are split as usual, using the whole cluster.
"""

import numpy as np

FITS = ("least_loaded", "best_fit", "random")
PROBES = 2


class Cluster:
    def __init__(self, machines, locality=False, fit="least_loaded", seed=0, one_machine_up_to=None):
        """machines: {machine: GPU count}. Every GPU starts free.

        seed: only used by fit="random", so the same seed gives the same run.
        one_machine_up_to: with locality, jobs up to this many GPUs must run on
            one machine. Default: the largest machine here. An agent that owns
            only part of the cluster passes the whole cluster's largest machine,
            so the rule is the same for everyone.
        """
        assert fit in FITS, f"fit must be one of {FITS}"
        self.capacity = dict(machines)
        self.free = dict(machines)
        self.locality = locality or fit == "random"
        self.fit = fit
        self.largest = max(machines.values(), default=0)
        self.one_machine_up_to = one_machine_up_to if one_machine_up_to is not None else self.largest
        self.names = sorted(machines)   # fixed order, so random picks repeat exactly
        self.rng = np.random.default_rng(seed)

    def total_free(self):
        """Free GPUs in the whole cluster."""
        return sum(self.free.values())

    def place(self, num_gpus, prefer=None):
        """Find GPUs for a job.

        prefer: optional list of machine groups to try in order (from a SOM
            placer). The job goes to the fullest machine that has room in the
            first group that has one (best-fit inside each group). The groups
            together must cover every machine.
        Returns {machine: GPUs taken}, or None if the job can't start now.
        Nothing changes when it returns None.
        """
        if num_gpus > self.total_free():
            return None
        if self.locality and num_gpus <= self.one_machine_up_to:
            if prefer is not None:
                placement = self._preferred(num_gpus, prefer)
            else:
                placement = self._one_machine(num_gpus)
        else:
            placement = self._split(num_gpus)
        if placement is None:
            return None
        for machine, take in placement.items():
            self.free[machine] -= take
            assert self.free[machine] >= 0, f"{machine}: more GPUs taken than it has"
        return placement

    def _one_machine(self, num_gpus):
        """All GPUs on one machine, chosen by self.fit; None if no machine has room."""
        if self.fit == "random":
            probed = self.rng.choice(len(self.names), size=PROBES, replace=False)
            candidates = [self.names[i] for i in probed if self.free[self.names[i]] >= num_gpus]
            if not candidates:
                return None
            return {min(candidates, key=lambda m: (-self.free[m], m)): num_gpus}
        candidates = [m for m in self.free if self.free[m] >= num_gpus]
        if not candidates:
            return None
        if self.fit == "least_loaded":
            # Most free GPUs first; the machine name breaks ties so runs repeat exactly.
            machine = min(candidates, key=lambda m: (-self.free[m], m))
        else:
            # Fewest free GPUs that still fit; name breaks ties.
            machine = min(candidates, key=lambda m: (self.free[m], m))
        return {machine: num_gpus}

    def _preferred(self, num_gpus, groups):
        """Best-fit inside the first group that has a machine with room; None if none has."""
        for group in groups:
            candidates = [m for m in group if self.free[m] >= num_gpus]
            if candidates:
                return {min(candidates, key=lambda m: (self.free[m], m)): num_gpus}
        return None

    def _split(self, num_gpus):
        """Machines with the most free GPUs first, until the job has enough.

        Taking the emptiest machines first is least-loaded placement, and it
        also puts the job on as few machines as possible. A job is split
        across machines only when no single machine has enough free GPUs.
        The caller has already checked that enough GPUs are free in total.
        """
        placement = {}
        needed = num_gpus
        for machine in sorted(self.free, key=lambda m: (-self.free[m], m)):
            if needed == 0:
                break
            take = min(self.free[machine], needed)
            placement[machine] = take
            needed -= take
        return placement

    def add_machine(self, machine, gpus):
        """A machine joins this cluster with all its GPUs free (multi-agent re-balancing)."""
        assert machine not in self.capacity, f"{machine} is already here"
        self.capacity[machine] = gpus
        self.free[machine] = gpus
        self.largest = max(self.capacity.values())
        self.names = sorted(self.capacity)

    def remove_machine(self, machine):
        """A fully idle machine leaves this cluster (multi-agent re-balancing)."""
        assert self.free[machine] == self.capacity[machine], f"{machine} is still running jobs"
        del self.capacity[machine]
        del self.free[machine]
        self.largest = max(self.capacity.values(), default=0)
        self.names = sorted(self.capacity)

    def idle_machines(self):
        """Machines with every GPU free, sorted by name."""
        return sorted(m for m in self.capacity if self.free[m] == self.capacity[m])

    def release(self, placement):
        """Give back the GPUs of a job that finished."""
        for machine, taken in placement.items():
            self.free[machine] += taken
            assert self.free[machine] <= self.capacity[machine], f"{machine}: more free GPUs than it has"
