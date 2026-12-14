"""Decentralized scheduling: k agents, each with its own jobs, queue and machines.

How a run works
  - The 15 virtual clusters (VCs, teams) are split into k agents: largest VC
    first, each to the agent with the fewest jobs so far (DESIGN.md decision 3).
  - Machines start split evenly: each agent gets about 1/k of each machine size.
  - Time moves in windows of tau simulated seconds. Inside a window, each
    agent works alone: its jobs arrive, it places them on its own machines,
    its jobs finish. It knows nothing about the other agents.
  - At the end of each window all agents exchange a fixed-size summary and
    then re-divide the machines. This is the only point where they talk and
    the only point where they wait for each other.

Two choices make the 2 x 2 design (decision D19):
  inside  how an agent places jobs on its own machines:
            "best_fit"  fullest machine with room
            "som"       SOM cells own machines (sim/som_placement.py)
  share   what the summary holds, and so how machines are re-divided:
            "demand"    one number: the agent's recent demand (GPUs x estimated
                        runtime, halved every hour). Each agent gets GPUs in
                        proportion to its demand, with the same mix of machine sizes.
            "som"       the agent's SOM (weights m x n x d, and demand per cell).
                        Same GPU budget per agent, but 8-GPU machines go first
                        to agents whose map says they have big jobs. Maps are
                        averaged after each exchange, as in the proposal.
            "hist"      a plain histogram: the agent's recent demand in 4 job-size
                        groups (1, 2-4, 5-8, over 8 GPUs). Same rule as "som"
                        (8-GPU machines first to agents with big jobs), but the
                        big-job share is counted directly, with no map. It tests
                        whether the SOM adds anything beyond the job sizes.

Machines move only when fully idle (decision D14), so running jobs are never
disturbed. Every agent computes the same plan from the same gathered
summaries, so no agent has to be in charge.

The same Agent code runs in two modes (DESIGN.md decision 1):
  run_local   all agents in one process; the exchange is a plain list
  run_mpi     one agent per MPI process; the exchange is MPI Allgather
scripts/check_mpi_equals_local.py checks that both give identical results.
"""

import heapq
import math
import pickle

import numpy as np

from sim.cluster import Cluster
from sim.estimator import RuntimeEstimator
from sim.simulator import ARRIVE, BACKFILL_WINDOW, FINISH, JobQueue
from sim.som_placement import REBALANCE_EVERY, SomPlacer

INSIDE = ("best_fit", "som")
SHARE = ("demand", "som", "hist")
SIZES = (2, 4, 8)          # machine sizes in the Philly clusters
BIG_JOB = 5                # a job with at least this many GPUs needs an 8-GPU machine
HIST_EDGES = (1, 4, 8)     # share="hist" size groups: 1, 2-4, 5-8, over 8 GPUs
BIG_GROUP = 2              # groups from this index on hold the big jobs (>= BIG_JOB GPUs)
assert HIST_EDGES[BIG_GROUP - 1] + 1 == BIG_JOB
TAIL = 3 + 3 + 4           # idle machines per size, owned machines per size, front job GPUs, pending, next event, need
BUDGET = "need"            # what sets each agent's GPU budget (see plan_transfers)
CHANGED = 1e-3             # a map cell counts as "changed" if any weight moved more than this


def size_group(num_gpus):
    """Index of the share="hist" group a job of num_gpus GPUs falls in."""
    for group, edge in enumerate(HIST_EDGES):
        if num_gpus <= edge:
            return group
    return len(HIST_EDGES)


def group_vcs(jobs, k):
    """Split VCs into k agents: largest VC first, each to the agent with the fewest jobs.

    Returns {vc: agent}. Uses each VC's job count over the whole trace: this
    is a fixed set-up choice (which team talks to which scheduler), not
    information used while scheduling.
    """
    counts = {}
    for job in jobs:
        counts[job["vc"]] = counts.get(job["vc"], 0) + 1
    load = [0] * k
    owner = {}
    for vc in sorted(counts, key=lambda v: (-counts[v], v)):
        agent = min(range(k), key=lambda a: (load[a], a))
        owner[vc] = agent
        load[agent] += counts[vc]
    return owner


def split_machines(machines, k, seed=0):
    """Even start: machines dealt round-robin to agents, biggest size first.

    The deal continues across sizes (it does not restart at agent 0), so each
    agent gets about the same GPUs and about 1/k of each machine size. Within
    a size, the order is shuffled with the seed, so different seeds start from
    different (equally fair) splits. Machines of the same size are
    interchangeable, so for designs without a SOM this usually changes
    nothing: it checks that results do not depend on the starting split.
    """
    rng = np.random.default_rng(seed)
    parts = [{} for _ in range(k)]
    turn = 0
    for size in sorted(set(machines.values()), reverse=True):
        group = sorted(m for m in machines if machines[m] == size)
        for i in rng.permutation(len(group)):
            parts[turn % k][group[i]] = size
            turn += 1
    return parts


class Agent:
    def __init__(self, index, jobs, mine, machines, inside="best_fit", share="demand",
                 queue="fifo", seed=0, som_size=10):
        assert inside in INSIDE and share in SHARE
        self.index = index
        self.jobs = jobs                      # the full job list (indexes are global)
        self.mine = mine                      # indexes of this agent's jobs
        self.machines = dict(machines)        # machines this agent owns now
        self.inside, self.share, self.queue_kind = inside, share, queue
        self.cluster = Cluster(self.machines, locality=True, fit="best_fit", one_machine_up_to=max(SIZES))
        self.estimator = RuntimeEstimator()
        uses_map = inside == "som" or share == "som"
        # Same seed for every agent, so all maps start identical and stay aligned when averaged.
        self.mapper = SomPlacer(self.machines, rows=som_size, cols=som_size, seed=seed) if uses_map else None
        self.placer = self.mapper if inside == "som" else None
        self.demand = 0.0                     # "demand" summary: halved every hour
        self.hist = np.zeros(len(HIST_EDGES) + 1)   # "hist" summary: same demand, split by job size
        self.next_decay = None
        self.events = [(jobs[i]["arrival"], ARRIVE, i) for i in mine]
        heapq.heapify(self.events)
        self.waiting = JobQueue(queue, jobs, self.estimator)
        self.running = {}
        self.start = {}
        self.end = {}
        self.plan = []
        self.last_known = None                # the map everyone agreed on at the last exchange
        self.changed_shares = []              # per exchange: share of cells that changed since (RQ3)

    # ---------- working alone inside a window ----------

    def try_start(self, j, now):
        prefer = self.placer.preference(j) if self.placer is not None else None
        placement = self.cluster.place(self.jobs[j]["num_gpus"], prefer=prefer)
        if placement is None:
            return False
        assert j not in self.start, f"job {j} started twice"
        self.running[j] = placement
        self.start[j] = now
        heapq.heappush(self.events, (now + self.jobs[j]["runtime"], FINISH, j))
        return True

    def start_jobs(self, now):
        """Start waiting jobs that fit now (same rules as sim/simulator.py)."""
        if self.queue_kind != "fifo_backfill":
            while self.waiting and self.try_start(self.waiting.front(), now):
                self.waiting.pop()
        else:
            progress = True
            while progress and self.waiting:
                progress = False
                for j in self.waiting.window(BACKFILL_WINDOW):
                    if self.try_start(j, now):
                        self.waiting.remove(j)
                        progress = True

    def decay(self, now):
        """Halve the "demand" and "hist" summaries once every hour of simulated time."""
        if self.next_decay is None or now >= self.next_decay:
            if self.next_decay is not None:
                self.demand *= 0.5
                self.hist *= 0.5
            self.next_decay = now + REBALANCE_EVERY

    def run_until(self, t_end):
        """Process this agent's events that happen before t_end."""
        while self.events and self.events[0][0] < t_end:
            now, kind, i = heapq.heappop(self.events)
            if self.mapper is not None:
                self.mapper.maybe_rebalance(now)
            self.decay(now)
            if kind == FINISH:
                self.cluster.release(self.running.pop(i))
                assert i not in self.end, f"job {i} finished twice"
                self.end[i] = now
                self.estimator.observe(self.jobs[i].get("user"), self.jobs[i]["runtime"])
            else:
                job = self.jobs[i]
                if self.mapper is not None:
                    self.mapper.on_arrival(i, job, self.estimator)
                work = job["num_gpus"] * self.estimator.estimate(job.get("user"))
                self.demand += work
                self.hist[size_group(job["num_gpus"])] += work
                self.waiting.push(i)
            self.start_jobs(now)

    # ---------- the exchange ----------

    def next_event(self):
        return self.events[0][0] if self.events else math.inf

    def need(self):
        """GPUs this agent is using now plus GPUs its waiting jobs ask for."""
        busy = sum(self.cluster.capacity.values()) - self.cluster.total_free()
        return busy + sum(self.jobs[j]["num_gpus"] for j in self.waiting_list())

    def waiting_list(self):
        return list(self.waiting.fifo) if self.waiting.is_fifo else [j for _, _, j in self.waiting.heap]

    def pending(self):
        return len(self.events) + len(self.waiting)

    def summary(self):
        """The fixed-size message this agent sends, as one float64 vector.

        share="demand": [demand] + tail;  share="som": [map weights, demand per cell] + tail;
        share="hist": [demand per job-size group] + tail.
        tail = idle machines per size, owned machines per size, GPUs of the
        front waiting job, jobs still pending, time of the next event.
        """
        idle = self.cluster.idle_machines()
        tail = [sum(1 for m in idle if self.machines[m] == s) for s in SIZES]
        tail += [sum(1 for m in self.machines if self.machines[m] == s) for s in SIZES]
        front = self.jobs[self.waiting.front()]["num_gpus"] if self.waiting else 0
        tail += [front, self.pending(), self.next_event(), self.need()]
        if self.share == "demand":
            head = [self.demand]
        elif self.share == "hist":
            head = list(self.hist)
        else:
            weights = self.mapper.som.weights
            if self.last_known is not None:
                moved = np.abs(weights - self.last_known).max(axis=1)
                self.changed_shares.append(float((moved > CHANGED).mean()))
            head = list(weights.ravel()) + list(self.mapper.demand)
        return np.array(head + tail, dtype=np.float64)

    def after_gather(self, gathered, total_machines, plan=None):
        """Use everyone's summaries: average the maps (share="som") and work out the plan.

        plan: in one-process mode the plan is worked out once and passed in;
        it is the same plan every agent would compute (same inputs, same code).
        """
        if self.share == "som":
            som = self.mapper.som
            size = som.weights.size
            maps = gathered[:, :size].reshape(len(gathered), *som.weights.shape)
            som.weights = maps.mean(axis=0)
            self.last_known = som.weights.copy()
        self.plan = plan if plan is not None else plan_transfers(gathered, self.share, total_machines, self.mapper)

    def give(self):
        """Hand over the idle machines the plan says this agent gives. Returns [(to, machine, GPUs)]."""
        out = []
        idle = self.cluster.idle_machines()
        for giver, receiver, size, count in self.plan:
            if giver != self.index:
                continue
            chosen = [m for m in idle if self.machines[m] == size][:count]
            assert len(chosen) == count, "plan asked for more idle machines than there are"
            for machine in chosen:
                idle.remove(machine)
                self.cluster.remove_machine(machine)
                del self.machines[machine]
                out.append((receiver, machine, size))
        return out

    def take(self, all_given, now):
        """Receive machines handed to this agent; then start jobs that now fit."""
        received = False
        for given in all_given:
            for receiver, machine, size in given:
                if receiver == self.index:
                    self.machines[machine] = size
                    self.cluster.add_machine(machine, size)
                    received = True
        changed = received or any(g[0] == self.index for g in self.plan)
        if changed and self.mapper is not None:
            self.mapper.set_machines(self.machines)
        if received:
            self.start_jobs(now)

    def results(self):
        return {i: (self.start[i], self.end[i]) for i in self.mine}


def plan_transfers(gathered, share, total_machines, mapper=None):
    """Who gives how many idle machines of which size to whom. The same on every agent.

    gathered: one summary vector per agent (Agent.summary).
    total_machines: {size: how many machines of that size exist}.
    Returns [(giver, receiver, size, count)].

    1. Budget: each agent should own GPUs in proportion to its demand (at least
       enough for the job at the front of its queue).
    2. Target machines per agent:
         "demand": hand out all machines, biggest first, each to the agent
                   furthest below its budget.
         "som":    first, each agent gets the 8-GPU machines its big jobs need
                   (its share of map demand in cells whose typical job has
                   >= 5 GPUs, times its budget); then the same filling as "demand".
         "hist":   the same as "som", but the big-job share is read from the
                   size groups 5-8 and over 8 GPUs instead of from the map.
    3. Move toward the targets, but only with machines that are idle now.
    """
    k = len(gathered)
    tail = gathered[:, -TAIL:]
    idle, owned = tail[:, 0:3].astype(int), tail[:, 3:6].astype(int)
    front = tail[:, 6]
    need = tail[:, 9]
    total_gpus = sum(size * n for size, n in total_machines.items())

    if share == "demand":
        demand = gathered[:, 0].copy()
    elif share == "hist":
        per_group = gathered[:, :len(HIST_EDGES) + 1]
        demand = per_group.sum(axis=1)
        big_share = per_group[:, BIG_GROUP:].sum(axis=1) / np.maximum(demand, 1e-12)
    else:
        cells = mapper.som.cells
        dim = mapper.som.dim
        per_cell = gathered[:, cells * dim: cells * dim + cells]
        demand = per_cell.sum(axis=1)
        # Typical job size of each cell, read from the (now averaged) map weights.
        cell_gpus = 2.0 ** (mapper.som.weights[:, 0] * 7.0)
        big_share = per_cell[:, cell_gpus >= BIG_JOB].sum(axis=1) / np.maximum(demand, 1e-12)
    demand = np.maximum(demand, 0.0)
    signal = need if BUDGET == "need" else demand
    shares = signal / signal.sum() if signal.sum() > 0 else np.full(k, 1.0 / k)
    budget = np.maximum(shares * total_gpus, front)

    target = [[0] * len(SIZES) for _ in range(k)]
    left = dict(total_machines)
    if share in ("som", "hist"):
        want8 = np.floor(budget * big_share / 8.0)
        want8 = np.maximum(want8, np.where(front >= BIG_JOB, np.ceil(front / 8.0), 0))
        if want8.sum() > left.get(8, 0):
            want8 = np.floor(want8 * left.get(8, 0) / want8.sum())
        for a in range(k):
            target[a][SIZES.index(8)] = int(want8[a])
        left[8] = left.get(8, 0) - int(want8.sum())
    room = [float(budget[a]) - sum(n * s for n, s in zip(target[a], SIZES)) for a in range(k)]
    for size in sorted(left, reverse=True):
        col = SIZES.index(size)
        for _ in range(left[size]):
            a = max(range(k), key=room.__getitem__)   # furthest below budget; ties: lowest index
            target[a][col] += 1
            room[a] -= size
    target = np.array(target)

    moves = []
    for col, size in enumerate(SIZES):
        surplus = [(a, min(owned[a, col] - target[a, col], idle[a, col])) for a in range(k)]
        givers = [[a, n] for a, n in surplus if n > 0]
        takers = [[a, target[a, col] - owned[a, col]] for a in range(k) if target[a, col] > owned[a, col]]
        while givers and takers:
            n = min(givers[0][1], takers[0][1])
            moves.append((givers[0][0], takers[0][0], size, int(n)))
            givers[0][1] -= n
            takers[0][1] -= n
            if givers[0][1] == 0:
                givers.pop(0)
            if takers[0][1] == 0:
                takers.pop(0)
    return moves


def make_agents(jobs, machines, k, inside, share, queue, seed, som_size):
    owner = group_vcs(jobs, k)
    mine = [[] for _ in range(k)]
    for i, job in enumerate(jobs):
        mine[owner[job["vc"]]].append(i)
    parts = split_machines(machines, k, seed)
    return [Agent(a, jobs, mine[a], parts[a], inside, share, queue, seed, som_size) for a in range(k)]


def total_by_size(machines):
    return {s: sum(1 for m in machines if machines[m] == s) for s in SIZES}


def next_window(t_end, earliest, tau, pending):
    """Start of the next window to run: skip windows in which no agent has an event.

    Skipping is safe: with no event, no summary changes, so an exchange would change nothing.
    If jobs are pending but no agent has an event, run the next window anyway so
    machines can still move to the agent that needs them.
    """
    if earliest == math.inf:
        return t_end if pending else math.inf
    return max(t_end, math.floor(earliest / tau) * tau)


def collect(jobs, all_results):
    start = [None] * len(jobs)
    end = [None] * len(jobs)
    for results in all_results:
        for i, (s, e) in results.items():
            start[i], end[i] = s, e
    assert all(s is not None for s in start) and all(e is not None for e in end), "a job never ran"
    return [
        {"job_id": job["job_id"], "num_gpus": job["num_gpus"], "arrival": job["arrival"],
         "start": start[i], "end": end[i], "wait": start[i] - job["arrival"], "jct": end[i] - job["arrival"]}
        for i, job in enumerate(jobs)
    ]


def run_local(jobs, machines, k=5, tau=60, inside="best_fit", share="demand", queue="fifo",
              seed=0, som_size=10):
    """All k agents in one process. Returns (per-job results, exchange statistics)."""
    agents = make_agents(jobs, machines, k, inside, share, queue, seed, som_size)
    totals = total_by_size(machines)
    gpus = sum(machines.values())
    stats = {"exchanges": 0, "summary_bytes": 0, "transfer_bytes": 0, "machines_moved": 0}
    start = min(a.next_event() for a in agents)
    t = math.floor(start / tau) * tau
    stalled = 0
    while t < math.inf:
        t_end = t + tau
        for agent in agents:
            agent.run_until(t_end)
        gathered = np.stack([agent.summary() for agent in agents])
        agents[0].after_gather(gathered, totals)
        for agent in agents[1:]:
            agent.after_gather(gathered, totals, plan=agents[0].plan)
        given = [agent.give() for agent in agents]
        for agent in agents:
            agent.take(given, t_end)
        assert sum(sum(a.machines.values()) for a in agents) == gpus, "machines were lost or doubled"
        stats["exchanges"] += 1
        stats["summary_bytes"] += gathered[0].nbytes * (k - 1)        # what one agent receives
        stats["transfer_bytes"] += len(pickle.dumps(given))
        stats["machines_moved"] += sum(len(g) for g in given)
        pending = sum(a.pending() for a in agents)
        earliest = min(a.next_event() for a in agents)
        stalled = stalled + 1 if (earliest == math.inf and pending) else 0
        assert stalled < 3, "agents are stuck: jobs wait but no machine can move"
        t = next_window(t_end, earliest, tau, pending)
    shares = [x for a in agents for x in a.changed_shares]
    stats["changed_cells_share"] = float(np.mean(shares)) if shares else float("nan")
    return collect(jobs, [a.results() for a in agents]), stats


def run_mpi(comm, jobs, machines, tau=60, inside="best_fit", share="demand", queue="fifo",
            seed=0, som_size=10):
    """One agent per MPI process (k = number of processes).

    Every process calls this with the same arguments. Rank 0 gets the per-job
    results and the exchange statistics (including wall-clock time spent in
    the exchange); other ranks get (None, None).
    """
    from mpi4py import MPI

    k, rank = comm.Get_size(), comm.Get_rank()
    agent = make_agents(jobs, machines, k, inside, share, queue, seed, som_size)[rank]
    totals = total_by_size(machines)
    stats = {"exchanges": 0, "summary_bytes": 0, "transfer_bytes": 0, "machines_moved": 0, "exchange_seconds": 0.0}
    start = comm.allreduce(agent.next_event(), op=MPI.MIN)
    t = math.floor(start / tau) * tau
    stalled = 0
    while t < math.inf:
        t_end = t + tau
        agent.run_until(t_end)
        mine = agent.summary()
        gathered = np.empty((k, mine.size), dtype=np.float64)
        began = MPI.Wtime()
        comm.Allgather(mine, gathered)                    # everyone sends its summary to everyone
        agent.after_gather(gathered, totals)
        given = comm.allgather(agent.give())              # names of the machines that move
        agent.take(given, t_end)
        earliest = comm.allreduce(agent.next_event(), op=MPI.MIN)
        pending = comm.allreduce(agent.pending(), op=MPI.SUM)
        stats["exchange_seconds"] += MPI.Wtime() - began
        stats["exchanges"] += 1
        stats["summary_bytes"] += mine.nbytes * (k - 1)
        stats["transfer_bytes"] += len(pickle.dumps(given))
        stats["machines_moved"] += sum(len(g) for g in given)
        stalled = stalled + 1 if (earliest == math.inf and pending) else 0
        assert stalled < 3, "agents are stuck: jobs wait but no machine can move"
        t = next_window(t_end, earliest, tau, pending)
    everything = comm.gather(agent.results(), root=0)
    seconds = comm.reduce(stats["exchange_seconds"], op=MPI.MAX, root=0)
    if rank != 0:
        return None, None
    stats["exchange_seconds"] = seconds
    return collect(jobs, everything), stats
