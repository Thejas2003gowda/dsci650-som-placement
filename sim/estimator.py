"""Estimate how long a job will run, using only jobs that have already finished.

Runtime is not known when a job arrives. Like Tiresias (Gu et al., NSDI 2019),
we use the submitting user's history: the mean runtime of that user's jobs
that have finished so far in the simulation.

The simulator calls observe() only when a job finishes, so an estimate can
never use the runtime of a job that is still running or has not arrived yet.
"""

# Used before any job has finished, when there is no history at all.
DEFAULT_SECONDS = 3600


class RuntimeEstimator:
    def __init__(self):
        self.user_total = {}   # user -> seconds of their finished jobs, added up
        self.user_count = {}   # user -> how many of their jobs finished
        self.all_total = 0
        self.all_count = 0

    def observe(self, user, runtime):
        """Record a finished job's runtime (seconds)."""
        self.user_total[user] = self.user_total.get(user, 0) + runtime
        self.user_count[user] = self.user_count.get(user, 0) + 1
        self.all_total += runtime
        self.all_count += 1

    def estimate(self, user):
        """Mean runtime of the user's finished jobs.

        A user with no finished job gets the mean of all finished jobs;
        if no job has finished yet, DEFAULT_SECONDS.
        """
        if self.user_count.get(user):
            return self.user_total[user] / self.user_count[user]
        if self.all_count:
            return self.all_total / self.all_count
        return DEFAULT_SECONDS
