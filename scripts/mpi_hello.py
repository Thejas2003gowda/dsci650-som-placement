"""MPI smoke test: each process says hello, then all processes share their ranks with one Allgather.

Run from the repo root:
    mpirun -n 4 .venv/bin/python scripts/mpi_hello.py
"""
from mpi4py import MPI

comm = MPI.COMM_WORLD   # all processes that mpirun started
rank = comm.Get_rank()  # this process's number: 0, 1, ..., size - 1
size = comm.Get_size()  # how many processes mpirun started

print(f"rank {rank} of {size}: hello", flush=True)

# Every process sends its own rank and receives everyone's, in rank order.
# Lowercase allgather pickles Python objects. The SOM exchange will use
# uppercase Allgather on NumPy arrays, which sends raw bytes (no pickling).
gathered = comm.allgather(rank)
print(f"rank {rank} gathered {gathered}", flush=True)

assert gathered == list(range(size)), f"rank {rank}: expected {list(range(size))}, got {gathered}"
