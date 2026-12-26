"""What a process forked from the test process must do before it runs torch.

On Linux the wheels of PyTorch run their own operations (linspace, matmul through oneDNN, ...)
in GNU OpenMP (libgomp). libgomp cannot open a parallel region in a child forked after the parent
has opened one: the child waits forever at the barrier of the team, whose threads did not survive
the fork. This happens inside torch, before any kernel of diffwarp is reached, and plain torch
without diffwarp hangs the same way. It is a known limitation of torch on Linux; PyTorch's own
DataLoader sets one thread in its workers for this reason.

So on Linux a forked child sets torch to one thread first. The tests that pass fork safety then
check what diffwarp controls (its thread pool is dropped and rebuilt in the child, the
pthread_atfork handlers leave the parent usable) without asking torch for something it cannot
do. macOS wheels use LLVM's libomp, which starts afresh after a fork, so there the children keep
their threads and the pool of the kernel runs with several threads in the child too.
"""
import sys

import torch

GNU_OPENMP = sys.platform.startswith("linux")


def child_threads(wanted=None):
    """Call first thing in a forked child. `wanted`: the number of threads the child would set."""
    if GNU_OPENMP:
        torch.set_num_threads(1)
    elif wanted is not None:
        torch.set_num_threads(wanted)
