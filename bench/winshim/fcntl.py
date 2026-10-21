"""No-op fcntl stub so jevbench's ledger locking imports on Windows.

jevbench only uses flock around its budget ledger. Runs here are serial and
single-process, so skipping the lock is safe. Never use this for concurrent runs.
"""

LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8


def flock(fd, op):
    return None


def lockf(fd, cmd, *args):
    return None
