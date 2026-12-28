"""Optional (KF MonoKernel UT interface spec §4.2): prepare(ctx) runs once per TP worker before the KV cache is allocated —
JIT builds for every supported width, symmetric-memory / IPC registration."""


def prepare(ctx):
    return None
