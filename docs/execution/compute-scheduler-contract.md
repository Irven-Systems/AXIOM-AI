# Local compute scheduler contract

`ComputeScheduler` keeps its existing in-process mode for callers that only
need a local admission queue. For cooperating processes on one host, pass an
existing local directory's SQLite path with `lease_store_path`:

```python
from pathlib import Path

from kriya.core.compute_scheduler import (
    ComputeScheduler,
    MemoryReservation,
    discover_device_capacities,
)

observations = discover_device_capacities()
capacities = {
    item.device_id: item.capacity_bytes
    for item in observations
    if item.capacity_bytes is not None and item.free_bytes is not None
}
scheduler = ComputeScheduler(
    capacities,
    lease_store_path=Path(".kriya/compute-leases.sqlite3"),
)
reservation = MemoryReservation(
    model_bytes=8_000_000_000,
    kv_cache_bytes=0,
    batch_bytes=1_000_000_000,
    workspace_bytes=500_000_000,
)

with scheduler.hold("cuda:0", reservation, timeout_seconds=30):
    run_local_training()
```

All processes sharing the database must use the same device capacities, active
limits, and queue limits. SQLite serializes reservation and FIFO queue changes.
`hold()` renews its lease in a background heartbeat; callers using `acquire()`
and `release()` directly must call `heartbeat(lease)` before the configured TTL
expires. Expired leases from a process that is still alive remain counted and
block new admission until the owner releases them or exits. `hold()` sets
`lease.lost_event` after heartbeat loss so the caller can stop work at a safe
boundary. Dead local process identities are reconciled; a crash releases
admission when the PID/start identity can be checked, or at TTL expiry when it
cannot.

Capacity observations include their measurement scope. CUDA reports device-wide
total and free memory when PyTorch exposes it. CPU reports system-wide memory
when the OS, psutil, or Windows memory APIs expose it. MPS reports only the
current process allocation and leaves total/free device capacity unknown; the
scheduler never treats that process-only allocation as device-wide free
memory. The autonomous engine maps Apple Silicon MPS jobs to the system-wide
CPU memory reservation because MPS uses shared system memory there. Other MPS
setups without a verified system-wide memory observation fail admission.

The autonomous engine uses the calibrated estimate's conservative upper bound
as its reservation. It checks the live free-capacity observation before each
stage and coordinates Kriya workers through `.kriya/compute-leases.sqlite3`.
The lease table accounts for Kriya jobs sharing that workspace; unrelated
applications can still change device memory after the preflight observation.

Durable storage is local-host coordination. A SQLite file on a network filesystem
or a database shared across different hosts is outside this contract.
