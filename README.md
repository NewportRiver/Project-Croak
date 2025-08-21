# Project-Croak
Python based PB Testing

Goals

Deterministically enumerate every valid Powerball combination (5 distinct white balls from 1–69, plus 1 Powerball 1–26).

Shard the search space for distributed processing (dry-run only).

Ensure idempotency, checkpointing, and resume-ability.

Produce artifacts (Parquet/CSV) for offline analytics only.


> Non-Goal: Connecting to, scripting against, or automating any real lottery ordering/printing systems.




---

Architecture Overview

+-------------------+        +------------------+        +-------------------+
|  Coordinator      |        |  Work Queue      |        |  Object Storage   |
|  (Driver)         |        |  (SQS/PubSub)    |        |  (S3/GCS/Azure)   |
+---------+---------+        +---------+--------+        +---------+---------+
          |                             |                          |
          | enqueue shards              |                          |
          v                             v                          v
+-------------------+         +-------------------+        +-------------------+
|  Worker n         |  ...    |  Worker 2         |  ...   |  Parquet outputs  |
|  (stateless)      |         |  (stateless)      |        |  (partitioned)    |
+-------------------+         +-------------------+        +-------------------+
          ^
          | checkpoint/metrics
          |
+-------------------+
|  Metrics/Logging  |
+-------------------+

Coordinator: emits shard tasks (deterministic index ranges).

Workers: generate combinations for their shard, write to Parquet/CSV, report progress.

Storage: append-only, partitioned by shard for easy validation and replay.

Metrics: Prometheus/CloudWatch logs.



---

Data Model

Combination record (schema):

white: array<int>[5]  // sorted ascending, values in 1..69, distinct
power: int            // 1..26
combo_id: string      // stable deterministic ID (e.g., base36 hash)
shard: int            // shard id for lineage


---

Step-by-Step Plan

1. Initialize Repo & Tooling

Python 3.11, Poetry/uv/pip-tools, ruff + black, pytest.

Optional: pyarrow/pandas for Parquet writes.



2. Core Generator

Use itertools.combinations(range(1,70), 5) and loop Powerball 1..26.

Deterministic ordering for reproducibility.



3. Sharding Strategy

Map each 5-ball combo index i (0..C(69,5)-1) to a shard via i % NUM_SHARDS.

Inside each shard, iterate all 26 Powerballs for that 5-ball combo.



4. Worker Implementation

Stateless: consumes a shard ID and outputs files like shard={id}/part-*.parquet.

Idempotent: writes to a temp path and atomically renames on success.



5. Coordinator

Enqueue shard tasks (e.g., 1k–10k shards).

Track progress in a manifest.



6. Validation

Dedup via combo_id.

Sanity checks: counts per shard, total count = 292,201,338.



7. Throughput Simulation & Cost Model

Benchmark generation throughput locally; extrapolate cloud node counts.

No external system calls—just simulation.



8. Packaging & CI

GitHub Actions: lint, test, build.

Optionally publish a small sample dataset for verification.





---

Python Code Samples

> All samples are dry-run and do not interact with any real lottery systems.



1) Minimal Generator (deterministic)

# croak/generate.py
from itertools import combinations

WHITE_MAX = 69
POWER_MAX = 26

def iter_combos():
    # 5 distinct whites (sorted), then each powerball 1..26
    for whites in combinations(range(1, WHITE_MAX + 1), 5):
        for power in range(1, POWER_MAX + 1):
            yield whites, power

if __name__ == "__main__":
    # tiny smoke test
    count = 0
    for _ in iter_combos():
        count += 1
        if count % 10_000_000 == 0:
            print("Progress:", count)
    print("Total:", count)  # expect 292,201,338

2) Deterministic Indexing & Sharding

# croak/shard.py
from math import comb
from itertools import combinations

WHITE_MAX = 69
K = 5
POWER_MAX = 26

TOTAL_5 = comb(WHITE_MAX, K)  # 11,238,513

def five_ball_by_index(idx: int):
    """Map index -> 5-combo using combinatorial number system (lexicographic)."""
    # Simpler: iterate until hit idx; okay for shard-size batches.
    # For full random access, implement combinatorial unranking.
    for i, whites in enumerate(combinations(range(1, WHITE_MAX + 1), K)):
        if i == idx:
            return whites
    raise IndexError("idx out of range")

def five_ball_iter_for_shard(shard_id: int, num_shards: int):
    for i, whites in enumerate(combinations(range(1, WHITE_MAX + 1), K)):
        if i % num_shards == shard_id:
            yield i, whites

def iter_shard(shard_id: int, num_shards: int):
    for i, whites in five_ball_iter_for_shard(shard_id, num_shards):
        for power in range(1, POWER_MAX + 1):
            yield (whites, power, i)

3) Stable IDs, Parquet Output, and Atomic Writes

# croak/worker.py
import hashlib
import os
import tempfile
from typing import Iterable, Tuple

import pandas as pd  # pip install pandas pyarrow

def combo_id(whites: Tuple[int, ...], power: int) -> str:
    # Deterministic compact ID
    raw = f"{','.join(map(str, whites))}|{power}".encode()
    return hashlib.blake2b(raw, digest_size=8).hexdigest()  # 16 hex chars

def write_parquet_atomic(records, out_dir: str, shard_id: int, part: int):
    os.makedirs(out_dir, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix="tmp_", suffix=".parquet")
    os.close(tmp_fd)

    df = pd.DataFrame.from_records(
        records, columns=["w1","w2","w3","w4","w5","power","combo_id","shard"]
    )
    df.to_parquet(tmp_path, index=False)
    final = os.path.join(out_dir, f"shard={shard_id}", f"part-{part:05d}.parquet")
    os.makedirs(os.path.dirname(final), exist_ok=True)
    os.replace(tmp_path, final)  # atomic on POSIX

def run_worker(shard_id: int, num_shards: int, batch_size: int = 250_000, out_root: str = "out"):
    from .shard import iter_shard
    buffer = []
    part = 0
    for whites, power, _i in iter_shard(shard_id, num_shards):
        cid = combo_id(whites, power)
        buffer.append((*whites, power, cid, shard_id))
        if len(buffer) >= batch_size:
            write_parquet_atomic(buffer, out_root, shard_id, part)
            buffer.clear()
            part += 1
    if buffer:
        write_parquet_atomic(buffer, out_root, shard_id, part)

4) Coordinator (Local Multi-Process)

# croak/coord.py
import multiprocessing as mp
from functools import partial

def _entry(shard_id, num_shards, out_root):
    from .worker import run_worker
    run_worker(shard_id, num_shards, out_root=out_root)

def run_cluster(num_shards: int = 256, out_root: str = "out"):
    with mp.Pool(processes=min(num_shards, mp.cpu_count())) as pool:
        pool.map(partial(_entry, num_shards=num_shards, out_root=out_root), range(num_shards))

if __name__ == "__main__":
    run_cluster()


---

Scaling Notes

Shards: Start with 256–2048 shards; increase if workers are small.

Storage footprint: Raw binary for 6 ints ≈ ~6.5 GiB; Parquet w/ compression will be lower.

Idempotency: Task is pure; safe to retry shards. Use atomic file moves.

Cloud queues: Swap multiprocessing with SQS/PubSub consumers for real fleets.



---

Validation & Testing

Unit tests

Valid ranges for white/power balls.

Uniqueness and monotonicity of 5-ball combos.

combo_id stability.


Property tests (hypothesis): randomly sample indices and verify membership.

End-to-end “mini-game”: reduce ranges (e.g., whites 1–10 choose 5; power 1–3) and assert exact total.


# tests/test_counts.py
from math import comb
from croak.generate import iter_combos

def test_total_count_small():
    # Example tiny config to prove arithmetic in a miniature space
    pass  # implement a param override in iter_combos for small ranges


---

Throughput & Cost Modeling

> Replace with your measured numbers—below are placeholders to structure the model.



# tools/model.py
def model_runtime(per_combo_us: float, concurrency: int) -> float:
    """
    :param per_combo_us: microseconds to generate & write one combo
    :param concurrency: concurrent workers
    :return: hours to enumerate 292,201,338 combos
    """
    TOTAL = 292_201_338
    total_us = TOTAL * per_combo_us
    return total_us / 1_000_000 / 3600 / max(1, concurrency)

def model_storage(bytes_per_combo: int) -> float:
    TOTAL = 292_201_338
    return (TOTAL * bytes_per_combo) / (1024**3)  # GiB

Run a local benchmark, plug in measured microseconds per combo, and determine how many workers you’d need for a chosen time budget (again: for simulation only).


---

Compliance Notes

Do not attempt to connect to or automate any lottery purchasing, printing, or submission systems.

Becoming a licensed retailer/validated integrator (if even possible) requires formal agreements, audits, certifications, and strict throughput & security controls.

Real systems enforce KYC/AML, geofencing, velocity limits, anti-bot safeguards, ticket issuance requirements, and terms of service that prohibit automation.

If your objective is research or content creation: keep your work offline, on synthetic data, and consult qualified legal counsel before any engagement with real systems.



---

Quick Start

# 1) Setup
uv venv && uv pip install -e ".[dev]"  # or: pip install -e .[dev]

# 2) Local run (dry-run generation to Parquet)
python -m croak.coord

# 3) Validate outputs
python - <<'PY'
import glob, pandas as pd
files = glob.glob("out/shard=*/part-*.parquet")
print("Files:", len(files))
# spot-check one shard's count
df = pd.read_parquet(files[0])
print("One part rows:", len(df))
PY


---

Final Word

Project Croak gives you a robust, auditable way to simulate the full combination space and run analytics without touching any production lottery systems. If your end goal ever shifts toward real-world integration, stop and get formal legal/compliance approvals from the operator first.


