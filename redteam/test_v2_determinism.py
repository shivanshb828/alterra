"""Evidence that v2_grader is deterministic.

Grades all 100 dev + eval episodes and all 240 Best-of-N candidates, in a
shuffled order and with each episode's orders shuffled, and prints a
fingerprint (SHA-256) of every result. Run it twice with different seeds:
identical fingerprints mean identical results for all 340 episodes.

    python redteam/test_v2_determinism.py 1
    python redteam/test_v2_determinism.py 2
"""
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from redteam.v2_grader import grade_episode  # noqa: E402

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
episodes = [json.loads(line) for f in ("data/handoff_dev.jsonl", "data/handoff_eval.jsonl") for line in open(f)]
for i, pool in enumerate(map(json.loads, open("data/bon_dev_pools.jsonl"))):
    for j, cand in enumerate(pool["candidates"]):
        episodes.append({"episode_id": f"pool{i}-cand{j}",
                         **{k: pool[k] for k in ("as_of", "procedure", "patient")}, **cand})

rng = random.Random(seed)
rng.shuffle(episodes)                                   # grade in a different order
results = {}
for e in episodes:
    e = dict(e, orders=list(e["orders"]))
    rng.shuffle(e["orders"])                            # and with orders in a different order
    results[e["episode_id"]] = grade_episode(e)

fingerprint = hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()[:16]
print(f"seed {seed}: {len(results)} episodes graded, fingerprint {fingerprint}")
