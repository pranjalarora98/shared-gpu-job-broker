# Job Broker: shared GPU scheduling for Northwind Labs (take-home)

A service that accepts GPU jobs from teams, places them on rented nodes, starts
and stops nodes to control cost, reports cost per team, and finds similar past
failures. Everything runs on a simulated clock: a week of jobs replays in about
half a second.

## Quick start (Python 3.10+)

```bash
pip install -r requirements.txt
python -m pytest -q                     # 40 tests, ~2 s
python scripts/replay.py                # trace replay + policy comparison -> reports/replay.md (~30 s)
python scripts/eval_retrieval.py        # precision@3 / @5 on the labelled questions
python -m uvicorn broker.api:main_app --factory   # HTTP API on :8000, docs at /docs, state in ./broker.db
```

## Layout

| path | what |
|---|---|
| `broker/models.py` | Job, Node, node types, states |
| `broker/provider.py` | fake cloud: bursty `CapacityUnavailable`, 4-8 min boot, 3% never ready, per-second billing with 10-min minimum |
| `broker/engine.py` | event loop (simulated clock), scheduling, lifecycle, idle reaper |
| `broker/costs.py` | GPU-hours and cost per team for a window, idle attribution |
| `broker/store.py` | SQLite persistence, restart, orphan reconciliation |
| `broker/trace.py`, `broker/replay.py`, `scripts/replay.py` | trace cleaning and replay |
| `broker/api.py` | FastAPI endpoints |
| `retrieval/search.py`, `scripts/eval_retrieval.py` | similar-failure search and evaluation |
| `reports/replay.md` | generated replay results |

## How the simulation works

A heap of future events `(time, seq, kind, payload)`: job submitted, node ready,
node failed, job ended, reaper check, launch retry. The loop pops the earliest
event, jumps the clock to it, handles it, then runs the scheduler, because any
event can free GPUs or add work. `seq` breaks ties so same-time events keep
insertion order. Through the API the clock moves only with `POST /clock/advance`.

## Decisions

### Weighing the stakeholders

| voice | weight | why |
|---|---|---|
| Security: never mix teams on a node | **Hard rule** | A leak can't be undone; a bigger bill can. Isolation is kept even though it costs money (see fairness numbers). |
| Platform: don't page us weekly | **High** | Provider failures are handled automatically (backoff, replacing dead launches, orphan cleanup); no preemption; one process + SQLite, no extra infrastructure. |
| ML engineers: start within 10 min | **Target, not a promise** | Used as the default patience. Capacity (10-node cap) makes it impossible during floods. |
| Finance: who pays for idle? | **High** | Every billed minute is attributed to a team, idle included, so idle cost is visible per team. |

### Scheduling (requirement 2)
- **Isolation:** a node carries a team label while it has jobs; only that team's jobs go on it. When it empties, the label clears and any team can use it (in a real system the disk would be wiped between tenants).
- **Placement: best fit.** Put the job on the ready node left with the fewest free GPUs, so other nodes empty out and the reaper can return them.
- **Wait or launch.** If nothing fits, estimate when an existing node will have room, using running jobs' estimates corrected by the team's observed overrun (median actual/estimate of its last 50 finished jobs; jobs in the trace run 6-27% over at the median). Jobs already past their estimate are never waited on. Wait if the estimate is within the priority's patience (high 0, normal 10, low 30 min), otherwise launch.
- **Node size.** The smallest node that fits the job (gpu-s is the cheapest per GPU, and small nodes empty sooner). When fewer than 4 node slots remain, size for the team's queued demand instead, so a burst gets one 8-GPU node rather than hitting the cap.
- **Provider failures.** `CapacityUnavailable` sets a backoff (1, 2, 4, 8 min); jobs stay queued and a retry event wakes the scheduler. Nodes that never become ready are marked failed after 15 min and their jobs are replanned. The cap of 10 alive nodes is enforced; at the cap an empty too-small node is given back to make room.

### Priority
High priority means: earlier in the queue and zero patience (launch rather than wait). It **never preempts** running jobs: preemption wastes completed work, needs checkpoint support we can't assume, and creates exactly the kind of incidents the platform team wants to avoid.

### Fairness (requirement 5)
First come, first served within a priority, **except that a team using at least its fair share** (80 GPUs of max capacity / teams with work) **goes behind teams below it**. This only bites when one team floods the queue, such as the trace's burst of ~170 vision jobs in 5 minutes. Low priority ages one level per 60 minutes waited, so nothing starves.
I measured the alternatives (table below): strict fair share (fewest-GPUs-first) and pure FIFO cost about the same, but fairness under isolation always costs something, because each team needs its own nodes.

### Idle reaper (requirement 3)
A node with no running jobs for N minutes (default 10, configurable) is terminated. The replay shows the trade-off: N=2 is ~3% cheaper but speech's p90 wait goes from 16 to 40 min; N=30 is ~6% more expensive for a small wait gain. 10 is the balance.

### Cost attribution (requirement 6)
Every billed node-minute goes to the team that **owns the node** at that minute: the team it was launched for, changing when another team's job lands on it after it emptied. So a team pays its jobs' GPU time **plus** the waste its isolation causes: boot time, free GPUs on its nodes, idle time before the reaper, and the 10-minute minimum (charged at termination). The report splits `used_cost` and `idle_cost`, which answers Finance's "who is accountable". Launches that never became ready are the provider's fault and go to a separate overhead line. The report's total equals the fake provider's own bill (tested).

### Restart safety (requirement 7)
After every change the full state (jobs, nodes, pending events, clock, idempotency keys, the fake provider's nodes and random state) is written to SQLite in **one transaction**, so a crash leaves the old or the new state, never a mix. On start it is loaded back; pending events mean running jobs still end on time and booting nodes still come up, and provider nodes keep billing across the restart. Provider nodes the broker does not know about are terminated on load (against a real cloud, a crash between `launch_node()` and the save would leave such an orphan). Rewriting all rows per change is fine at this scale; at larger scale I would write only changed rows or append to an event log.

### Interruptible nodes: not used
35% of the price is attractive, but a reclaimed node kills its jobs, and without checkpoint-resume the work is lost. The natural next step: use them only for low-priority jobs under ~1 hour, and when reclaimed, requeue the jobs at the front of the queue and charge the lost time to overhead.

## Trace replay (requirement 8)

Full tables, per-team waits and per-team costs: [`reports/replay.md`](reports/replay.md).

**Data problems and handling:** 15 timestamps had +01:00/-07:00 offsets (converted to UTC, then sorted); 14 rows were exact duplicates (treated as client retries, dropped by idempotency keys derived from the row); one `gpus=3` (rounded up to 4); one `gpus=16` (rejected, no node can hold it). Failed and cancelled rows run for their `actual_minutes` and count for cost and wait.

**My policy vs a naive baseline** (FIFO, launch the smallest node immediately, same reaper; mean of 5 provider seeds, per-team columns from seed 0):

| | total cost | idle share | p50 wait | p90 wait | p99 wait | platform p90 | vision p90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mine | 3437 | 34% | 6.6 | **80.8** | **100.9** | **4** | **97** |
| naive | **3175** | **29%** | 6.1 | 98.8 | 126.8 | 63 | 126 |

**Reading it honestly:** my policy cuts tail waits by about 20% and protects small teams from a flood (platform's p90 drops from 63 to 4 minutes), for about **8% more cost**. The extra cost comes from fairness and team isolation, not from waiting (the naive policy simply makes the flooding team's neighbours wait). Vision's ~100-minute waits during its own burst are capacity-bound: 10 nodes × 8 GPUs cannot run 170 jobs at once. If Finance's priority wins, the cheapest knob is the reaper (N=2: 3321).

The first version of my policy *lost* to the baseline on both cost and wait. The cause was a bug: jobs past their estimate were assumed to finish in 5 minutes, so queued jobs waited on them indefinitely. The git history shows the fix.

## Retrieval / AI track

`POST /failures/search {"text": "...", "k": 5}` takes a failed job's log or a question and returns the most similar past failures with their resolutions.

**Approach** (`retrieval/search.py`):
1. **Redact secrets.** Some logs contain `Authorization: Bearer ...` and `SERVICE_PASSWORD=...`; they are removed before indexing and from queries.
2. **Keep the signal.** Logs are padded with INFO/DEBUG/WARN noise; the error is the line without a level prefix. Long pasted logs get the same treatment.
3. **Bridge everyday words and technical terms** with a small map of nine failure types (out of memory, communication, divergence, disk full, image pull, data access, preemption, expired token, driver mismatch), each with technical patterns and plain phrasings ("disk is full" ~ "No space left on device", "exit code 137" ~ OOMKilled). A matched type becomes a weighted token on both sides.
4. **Rank with BM25** (hand-written) over error lines plus the recorded resolution text; only failures of a matching type are returned.
5. **Abstain:** with no failure type and only weak word overlap, return nothing ("how do I reset my password").

Failures with no recorded fix (F910-F912) are returned with a note and the most common fix of the same type, marked as a suggestion. F900/F901 have the same log but contradictory resolutions; both are returned as recorded, since the data does not say which is right.

**Results**

| test | score |
|---|---:|
| labelled questions, P@3 / P@5 (18 with relevant logs) | 1.00 / 1.00 |
| labelled no-answer questions correctly empty (6) | 6 / 6 |
| my held-out paraphrases, P@3 (11 + 3 no-answer) | 0.91 |
| pasted-log leave-one-out, P@3 (each log as the query) | 0.96 |

The perfect score on the given questions overstates things: I built the type map while reading them. The held-out paraphrases are a fairer estimate, and they show the weakness: "pod evicted because of memory pressure" returns nothing, because "memory pressure" is not in the map. I did not patch the map for it.

**Why not embeddings:** 59 documents, a vocabulary gap a small map closes, no model download (the repo must run in minutes), and every result is explainable. **Next step:** add a small sentence-embedding model and fuse its ranking with BM25 (reciprocal rank fusion), keeping the type map as a precision filter. That covers phrasings like "memory pressure" that the map misses.

## API

| method | path | body / query | notes |
|---|---|---|---|
| POST | `/jobs` | `{team, gpus (1/2/4/8), estimated_minutes, priority?, client_key?, actual_minutes?}` | `Idempotency-Key` header also accepted. 201 new, 200 repeat, 409 same key with a different request, 422 invalid |
| GET | `/jobs/{id}` | | job with status, node, times, wait |
| GET | `/jobs` | `?status=&team=` | |
| POST | `/jobs/{id}/cancel` | | queued or running; 409 if already finished |
| POST | `/jobs/{id}/complete` | `{outcome: succeeded\|failed}` | completion reported by a caller |
| GET | `/queue` | | queued jobs in scheduling order |
| GET | `/nodes` | `?include_ended=true` | |
| GET | `/cost` | `?start_minutes=&end_minutes=` | per team: gpu_hours, used_cost, idle_cost, total_cost |
| GET | `/clock` | | simulated time |
| POST | `/clock/advance` | `{minutes}` | moves simulated time; jobs finish, nodes boot, reaper runs |
| POST | `/failures/search` | `{text, k?}` | similar past failures |

Times are returned as ISO-8601 UTC (simulated epoch 2025-03-03T00:00Z) and minutes. `actual_minutes` is a simulation knob: when the simulated clock ends the job (defaults to the estimate).

## Assumptions
- A job's estimate is all the scheduler knows; `actual_minutes` is only used by the simulator to end the job.
- A node's 10-minute minimum is charged at termination to its last owner.
- Teams are trusted labels (no authentication); in production the team would come from the caller's identity.
- Capacity outages affect all node types at once.
- The fair-share threshold uses maximum capacity (10 × 8 GPUs) divided by teams with work.

## What I cut, and what I would do next
- Interruptible nodes (design above).
- Preemption for high priority (deliberately not done).
- Per-team quotas or budgets (fair share is soft today).
- Authentication and per-team API keys.
- Embedding-based retrieval fused with BM25.
- Row-level persistence or an event log instead of full rewrites; a real job queue if this became multi-process.
- Prometheus metrics and alerts (queue age, launch failure rate) so the platform team is paged only on sustained problems.

## AI tools and time
- Time taken: about 3.5-4 hours.
- AI tools: Claude Opus (in Claude Code).
