# openclaw-skeptical-retrieval

**Memory as evidence, not context noise.**

A design pattern + implementation guide for decay-weighted, recall-aware memory retrieval in OpenClaw agent setups.

Most AI memory systems treat every stored fact as equally reliable. A note from six weeks ago ranks the same as one from yesterday. A snippet that's never been useful gets injected because it keyword-matched.

This pattern fixes that.

---

## The Problem

Standard `memory_search` returns top-N results by semantic similarity alone:

- A fact logged 6 weeks ago = a fact logged yesterday (same weight)
- A snippet that's matched 20 times and been ignored each time gets injected again
- There's no signal for "I'm not very confident in this one"

Memory behaves like a filing cabinet. It should behave more like a witness.

---

## The Solution: Composite Scoring

Replace flat semantic top-N with a composite score:

```
composite = semantic_score × recency_weight × recall_weight
```

### Recency weight — exponential decay

```
recency_weight = e^(−λ × days_since_update)
```

Different file types decay at different rates:

| File type | λ | Half-life | Rationale |
|---|---|---|---|
| Stable facts (preferences, infrastructure, client context) | 0.02 | ~35 days | Changes rarely — slow decay appropriate |
| Active project state (sprints, streams, deadlines) | 0.05 | ~14 days | Changes frequently — standard decay |
| Session logs / conversation history | 0.03 | ~23 days | Rich source of ideas; needs time to be mined before fading |
| Operational state (todos, open items) | 0.08 | ~9 days | Stales quickly; 9 days avoids hard calendar-week cliff |

A fact updated today: weight 1.0  
A stable-tier fact not touched in 35 days: ~0.5  
An ops-tier fact not touched in 9 days: ~0.5

### Recall weight — logarithmic boost

```
recall_weight = 1 + log(1 + recall_count)
```

| Recall count | Weight |
|---|---|
| 0 (never recalled) | 1.0 (neutral) |
| 1 | ~1.69 |
| 5 | ~2.79 |
| 10 | ~3.40 |

Logarithmic: frequently-recalled snippets get a nudge, not domination.

### Confidence threshold

Only inject if `composite > threshold`:
- **Phase 0–1 (soft start): 0.25** — before recall stats exist, avoid silent failures
- **Phase 2+ (tighten): 0.35** — once 2+ weeks of recall data is available

---

## Implementation

### Step 1: Add retrieval discipline to your agent's SOUL.md / instructions

```markdown
## Memory Retrieval Discipline

Treat memory_search results as hints, not facts. Apply skeptical retrieval:

- **Recency matters.** A snippet not updated in 30+ days should be verified before acting on it.
- **Recall history matters.** Snippets cited repeatedly are stronger signal than ones never used.
- **Composite confidence threshold: 0.25 (soft start).** Weight each result by semantic × recency × recall. 
  Suppress low-confidence results.
- **Tighten to 0.35** once recall-stats.json has 2+ weeks of data.

When memory contradicts reality: memory is wrong. Update the file before proceeding.
```

This is Phase 0 — zero cost, immediate improvement.

### Step 2: Track recall stats (Phase 1)

Create `memory/recall-stats.json`:

```json
{
  "snippets": {
    "memory/infrastructure.md#L21": {
      "lastRecalled": "2026-04-01",
      "recallCount": 12
    },
    "memory/clients.md#L5": {
      "lastRecalled": "2026-03-28",
      "recallCount": 3
    }
  },
  "lastUpdated": "2026-04-01T14:00:00Z"
}
```

Key format: `<filepath>#L<line>` — matches the citation format `memory_search` returns.

Your nightly memory consolidation agent (AutoDream) scans session transcripts for memory citations and increments the count for each one that was actually used.

### Step 3: Apply composite scoring (Phase 2)

Post-process `memory_search` results before using them:

```python
import math
from datetime import datetime

def recency_weight(file_path, lambda_val):
    days_old = (datetime.now() - file_last_modified(file_path)).days
    return math.exp(-lambda_val * days_old)

def recall_weight(citation, recall_stats):
    count = recall_stats.get(citation, {}).get("recallCount", 0)
    return 1 + math.log(1 + count)

LAMBDA = {
    "stable": 0.02,       # leo.md, infrastructure.md, clients.md
    "active": 0.05,       # wren.md, streams.md, deadlines.md
    "session_log": 0.03,  # YYYY-MM-DD.md daily logs
    "ops": 0.08,          # open-items.md
}

def composite_score(result, recall_stats):
    λ = file_lambda(result.path)  # map path to decay tier
    r = recency_weight(result.path, λ)
    rec = recall_weight(result.citation, recall_stats)
    return result.semantic_score * r * rec

# Filter and re-rank
results = memory_search(query)
scored = [(r, composite_score(r, recall_stats)) for r in results]
filtered = [(r, s) for r, s in scored if s > 0.25]
top = sorted(filtered, key=lambda x: x[1], reverse=True)[:5]
```

In an OpenClaw agent context, this is a reasoning step, not a code change — the model applies the heuristic when deciding which retrieved snippets to trust and use.

---

## Rollout Phases

| Phase | What | Cost |
|---|---|---|
| **0** | Add retrieval discipline to SOUL.md/instructions | Zero — immediate |
| **1** | AutoDream tracks recall counts in recall-stats.json | Low — 1 cron update |
| **2** | Composite scoring applied in retrieval reasoning | Low — reasoning step |
| **3** | Suppressed snippets logged + pruned by AutoDream | Optional |

---

## Why 9 days for ops, not 7?

7 days aligns exactly with the calendar week. If a task was updated last Monday and you check on the following Monday, it's right at the half-life cliff. With long weekends and variable work patterns, a 9-day half-life gives 2 days of overlap — the item stays retrievable across a long weekend without decaying to near-zero.

---

## Related

- [openclaw-autodream](../openclaw-autodream) — the nightly memory consolidation agent that feeds recall-stats.json
- Inspiration: [Attention Residuals paper](https://arxiv.org/abs/2603.15031) (Kimi/Moonshot) — selective weighted aggregation over depth vs uniform accumulation

---

## Status

- **Phase 0:** ✅ Live
- **Phase 1:** 🔲 Planned — next AutoDream update
- **Phase 2:** 🔲 Planned
- **Phase 3:** 🔲 Optional/future

---

## License

MIT
