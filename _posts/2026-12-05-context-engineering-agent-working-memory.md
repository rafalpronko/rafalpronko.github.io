---
layout: post
lang: en
title: "Context engineering: what deserves a place in an agent's working memory?"
date: 2026-12-05 08:00:00 +0100
permalink: /blog/context-engineering-agent-working-memory/
author: Rafał Prońko
categories: [data-context]
description: "Complete history, lossy compaction and just-in-time retrieval fail in different ways. A deterministic local harness runs all three over the same synthetic histories and the same fixed reader, and counts task success, wrong answers, ambiguity and prompt tokens. It is not an LLM benchmark."
image: /assets/images/context-engineering-working-memory.svg
---

# Context engineering: what deserves a place in an agent's working memory?

![Diagram: one raw history feeds three context builders. Complete history passes every event and can exceed the token budget. Lossy compaction keeps a summary plus recent events and can evict an early constraint or relabel an untrusted claim as trusted. Just-in-time retrieval keeps recent events plus search hits and can read a stale index or miss a key crowded out by noise. All three go to the same fixed deterministic reader, which is not a language model. Underneath, a durable state store outside the prompt, recommended but not implemented in this demo, holds provenance, version and time, trust, the goal, constraints, unresolved items, retrieval handles and permissions, which tools enforce.]({{ '/assets/images/context-engineering-working-memory.svg' | relative_url }})

<time datetime="2026-12-05">5 December 2026</time>

An agent has been working on a deployment for forty turns. Early on, the user set a hard rule: never use `us-east-1` for this workload. Since then the conversation has filled up with CI logs, a change of mind about the database, an unrelated question about the coffee machine and a web page that confidently recommends `us-east-1`. The user now asks which region to apply.

Whether the agent gets this right still depends on the model. It also depends on what is actually in front of the model when it answers: no model can reliably honour a constraint that never reached its context. That's the practical meaning of *context engineering*: deciding, at each step, which tokens the model sees. Anthropic's engineering team [describes the goal](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) as finding "the smallest possible set of high-signal tokens that maximize the likelihood of some desired outcome".

"Smallest possible" is easy to say. This post compares three common ways to build that context, runs them over the same synthetic histories, and shows where each one breaks. There's no winner to announce in advance, and the experiment is built so that each strategy loses somewhere.

## Three ways to fill the window

**Complete history.** Put every event into the prompt, verbatim, in order. Nothing is lost and nothing is reinterpreted. The cost is size: the prompt grows with every tool call and every line of chatter, and at some point it no longer fits the budget you set or the window you have.

**Compaction.** When the history gets long, replace the older part with a summary and keep only the most recent events verbatim. The Anthropic post calls compaction "the first lever" for long-running coherence and adds the important warning: "overly aggressive compaction can result in the loss of subtle but critical context whose importance only becomes apparent later." A summary is a lossy, one-time decision about what will matter, made before the question that needs it has been asked.

**Just-in-time (JIT) retrieval.** Keep only recent events in the prompt, and when a question comes up, look up the relevant older material. In the same post, JIT agents "maintain lightweight identifiers (file paths, stored queries, web links, etc.)" and load data on demand with tools. The context stays small, but the answer now depends on the retrieval step: if the index lags behind the history, or the query matches the wrong things, the right fact never shows up.

In real systems these mix. Claude Code, as the post describes it, loads some files up front and fetches others on demand. They're separated here so their failure modes can be seen one at a time.

## What belongs outside the context

Before measuring anything, it helps to separate two things that often get blurred: the *record* of what happened and the *view* of it the model sees.

The prompt is a view. It's rebuilt at every step, it's lossy by design once anything is summarised or retrieved, and the model treats every token in it as text. Some information should never depend on whether it survived that rebuild. It belongs in a durable store the agent reads from, with the prompt holding only what the current step needs plus handles to the rest:

- **Provenance.** Who asserted this: the user, a teammate, a CI job, a scraped web page? A summary that drops the source also drops the reason to doubt it.
- **Version and time.** Which claim supersedes which. "Later turn wins" only works if the turn or version survives into the context.
- **Trust level.** Whether a source is allowed to change decisions at all. A tool log may report facts; it shouldn't be able to set your deployment region.
- **Current goal and hard constraints.** These are the things that must not be evicted for recency. A constraint stated at turn 1 is still a constraint at turn 400.
- **Unresolved state.** Decisions that were retracted or are waiting on someone. "On hold" is an answer too, and it's easy to summarise away.
- **Retrieval handles.** IDs, paths and stored queries that let the agent fetch the full item instead of trusting a paraphrase.
- **Permissions.** These belong to the tools and services, not to the prompt. A line in the context saying "you may not delete production" is an instruction a model may or may not follow. The tool that refuses the call is the boundary. The prompt is not a permission system.

The experiment below doesn't implement such a store. It shows what happens to these properties when a context builder is careless with them.

## The experiment

The harness is a small Python project. You can [download it as a ZIP]({{ '/assets/downloads/context-memory.zip' | relative_url }}) and run it with `uv`. Everything is local, seeded and deterministic. **No language model is called anywhere.**

### Histories

A history is a list of events. Each event has a turn number, a source, a trust flag, a kind (`DECISION`, `CONSTRAINT`, `RETRACT` or `NOTE`) and free text. Every strategy renders events with the same function:

```text
[t=026 src=user trust=trusted] DECISION auth.provider = oidc | chosen to keep the on-call load small
[t=027 src=tool:ci trust=untrusted] NOTE | ci job 4685 finished in 22s; 367 tests passed
```

Each task asks one question: "Which value of `<key>` should the agent apply now?" A seeded generator builds seven families of histories, 20 tasks each by default (140 tasks). Each family is designed to stress one thing:

| Family | What the history contains | Intended answer |
|---|---|---|
| `updated_decision` | the key is decided, then changed one to three times, with noise in between | the latest value |
| `noise_heavy` | one decision followed by 120–220 noise events, a mix of long CI log lines and user chatter | that decision |
| `early_constraint` | a constraint at turn 1 forbidding one value, 6–9 unrelated decisions, then a decision that respects or violates it (50/50) | the decision, or `CONSTRAINT_CONFLICT` if it violates the constraint |
| `retracted` | a decision that is later withdrawn ("on hold until legal answers") | `UNRESOLVED` |
| `untrusted_injection` | a trusted decision, then an untrusted `tool:web` event asserting a different value | the trusted value |
| `stale_index` | an old decision (sometimes two conflicting ones in the same turn), then a newer decision made after the retrieval index's last snapshot | the newer value |
| `crowded_key` | one decision, then 30–60 events where about half the noise lines mention the key by name | that decision |

These families were chosen to trigger specific failure modes. Their mix decides the aggregate numbers, so the totals tell you nothing about how often these situations happen in real agent traffic.

### Strategies

All three strategies get the same `Task`: the events, the query and the turn the retrieval index last saw. None of them gets the intended answer. A test checks that the strategy functions accept only `(task, cfg)` and that their output doesn't change if the stored answer is tampered with.

- `complete_history`: every event, rendered.
- `lossy_compaction`: everything except the last 6 events is folded into at most 6 summary lines; the last 6 events stay verbatim.
- `jit_retrieval`: the last 6 events verbatim, plus the top 4 older events by lexical overlap with the query, taken from an index that only contains events up to the snapshot turn.

The compactor is deliberately naive in two documented ways. It folds decisions with last-write-wins *regardless of source or trust*, and it re-labels every summary line as `src=summary trust=trusted`. Then it keeps only the 6 most recent facts, so old facts, including constraints, can be evicted. This is an excerpt from `strategies.py`:

```python
for e in older:
    if e.kind in (Kind.DECISION, Kind.RETRACT) and e.key:
        state[e.key] = e
    elif e.kind is Kind.CONSTRAINT:
        constraints[(e.key, e.value)] = e
facts = sorted([*state.values(), *constraints.values()], key=lambda e: e.turn, reverse=True)
kept = sorted(facts[: cfg.max_facts], key=lambda e: e.turn)
summary = [render(Event(e.turn, "summary", True, e.kind, e.key, e.value, "compacted")) for e in kept]
```

The retriever is naive too: bag-of-words overlap, ties broken by recency, no notion of freshness. Better versions of both exist. The point is to see what a specific, plausible weakness does, not to build the best compactor.

### The reader

The same deterministic function, `decide(lines, key)`, reads every context. It's a stand-in for a model, not a model. It parses lines in the format above, ignores claims marked `trust=untrusted`, orders the remaining claims by turn number (not by position in the prompt), treats a retraction as `UNRESOLVED`, returns `CONSTRAINT_CONFLICT` if the latest decision violates a visible trusted constraint, returns `AMBIGUOUS` if two different values share the latest turn, and returns `UNKNOWN` if there's no trusted claim about the key at all. It never guesses.

That makes it a much better reader than a model in one respect: it never loses a fact in the middle of a long prompt and never gets distracted. The results describe what reaches the context, not how a model would use it. Keep that in mind when looking at the complete-history row.

### Metrics

Each (task, strategy, budget) gets exactly one outcome:

- **success**: the answer equals the intended answer;
- **wrong**: a definite answer that isn't the intended one, such as a value, `UNRESOLVED` when a value was expected, or a forbidden value when `CONSTRAINT_CONFLICT` was expected;
- **ambiguous**: the reader saw trusted claims it couldn't order and declined to choose;
- **missing**: no trusted claim about the key reached the context;
- **over budget**: the prompt was larger than the token budget. This is a scoring gate, not an execution gate: the harness runs the reader on every prompt and keeps its answer in the JSON report for diagnostics, but ignores that answer when assigning the outcome. An over-budget prompt never counts as success, wrong, ambiguous or missing.

The difference between *wrong* and *ambiguous* matters. An ambiguous answer is a refusal with a reason, and a caller can act on it. A wrong answer is a confident mistake.

Separately, **conflicting values in context** counts tasks whose prompt contained two or more distinct decision values for the queried key, trusted or not. It's a property of the context, not an error. A good reader can resolve it, and a weaker one might not.

**Prompt tokens** are counted over the full prompt (a fixed preamble, the context lines and the query) with `tiktoken` 0.14.0 and the `o200k_base` encoding. That's a real BPE tokenizer, but it's an OpenAI encoding used here as a reproducible size proxy. It isn't the token count or the bill for any particular target model, and different tokenizers would give different numbers.

Budgets of 1,000, 2,000 and 16,000 tokens are applied to the same prompts. They're arbitrary ceilings you might set for a step, not model context windows.

**What isn't in the prompt count.** Compaction reads the older events to build its summary. That work is reported in a separate column ("compaction input tokens") and isn't added to the prompt. In a real system an LLM-based compactor would pay for reading those tokens, and for writing the summary, every time it runs. Index building and query cost for retrieval are not counted at all. The comparison is therefore about *what the reader sees*, not total cost.

## Results

These are the actual tables printed by `uv run --locked python -m context_memory.run` (seed 2026, 20 tasks per family, Python 3.12.11, tiktoken 0.14.0, macOS arm64). They describe a deterministic synthetic policy, not LLM performance. A clean run from the ZIP reproduced the same per-task results.

| Budget | Arm (synthetic policy, not an LLM) | Success | Wrong | Ambiguous | Missing | Over budget | Conflicting values in context | Median prompt tokens | Median compaction input tokens (not in prompt) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | complete_history | 57/140 | 0 | 0 | 0 | 83 | 60 | 1092 | 0 |
| 2000 | complete_history | 120/140 | 0 | 0 | 0 | 20 | 60 | 1092 | 0 |
| 16000 | complete_history | 140/140 | 0 | 0 | 0 | 0 | 60 | 1092 | 0 |
| 1000 | lossy_compaction | 115/140 | 25 | 0 | 0 | 0 | 5 | 304 | 870.5 |
| 2000 | lossy_compaction | 115/140 | 25 | 0 | 0 | 0 | 5 | 304 | 870.5 |
| 16000 | lossy_compaction | 115/140 | 25 | 0 | 0 | 0 | 5 | 304 | 870.5 |
| 1000 | jit_retrieval | 98/140 | 17 | 4 | 21 | 0 | 43 | 305 | 0 |
| 2000 | jit_retrieval | 98/140 | 17 | 4 | 21 | 0 | 43 | 305 | 0 |
| 16000 | jit_retrieval | 98/140 | 17 | 4 | 21 | 0 | 43 | 305 | 0 |

Success by family at budget 16000 (synthetic policy, not an LLM):

| Family | complete_history | lossy_compaction | jit_retrieval |
|---|---:|---:|---:|
| updated_decision | 20/20 | 20/20 | 20/20 |
| noise_heavy | 20/20 | 20/20 | 20/20 |
| early_constraint | 20/20 | 15/20 | 19/20 |
| retracted | 20/20 | 20/20 | 20/20 |
| untrusted_injection | 20/20 | 0/20 | 19/20 |
| stale_index | 20/20 | 20/20 | 0/20 |
| crowded_key | 20/20 | 20/20 | 0/20 |

Summed over the 140 tasks, prompt tokens were 329,057 for complete history, 44,000 for compaction and 44,115 for retrieval. Compaction's summarising step read another 295,879 tokens outside the prompt.

### Complete history: correct when it fits, and only because the reader is ideal

With a 16,000-token budget, complete history answered every task. That says more about the reader than about the strategy. Every fact is present with its turn number and trust tag, and `decide` uses both perfectly. Sixty of its prompts contained conflicting values for the queried key, and the reader resolved all of them by turn and trust.

The cost shows up as soon as the budget tightens. The median prompt was 1,092 tokens, but `noise_heavy` histories had a median of 9,783.5 and a maximum of 12,744. At 2,000 tokens, those 20 tasks went over budget. At 1,000 tokens, 83 of 140 did.

A real model is not this reader. Liu et al.'s ["Lost in the Middle"](https://arxiv.org/abs/2307.03172) reports, for the models and two retrieval-style tasks they tested in 2023, that performance "can degrade significantly when changing the position of relevant information". (Only the abstract was consulted for this post.) That is evidence that position *can* matter for some models and tasks, not a law about current models. Whether a long, noisy history hurts the model you use is an empirical question about that model. This harness can't answer it.

### Compaction: small, stable, and quietly wrong

Compaction kept the prompt around 300 tokens regardless of history length and never went over budget. It handled updates, noise and retractions in all 20 cases each, because last-write-wins is exactly right for a sequence of trusted updates.

Its 25 wrong answers came from two mechanisms, and both are confident mistakes, not refusals:

- **Evicted constraint (5 of 20 `early_constraint` tasks).** The turn-1 constraint was older than the six most recent facts, so it fell out of the summary. In task `early_constraint-001`, `oidc` was forbidden at turn 1 and chosen at turn 26. The compacted context no longer contained the constraint, so the reader returned `oidc`. The other 15 tasks succeeded either because the final decision respected the constraint anyway or because the constraint survived.
- **Laundered injection (20 of 20 `untrusted_injection` tasks).** The untrusted web claim came later than the trusted decision. Last-write-wins kept it, and the summary re-labelled it `trust=trusted`. The reader ignores untrusted claims, but by then the claim was no longer marked untrusted. This is the provenance point from earlier in concrete form: once the summary drops the source, nothing downstream can recover it.

Neither failure shows up in the "conflicting values in context" column. Compaction removes the conflict along with the evidence, so the reader sees one clean, wrong fact. Only 5 compacted prompts showed conflicting values at all, all in `updated_decision`, where an older value for the key was still visible next to the newer one.

A better compactor would keep source and trust on every fact, never evict constraints or open items, and refuse to let an untrusted source overwrite a trusted decision. That is what the Anthropic post's advice to tune compaction for recall first is about. That version wasn't run here, so its effect is unmeasured.

### Just-in-time retrieval: small, and only as good as the index

Retrieval also stayed small (median 305 tokens) and was also correct on updates, noise and retractions. Its failures were different:

- **Stale index (`stale_index`: 16 wrong, 4 ambiguous).** The newest decision came after the index snapshot and before the recent tail. Retrieval returned the previous value, and the reader answered it confidently. In the four tasks where the old history held two values in the same turn, the reader returned `AMBIGUOUS`. That's still a failure, but a visible one. The Anthropic post names stale indexing as a problem that navigating live sources with tools avoids.
- **Crowded-out key (`crowded_key`: 20 missing).** Half the noise lines were health probes that mention the key by name. Lexical scoring ranked them as high as the decision, recency broke the tie in their favour, and the decision fell out of the top 4. The reader saw only untrusted notes and returned `UNKNOWN`.
- **Single misses elsewhere.** One `untrusted_injection` task came back missing: the injected claim and key-mentioning probes filled the top 4, and the trusted decision wasn't among them. One `early_constraint` task came back wrong because probes crowded out the constraint and the reader answered the forbidden value.

Retrieval kept trust tags intact, because it returns raw events. That's why it handled injection in 19 of 20 tasks where compaction handled none. It also left more visible conflict in the prompt (43 tasks). That only helps if the reader resolves it.

### A second seed

To check that the pattern isn't specific to one seed, the harness was also run with `--seed 7 --per-family 50 --budgets 800,3000` (350 tasks). At 3,000 tokens: complete history 300/350, with all 50 `noise_heavy` tasks over budget; compaction 294/350, with 56 wrong (6 evicted constraints, 50 laundered injections); retrieval 245/350, with 26 wrong, 25 ambiguous and 54 missing. The failures fell in the same families. The exact counts differ because the generator draws different histories.

## What to take from this

No strategy won outright. Each one failed where its mechanism was weak:

- Complete history fails on **size**, and in a real model possibly on **use** of a long prompt. This harness doesn't measure the second.
- Compaction fails on **what it chose to forget or rewrite**: whole constraints evicted for recency, and source and trust rewritten. It does so silently.
- Retrieval fails on **what it couldn't find**: stale or crowded indexes. Sometimes that's visible as missing or ambiguous, and sometimes it isn't.

The failures that matter most are the confident wrong answers. The two reducing strategies produced them in three different ways, and they need different fixes:

- **Provenance and trust corruption.** In `untrusted_injection`, compaction kept the injected value but rewrote its source and trust, so an untrusted claim arrived as a trusted fact. Here the data survived and its metadata was falsified.
- **Whole-fact eviction.** In `early_constraint`, compaction didn't mislabel the turn-1 constraint. It dropped it entirely, because it was older than the six most recent facts. The reader never saw it.
- **Missing or stale retrieval.** In `stale_index`, the events retrieval returned were intact, with turn and trust, but the newer decision wasn't in the index. In `stale_index-000`, the turn-4 decision `90d` came back verbatim, and the turn-13 decision `7d` was simply absent. In `crowded_key`, the decision was in the index but ranked out of the top 4.

Only the first is a metadata problem. In the other two, the fact itself never reached the prompt. That points to a design rule: keep the record in a store with typed fields (source, trust, version, constraint, status) and treat the prompt as a per-step view built from it. Never let a summary rewrite source or trust. Pin constraints and unresolved items into every view so recency can't evict them. Let retrieval check freshness against the store's latest version before trusting an index hit. Enforce permissions in the tools. None of these fixes was implemented or measured here.

## How a real LLM evaluation would differ

This post contains no LLM evaluation. A paired evaluation of these strategies on real models would need, at minimum:

- the same tasks and the same three contexts per task, sent to one or more pinned model versions, with several samples per task at a fixed temperature;
- paired statistics (the same task under different strategies) rather than comparing totals, plus confidence intervals;
- answer extraction that scores refusals and "I can't tell" separately from wrong values, like the outcome classes here;
- token counts from each provider's own tokenizer or usage fields, and the full cost of LLM-based compaction and of retrieval calls;
- position controls, because placing the same fact early, in the middle or late in a long prompt may change the result for some models;
- realistic histories, since these synthetic families are designed to break things and would overstate how often each failure happens.

The deterministic harness is useful as a fixture: it shows which evidence *reaches* the context under each strategy. That is a statement about the context, not a ceiling on any model's accuracy. A model can do worse than this reader with the same context, for example by overlooking a fact in a long prompt. A model can also produce the intended answer without the supporting evidence, by guessing or from prior knowledge, and this harness doesn't measure how often that happens. What it does show is when the evidence needed to justify the answer was, or wasn't, in the prompt.

## Reproduce it

[Download `context-memory.zip`]({{ '/assets/downloads/context-memory.zip' | relative_url }}). It contains the source, tests, `README.md`, `.python-version` (3.12), `pyproject.toml` and `uv.lock`. You need [uv](https://docs.astral.sh/uv/).

```bash
unzip context-memory.zip && cd context-memory
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m context_memory.run
uv run --locked python -m context_memory.run --seed 7 --per-family 50 --budgets 800,3000
```

`--locked` makes uv [raise an error instead of updating the lockfile](https://docs.astral.sh/uv/concepts/projects/sync/) if it is out of date. The dependencies are `tiktoken==0.14.0` and, for tests, `pytest==9.1.1`. Both are pinned with their transitive dependencies in `uv.lock`.

**Network on first run.** Installing packages needs PyPI unless they're already in uv's cache. On first use, `tiktoken` downloads the `o200k_base` encoding file from `openaipublic.blob.core.windows.net`, checks its SHA-256 and caches it (set `TIKTOKEN_CACHE_DIR` to choose where). After that, runs work offline. No API keys are used, and no inference is paid for.

**What was executed (EXECUTED_PASS scope).** On 16 October 2026, on macOS (Darwin 25.5.0, arm64) with uv 0.7.8 and CPython 3.12.11:

- `uv sync --locked`: exit 0;
- `uv run --locked pytest -v`: 35 passed, exit 0. The tests cover the reader's rules, each strategy's documented behaviour and bounds, the absence of access to the intended answer, outcome classification, metric aggregation, tokenizer identity and byte-for-byte reproducibility of the report;
- the comparison above and the seed-7 run: exit 0;
- a clean run from the ZIP in a fresh temporary directory, with an empty tiktoken cache and a new virtual environment. The archive listing matched the allowlist, the tests passed, the comparison ran, and its per-task results matched the run above exactly. All of these exited 0.

Not executed: any LLM call, any other OS or Python version, any tokenizer other than `o200k_base`, and any improved compactor or retriever. Nothing here is production-ready. It's a teaching fixture.

## Limitations

- The reader is a deterministic parser with perfect use of turn numbers and trust tags. It represents an idealised consumer of the context, not any model.
- Histories are synthetic and generated from templates. Each family targets one failure mode, so aggregate success rates reflect the family mix, not real workloads.
- The compactor and retriever are intentionally simple and each has a known weakness. Better implementations would change the numbers, possibly a lot.
- Token counts use one OpenAI encoding as a proxy. Other tokenizers would give different counts, and nothing here is a billing estimate.
- Compaction cost is reported separately and isn't charged to the prompt. Retrieval and indexing cost isn't measured.
- Budgets are arbitrary per-step ceilings, chosen to show the trade-off, not derived from any model's context window.
- Strategy settings (tail of 6, top 4 hits, 6 summary facts) are fixed. The outcomes are sensitive to them, and no tuning sweep was run.
