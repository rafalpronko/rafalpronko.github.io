---
layout: post
lang: en
title: "One agent or many? A controlled experiment in task decomposition"
date: 2026-12-05 08:01:00 +0100
permalink: /blog/one-agent-or-many/
author: Rafał Prońko
categories: [agents]
description: "Splitting work across agents changes three things at once: how the task is decomposed, how much budget is spent and how much runs concurrently. A small deterministic simulator separates them, shows where decomposition helps and where it breaks, and leads to a paired protocol for testing real models fairly."
image: /assets/images/one-agent-or-many.svg
---

# One agent or many? A controlled experiment in task decomposition

![Diagram: the same task runs under the same total budget and per-agent context limit. Left, one agent reads the spec once and does parts a to d in order; effort is S plus all work, and one context must hold everything. Right, an orchestrator reads the spec and plans, four workers each reread the spec and do one part, a decision passed between parts needs a handoff (the worker waits for the whole previous wave) or is guessed, and the orchestrator merges each result; effort adds n times S, P, n times M and H per handoff. A bottom band lists four things to keep apart: architecture, execution concurrency, budget and model capability. All quantities are simulated units.]({{ '/assets/images/one-agent-or-many.svg' | relative_url }})

<time datetime="2026-12-05">5 December 2026</time>

"Should this be one agent or a team of subagents?" The published evidence points both ways.

Anthropic reported that its multi-agent research system, with Claude Opus 4 as the lead agent and Claude Sonnet 4 subagents, outperformed single-agent Claude Opus 4 by 90.2% on an internal research eval. In the same post they wrote that token usage alone explained 80% of the performance variance on BrowseComp, and that multi-agent systems used about 15× more tokens than chats. A day earlier, Cognition published "Don't Build Multi-Agents", arguing that subagents in separate contexts make conflicting decisions. Kim et al. compared architectures with matched compute and found changes against a single agent ranging from +80.8% on a decomposable finance benchmark to −70.0% on sequential planning.

These results do not contradict each other. They measure different mixtures of how the task was split, how much was spent and what ran at the same time. This post pulls those apart with a small deterministic simulator. Its units are made up, every number below comes from running it, and none of it is a benchmark of real agents.

## Four things that get called "multi-agent"

When a team of agents beats one agent, at least four explanations compete:

1. **Architecture.** The task is split into parts, each handled in its own context, and the results are merged. This is usually what we want to evaluate.
2. **Execution concurrency.** Parts run at the same time. That changes wall-clock time, not the amount of work. (Throughput limits under concurrency get their own post later in this series. Here concurrency appears only so it is not mistaken for decomposition.)
3. **Budget.** A team usually gets more total tokens, tool calls and retries.
4. **Model.** Capability differs between models, and real models are stochastic, so one run says little. Repetition is its own pattern: Anthropic's "Building effective agents" separates *sectioning* a task into independent subtasks from *voting* over several attempts at the same task, and Li et al. found that sampling-and-voting alone improves results as the number of agents grows. Voting gains come from repeated attempts. Nothing is decomposed.

A fair comparison varies one of these and holds the others still.

## What the sources say

Anthropic's post is specific about where decomposition fits: "breadth-first queries that involve pursuing multiple independent directions simultaneously". It also warns that "domains that require all agents to share the same context or involve many dependencies between agents are not a good fit for multi-agent systems today", and it names coding as having "fewer truly parallelizable tasks than research". Its explanation of the gains, that multi-agent systems "work mainly because they help spend enough tokens to solve the problem", matters for any comparison. If the team may spend more, part of its advantage is budget.

Cognition states two principles: "Share context, and share full agent traces, not just individual messages", and "Actions carry implicit decisions, and conflicting decisions carry bad results".

Kim et al. point out that earlier evaluations "compare architectures using different prompts, tools, or computational budgets, conflating architectural effects with implementation choices". With total tokens matched, their overall mean multi-agent change across six benchmarks and several architectures was −0.3%. That average hides the structure. On the Finance Agent benchmark, which decomposes into parallel streams, the centralized team improved on the single-agent baseline by 80.8%. On PlanCraft, a sequential planning benchmark, every multi-agent variant was worse, from −39.1% (hybrid) to −70.0% (independent). Cemri et al. annotated more than 1,600 traces from seven multi-agent frameworks and found 14 failure modes in three groups: system design, inter-agent misalignment and task verification.

## The simulator

The simulator is plain standard-library Python, about 620 lines including docstrings; the tests in the download add about 520. A **task** has a shared spec of `S` units that every agent working on it must read, plus parts:

```python
@dataclass(frozen=True)
class Part:
    name: str
    work: int       # effort units charged to the budget and to elapsed time
    context: int    # units left in the working memory of whoever did it
    produces: tuple[str, ...] = ()   # interface decisions made while working
    consumes: tuple[str, ...] = ()   # decisions this part must agree with
```

An interface can be **pinned**, which means the spec fixes its value up front, like an agreed API contract. An unpinned interface is decided by its producer during the work, so a consumer can only learn it from the producer.

There are three strategies:

- **single**: one agent reads the spec once and does every part in dependency order. It always sees its own earlier decisions.
- **split-parallel**: an orchestrator reads the spec and plans (`P`), then one worker per part starts at once. Each worker reads the spec again. A worker that needs an unpinned decision it never saw records a guess.
- **split-staged**: like split-parallel, but parts run in dependency waves and each worker reads a handoff (`H`) for every decision it consumes. A wave starts only when the *whole* previous wave has finished, so a worker can wait for unrelated work as well as for its producers.

In both split strategies the orchestrator merges each result (`M` per worker). The wave barrier is a scheduling policy, a variable of its own, and I come back to its cost below. Every arm in a comparison gets the same `Limits`: a budget (one **total** budget for the whole arm by default), a context limit for any single agent, and a number of execution **slots**.

A **validator** checks the delivered artifact without knowing which strategy produced it. A run succeeds only if it finished, every part is delivered, and every consumer used the decision its producer actually made.

Keep the modelled assumptions in mind: every worker reads the full spec. One effort unit takes one time unit, including the orchestrator's spec read and plan when a run stops during planning. A worker starts, and reads the spec, only when its wave starts. An agent stops before a step that would overflow its context. A guess about an unpinned decision is always wrong. Nothing is random.

## Results

Output of `uv run --locked python -m decomp.demo`, run on 16 October 2026 with Python 3.12.11 (the 102 tests also pass on 3.11.12 and 3.14.4). Costs are `P = 4`, `M = 2`, `H = 3`; every task has four parts except `partial-dag`, which has three; context limit 100; four slots unless the case name says otherwise.

```text
case               strategy       budget       status           valid parts spent elapsed peak_ctx dup_ctx coord
---------------------------------------------------------------------------------------------------------------
independent        single         120 total    completed        True  4    46    46      38       0       0
independent        split-staged   120 total    completed        True  4    82    34      18       24      12
independent/1-slot split-staged   120 total    completed        True  4    82    82      18       24      12
coupled            single         120 total    completed        True  4    46    46      38       0       0
coupled            split-parallel 120 total    completed        False 4    82    34      18       24      12
coupled            split-staged   120 total    completed        True  4    91    91      18       24      21
coupled+contract   single         120 total    completed        True  4    50    50      42       0       0
coupled+contract   split-parallel 120 total    completed        True  4    102   42      22       40      12
large-context      single         120 total    context_overflow False 3    36    36      96       0       0
large-context      split-staged   120 total    completed        True  4    82    34      36       24      12
tight-budget       single         60 total     completed        True  4    46    46      38       0       0
tight-budget       split-staged   60 total     budget_exhausted False 0    58    26      14       18      4
heavy              single         60 total     budget_exhausted False 2    46    46      22       0       0
heavy              split-staged   60 total     budget_exhausted False 0    42    36      14       12      4
heavy              split-staged   60 per agent completed        True  4    122   44      18       24      12
heavy              single         122 total    completed        True  4    86    86      38       0       0
partial-dag/2-slot single         300 total    completed        True  3    207   207     30       0       0
partial-dag/2-slot split-staged   300 total    completed        True  3    238   231     17       18      13
```

`spent` is effort units across all agents, `elapsed` is simulated time, `peak_ctx` is the fullest single context, `dup_ctx` is spec units read again by workers, and `coord` is plan, merge and handoff units. These are eighteen designed rows, each run once. Each shows what the model's rules imply for one configuration. None is a frequency, a significance test or a measurement.

**Independent parts.** Both arms pass. The split costs 82 units against 46. The extra 36 is exactly `n·S + P + n·M = 24 + 4 + 8`: two-thirds of it comes from four workers each rereading the spec. The split finishes sooner (34 against 46), but only because four slots let the workers run at the same time. With one slot the same split takes 82. The speed came from execution concurrency, not from decomposition.

**Coupled parts.** Parts form a chain `a → b → c → d`, and each makes a decision the next one must match. Split-parallel runs fast and spends the same 82, and the validator rejects it:

```text
coupled / split-parallel / 120 total: b assumed i0@unknown, producer a decided i0@a
coupled / split-parallel / 120 total: c assumed i1@unknown, producer b decided i1@b
coupled / split-parallel / 120 total: d assumed i2@unknown, producer c decided i2@c
```

This is Cognition's failure in miniature: every part "completed", and the result is inconsistent. Split-staged is valid, but the dependency chain allows only one worker at a time, so it takes 91 time units and 91 effort units, against 46 and 46 for one agent. It pays every coordination cost and gets no parallelism back.

**Coupled parts with a contract.** Pin the three interfaces in the spec and the chain stops being a chain. Split-parallel becomes valid and finishes in 42 against 50. The contract made the spec larger (10 units instead of 6) and every worker reads it, so duplicated context rises to 40 and total effort to 102, about double the single agent's 50. Drawing the dependency boundary is the real work of decomposition, and its cost scales with the number of workers.

**A context that does not fit.** Each part leaves 30 units in working memory. One agent overflows its limit of 100 before the fourth part. The split keeps the fullest context at 36 and passes under the same budget. This is the case Anthropic describes as information that "exceeds single context windows". The comparison is asymmetric, though. The orchestrator receives each worker's 30 units as a fixed merge of 2, so the team effectively compresses its results, while the single agent keeps everything and has no compaction or retrieval. A single agent with good context management might not overflow at all.

**Tight budget.** With a total budget of 60, one agent finishes with 46. The split runs out after three workers and delivers nothing, because a team's result exists only after the merge. Overhead that is affordable at 120 is fatal at 60.

**The budget confound.** In the heavy task each part needs 20 units. Under a total budget of 60, *both* arms fail. Give each agent its own cap of 60 and the team passes, with no agent above 60, while spending 122 in total. Reported carelessly, that reads as "the team solved a task one agent could not". Give the single agent a total cap equal to the 122 the team actually spent and it passes too, using only 86. (The team also passes under a total cap of 122, since that is exactly what it spends.) With equal caps, the remaining difference is a trade: the team finished sooner (44 against 86) and the single agent used less effort.

**The scheduler is a variable too.** The last two rows use a partial dependency graph: a short part `a` (1 unit of work) feeds `c` (100 units), and an unrelated part `b` (100 units) depends on nothing. With two slots, one agent takes 207. The shipped split-staged run takes 231, slower than one agent, because `a` and `b` share the first wave and `c` cannot start until the long, unrelated `b` has finished. That wait is a property of my wave scheduler, not of the dependency. A readiness-driven scheduler that starts `c` as soon as `a` is done could finish in 132 with the same work, costs, dependencies and slots. That 132 is hand arithmetic, checked in the tests, and the simulator does not produce it, because I kept the simpler scheduler. The point stands either way: the same decomposition is slower or faster than one agent depending on a scheduling policy that is neither the architecture nor the number of slots.

No strategy wins every case. One agent alone passes `tight-budget`, only the split passes `large-context`, and the tests check that this stays true.

## A formula you can check, and why it is not a law

For `n` independent equal parts of work `w`, enough slots, the costs above and budgets large enough for both runs to complete, the model's elapsed times are `S + n·w` for one agent and `S + P + (S + w) + n·M` for the split. The split finishes sooner exactly when

```text
(n − 1) · w  >  S + P + n · M          (model formula, by construction)
```

and, when both runs complete, its total effort is higher by `n·S + P + n·M` plus handoffs. Runs that stop early can stop at different points: in the `heavy` rows under a total budget of 60, the team stops at 42 and the single agent at 46. The test suite checks this over 48 combinations of `n`, `w` and `S`. It is a property of the rules I wrote. It does not predict real systems, because real decomposition can also change the work itself. A focused context may need fewer retries. A narrow subtask may also lose information it needed. The model represents neither.

## What this model cannot establish

- **How often guesses are wrong.** Here an unseen decision is always guessed wrong. Real agents sometimes guess right, and the rate is what a real experiment has to measure.
- **Any quality benefit from separation.** Anthropic credits subagents with "separation of concerns" and reduced path dependency. The simulator has no notion of better or worse work within a part, so it cannot show this effect or rule it out.
- **Effect sizes or significance.** The rows are deterministic consequences of chosen parameters. Change `S`, `P` or the context limit and different rows flip.
- **Model capability.** Every agent here is identical and perfectly reliable. Kim et al. report diminishing returns from coordination once single-agent baselines pass a certain level of performance. A toy model with no capability axis cannot say anything about that.

What it can do is make the accounting explicit. If your real comparison does not track total spend, duplicated context, coordination and concurrency separately, any of those can masquerade as an architecture effect.

## Attribution: decomposition, budget or model?

| Observed difference | Could be caused by | Hold it fixed by |
|---|---|---|
| Team passes more tasks | More total budget | One total budget per arm, counted across all agents, plus a run at the team's actual spend |
| Team finishes sooner | Execution concurrency | Report slots; also compare at equal concurrency |
| Team finishes later, or sooner | Scheduling policy (wave barriers or readiness-driven) | Report the scheduler; compare arms under the same policy |
| Team passes more tasks | Smaller per-agent context | Record peak context per agent; try a single-agent arm with compaction |
| Either arm wins one run | Model stochasticity | Several runs per task per arm, paired analysis |
| Team wins on some tasks, loses on others | Task structure | Stratify tasks by dependency structure; report per stratum |

## A paired protocol for real models (proposed, not executed)

Everything above ran locally. The following is a design for comparing real agents. I have not run it, and it has produced no results.

1. **Freeze a task set before running anything.** Stratify by structure: independent parts, coupled parts, and coupled parts with a written contract. Give every task a programmatic validator of the final state. Anthropic recommends end-state evaluation for agents that change state over many turns.
2. **Define the arms.** Same model, tools and system instructions in both arms where possible. If the team uses a different model for workers, treat that as its own variable and test it separately.
3. **Count budget per arm.** Count tokens and tool calls across every agent, including the orchestrator. Exceeding the cap counts as a failure. Run the single agent a second time with the team's measured spend, as in the `heavy` rows.
4. **Record concurrency.** Fix the number of concurrent agents and report it with any elapsed-time claim.
5. **Repeat and pair.** Run each arm `k` times per task in randomised order. Average per task and analyse the per-task differences between arms. Report the mean difference, its paired standard error and the correlation between arms, and cluster standard errors when tasks come in families. This follows Miller, "Adding Error Bars to Evals", which also gives a formula for choosing the number of tasks in advance. `decomp.paired` in the download implements the per-task paired difference and its standard error for a CSV of your own runs.
6. **Classify failures.** Tag failed runs with a taxonomy such as MAST: design, inter-agent misalignment, verification. Report results per stratum, not just one average. Kim et al.'s overall mean of −0.3% sits between +80.8% on one benchmark and −70.0% on another, which shows how much a single average can hide.

## A short checklist

Before you split a task across agents:

- **Can you write the interfaces between parts before starting?** If not, workers will make decisions the others cannot see. Either stage the work or write the contract first.
- **How big is the shared spec compared with the work?** Each worker pays for it again.
- **Does one context really overflow,** or would compaction or retrieval fix that more cheaply?
- **Do you need it faster or better?** Speed needs execution concurrency and a scheduler that does not hold ready work back. Decomposition alone does not provide it.
- **Is your comparison spending the same budget?** If not, you are measuring budget.

## Run it yourself

[Download the example (ZIP)]({{ '/assets/downloads/one-agent-or-many.zip' | relative_url }}). It needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer:

```bash
uv sync --locked
uv run --locked pytest
uv run --locked python -m decomp.demo
```

The 102 tests cover task validation, all three strategies, both budget scopes, context overflow, runs that stop during planning, the wave barrier on a partial dependency graph, the validator, the crossover formula, the paired helper and every row of the table above. Change the costs or the tasks in `demo.py` and watch which rows flip. That is the honest use of a model like this.

## References

- Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (13 June 2025)
- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (19 December 2024): parallelization (sectioning and voting), orchestrator-workers
- Walden Yan, Cognition, [Don't Build Multi-Agents](https://cognition.ai/blog/dont-build-multi-agents) (12 June 2025)
- Y. Kim et al., [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296), arXiv:2512.08296 (v3, April 2026)
- M. Cemri et al., [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657), arXiv:2503.13657
- J. Li et al., [More Agents Is All You Need](https://arxiv.org/abs/2402.05120), arXiv:2402.05120, TMLR
- E. Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640), arXiv:2411.00640
