---
layout: post
lang: en
title: "Your agent says “done”. Did anything actually change?"
date: 2026-12-05 08:04:00 +0100
permalink: /blog/your-agent-says-done/
author: Rafał Prońko
categories: [agents]
description: "A tool acknowledgment is a claim, not an observation. A deterministic Python demo with a misbehaving fake service shows how to check the target, the intended postcondition, the read path and operation identity before an agent reports success."
image: /assets/images/agent-completion-verification.svg
---

# Your agent says “done”. Did anything actually change?

![Diagram: an agent calls a tool and gets "ok". The naive path reports done straight away. The verified path records the target and base revision first, writes with a precondition and an operation id, then reads from a source that reflects committed state within a bounded budget and classifies what it observed as confirmed, unattributed match, conflicting change, collateral change, identity mismatch, precondition failed, contradicted, or not observed.](/assets/images/agent-completion-verification.svg)

<time datetime="2026-12-05">5 December 2026</time>

An agent calls `update_subscription(user="user-42", plan="pro")`. The tool returns `{"status": "ok"}`. The agent writes back to the user: "Done, user-42 is now on the Pro plan."

That sentence makes three claims. Something changed, it changed on user-42, and the plan is now Pro. The tool response supports none of them directly. It says that some piece of code, somewhere, decided to return `ok`. Whether the world now matches that is a separate question, and an agent that reports success from the response alone never asks it.

This article is about asking it properly. "Read it back afterwards" is the obvious answer, and it is not enough on its own. A read can be stale. A read can show the right value for the wrong reason. A read can happen before an asynchronous job has run. And a correct read of the intended record tells you nothing about the record next to it that got your write instead.

To make this concrete there is a small, deterministic Python demo: a fake service that can be told to lie in specific ways, and three checks run against each failure. Every number in this post comes from running that demo. None of it is a benchmark of real agents or real services.

## An acknowledgment is a claim

Between "the tool said ok" and "the state changed as intended" there are several ways to go wrong. The demo models these:

| Failure | What the tool says | What actually happened |
|---|---|---|
| Withheld mutation | `ok` | Nothing was written |
| Wrong target | `ok`, echoing `user-42` | The write landed on `user-43` |
| Stale read | `ok` | The write may or may not have happened, but the read path shows old data |
| Accepted, not yet applied | `accepted` | The write will happen later, or not at all |
| Timeout | No response | The write may or may not have happened |

The first two are bugs or lies in the tool. The other three are normal behaviour of distributed systems. None of them is exotic. A wrapper that swallows an exception and returns a default success, a lookup that resolves a display name to the wrong ID, a read served from a replica: all of these produce a confident `ok` with the wrong world behind it.

HTTP is explicit about part of this. RFC 9110 defines `202 Accepted` as meaning "the request has been accepted for processing, but the processing has not been completed", adds that the request "might or might not eventually be acted upon", and calls the response "intentionally noncommittal". An agent that treats 202 as done is misreading the standard. The same section says the response ought to describe the current status and point to a status monitor. That monitor is what you poll, not the original response.

For caches, RFC 9111 describes when a stored response may be reused instead of contacting the origin. A cache may even serve a stale response when it is disconnected or when the client or origin explicitly allows it. A client can send `Cache-Control: no-cache`, but the standard words this as the client *preferring* that a stored response not be used without validation. It is a request, not a guarantee about every hop or every backend replica. So "I sent a GET afterwards" does not mean "I saw committed state".

## The experiment

The demo has three parts. All of them are in the download at the end.

**The fake service** (`service.py`) keeps records as immutable snapshots with a value, a revision number and the id of the last operation that wrote them:

```python
@dataclass(frozen=True)
class Snapshot:
    target: str
    value: str
    revision: int
    last_operation_id: str
```

It has a primary store and a replica. With `replica_live=True` the replica copies the primary on every tick. With `replica_live=False` it stays frozen at its initial state. A `behavior` argument selects the misbehaviour: `honest`, `withhold`, `wrong_target`, `async`, `timeout_after_apply` or `timeout_before_apply`. A separate `concurrent_write` method lets another actor write honestly, which the demo uses to simulate a second writer.

There is no network. Time is virtual: a `FakeClock` advances when the verifier sleeps and ticks the service, so a two-second polling budget runs instantly and gives the same result every time.

**Three checks** are compared on each scenario:

1. **ack**: what an agent does when it trusts the tool.

   ```python
   def naive_ack_check(ack: Ack | None) -> bool:
       return ack is not None and ack.status in {"ok", "accepted"}
   ```

2. **value**: a read-after-write against the replica, comparing only the value. This stands in for "do a GET and see if it looks right". In the demo it is taken one virtual tick after the verifier, and any retry the verifier made, has finished. It is not an independent run: it sees whatever the verifier's workflow left behind.

3. **verifier**: reads the target, and any neighbours you declared must not change, from a chosen source. It accepts a snapshot as evidence only if it is for the record it asked about, is newer than what was seen before acting *and* carries our operation id.

**The intent** is recorded *before* the write:

```python
@dataclass(frozen=True)
class Intent:
    target: str
    expected_value: str
    operation_id: str
    base_revision: int  # revision read from the authoritative source before acting
    untouched: Mapping[str, int] = field(default_factory=dict)  # id -> base revision
```

Writing the intent down first matters more than it looks. You cannot decide afterwards what "changed" means if you never captured what the state was before you acted.

## What the checks concluded

This is the output of `uv run --locked python -m donecheck.demo`, run on 16 October 2026 with Python 3.12.11 (the test suite also passed on 3.11.12 and 3.14.4):

```text
case                           ack   value verdict              source   polls  t(s)  tries  applied
----------------------------------------------------------------------------------------------------
honest                         True  True  confirmed            primary      1   0.0      1        1
withheld                       True  False not_observed         primary      5   2.0      1        0
wrong_target                   True  False collateral_change    primary      1   0.0      1        1
stale_replica_false_positive   True  True  not_observed         replica      5   2.0      1        0
same_value_other_writer        True  True  unattributed_match   primary      5   2.0      1        0
accepted_async                 True  True  confirmed            primary      4   1.5      1        1
timeout_after_apply            False True  confirmed            primary      1   0.0      1        1
timeout_before_apply           False True  confirmed            primary      1   2.0      2        1
precondition_conflict          False False precondition_failed  primary      0   0.0      1        0
```

`ack` and `value` are the naive checks. `ack` is the response to the first submit; `value` is the replica read one tick after the verification workflow ended, as described above. `verdict` is the verifier. `polls` counts read rounds in the last verification run, `t(s)` is virtual seconds for the whole case, `tries` is submit attempts and `applied` is how many times the service applied our operation id to any record.

These are nine hand-built scenarios, each run once. They show what each check *concludes* in each situation by construction. They say nothing about how often these failures happen in practice.

Reading the rows:

- **withheld**: the ack check reports success for a write that never happened. The value check catches it here because the replica is live and still shows the old value. The verifier polls five times over its two-second budget and returns `not_observed`.
- **wrong_target**: the tool echoed `user-42` but wrote to `user-43`. The value check says "not done", which is right but tells you nothing about the damage. The verifier was told that `user-43` must not change, saw its revision move, and returned `collateral_change`. Note `applied = 1`: the operation *did* run, on the wrong record.
- **stale_replica_false_positive**: the record used to be `pro`, was downgraded to `free`, and the replica never caught up. The agent asks for `pro` again, the service withholds the write, and the replica still shows the old `pro`. The value check reports success. That is the worst row in the table: a confident wrong answer from a check that *looks* like verification.
- **same_value_other_writer**: our write was withheld, but another actor set the same value. The value is right, and someone may well want to know that. It is still false to say "I changed it". The verifier says `unattributed_match`.
- **accepted_async**: the service answered `accepted` and applied the write three ticks later. Polling every 0.5 virtual seconds confirmed it on the fourth read, at 1.5 seconds.
- **timeout_after_apply / timeout_before_apply**: no ack at all, so the naive check reports failure in both cases. In fact one write had already landed and the other was safe to retry. In `timeout_before_apply` the value check shows `True` only because the verifier's own retry wrote the value before that read; straight after the timed-out submit there was nothing to see. The next sections cover this.
- **precondition_conflict**: someone changed the record between our read and our write. The write was refused and our operation was not applied.

## Why revision and operation id, and not just the value

The verifier's core is a short classification function:

```python
def _classify(snap: Snapshot, intent: Intent) -> Verdict | None:
    if snap.target != intent.target:
        return Verdict.IDENTITY_MISMATCH  # evidence about another record proves nothing here
    if snap.revision <= intent.base_revision:
        return None  # unchanged or older than what we already saw: not evidence
    if snap.last_operation_id == intent.operation_id:
        if snap.value == intent.expected_value:
            return Verdict.CONFIRMED
        return Verdict.CONTRADICTED
    if snap.value == intent.expected_value:
        return Verdict.UNATTRIBUTED_MATCH
    return Verdict.CONFLICTING_CHANGE
```

Each condition rules out a specific false positive.

**A snapshot for another record is not evidence.** Calling `read("user-42")` does not guarantee that the answer is about user-42. If the same misrouting that sent the write to `user-43` also sends the read there, the snapshot is newer, carries our operation id and has the intended value. Without the identity check that is a `confirmed` for the wrong customer. With it, the verifier stops at `identity_mismatch`, and it applies the same check to every watched record it reads. The test suite has this case. The check relies on the snapshot naming its record truthfully, which is the same trust you already place in the read path.

**`revision <= base_revision` is not evidence.** That covers both "unchanged" and "older than what I already saw". In the stale-replica row the replica snapshot has revision 1, while the agent read revision 2 from the primary before acting. A value check cannot see that difference, so it accepts the stale `pro`. A revision check refuses it.

This does *not* make the stale replica useful. The verifier in that row ends with `not_observed`, not `confirmed`. Rejecting stale evidence is not the same as getting fresh evidence. The only fix for a stale read path is to read from a path that reflects committed state.

**The operation id separates "the state is right" from "I made it right".** Two writers can produce the same value. Without correlation you cannot tell your write from theirs, or from a no-op. This matters for audit and for retries. If you report "done" on an unattributed match and your own write later lands as well, it may overwrite a third writer's change.

The reverse is also true: `unattributed_match` and `conflicting_change` do not mean that our write failed. They mean the latest write the verifier saw was not ours. Our write may have landed first and been overwritten; the tests include both cases, with our operation applied once.

In a real system the correlation can take several forms. An idempotency key stored with the change. An operation resource whose status the service tracks, which is what a 202 status monitor is for. A change log or outbox you can query by request id. A returned revision that you then read at. The demo's single `last_operation_id` field is the simplest version. It has an obvious weakness: if another writer comes in after you, your id disappears from the record. Real correlation should come from a log or status resource, not from a "last writer" field.

**An ETag is a validator, not an author.** RFC 9110 describes an entity tag as "an opaque validator for differentiating between multiple representations of the same resource". That makes it ideal for preconditions: `If-Match` with the ETag you read means "apply this only if the current representation still has this tag", and the server must use strong comparison for it. If the condition is false, the server must not perform the method. It may answer `412 Precondition Failed`. RFC 9110 also allows a 2xx answer when the request is a state-changing operation that appears to have already been applied, for example because the earlier response was lost or an equivalent change was made by someone else. So after a retry, a success status under `If-Match` still does not prove that *this* request made the change. The demo's fake is stricter than HTTP here: it always refuses with `PreconditionFailed`, except when it recognises the same operation id, which it treats as a replay. An ETag also does not say *who* produced a representation, so it does not replace operation correlation.

## Choose a read path that can actually answer

The demo marks its primary read as authoritative. That is true *because the fake says so*, and it is the most important assumption to replace when you apply this to a real system.

For each tool your agent uses, find out which read, if any, reflects committed state:

- a read from the leader or primary, if the store exposes one;
- a read at or after a revision or log position returned by the write (read-your-writes);
- a status endpoint for the operation, especially after `202`;
- a read with a strong-consistency flag, if the API offers one and documents what it guarantees.

If the only read available is "GET through whatever caches and replicas sit in between", the honest verdict after a short budget may be `not_observed`. That is better than a false `confirmed`.

Reading back also has a limit that no read path removes. If the service that lied about the write also lies about the read, reading from it again will not catch that. The verifier catches *inconsistency*: an ack with no state change behind it, a change on the wrong record, a value with no matching operation. It cannot establish that a compromised or buggy backend is telling the truth. For that you need an independent source of record, such as an audit log or event stream you trust, or reconciliation against another system. The trust question stays open.

## Bounded polling, and "unknown" as a real answer

The polling loop has a deadline and returns what it saw:

```python
    while True:
        polls += 1
        snap = read(intent.target)
        verdict = _classify(snap, intent)
        if verdict is Verdict.IDENTITY_MISMATCH:
            return Result(verdict, polls, now() - start, snap)
        # Watched records are read one by one, after the target. These are
        # sequential observations, not one atomic snapshot.
        watch_ok = True
        for other, base in intent.untouched.items():
            seen = read(other)
            if seen.target != other:
                return Result(Verdict.IDENTITY_MISMATCH, polls, now() - start, seen)
            if seen.revision > base:
                return Result(Verdict.COLLATERAL_CHANGE, polls, now() - start, seen)
            if seen.revision < base:
                watch_ok = False  # older than what we saw before acting: proves nothing
        if verdict is Verdict.CONTRADICTED or (verdict is Verdict.CONFIRMED and watch_ok):
            return Result(verdict, polls, now() - start, snap)
        if verdict in (Verdict.UNATTRIBUTED_MATCH, Verdict.CONFLICTING_CHANGE):
            # Someone else's write. Ours may still land later, so keep polling.
            last_seen = (verdict, snap)
        if now() + interval_s > deadline:
            break
        sleep(interval_s)
```

Watched records get the same freshness rule as the target. A neighbour revision newer than the one recorded before acting is reported as `collateral_change`. A neighbour snapshot *older* than that is stale and proves nothing either way, so it can neither raise an alarm nor let the round confirm. The neighbours are read after the target, so a neighbour that changes while the target is being read is still caught, but this is a sequence of reads, not an atomic view.

Four design choices are worth copying.

**The budget is explicit, and checked.** In the demo it is two virtual seconds (three in the async case), polled every half second. In a real tool the right value depends on how long the backend usually takes to apply a change, and that is a property of the backend. The test suite includes a case where the async job takes ten ticks and the budget is one second. The verdict is `not_observed`, and the elapsed time stays within the budget. The function rejects a zero, negative or non-finite interval and a negative or non-finite timeout with `ValueError`; with a zero interval the virtual clock would never advance and the loop would never end. `submit_and_verify` also rejects `max_attempts` below 1, and it checks all of this before the first submit.

**The deadline is checked between reads, not during them.** The demo's reads take no time, so its budgets hold exactly. A real read that blocks for ten seconds will not be interrupted by a one-second loop budget; the loop only notices afterwards, and the test suite pins that behaviour down. With real I/O, give every read and submit its own timeout, taken from the time left before the shared deadline. Swapping `FakeClock` for `time.monotonic` alone is not enough.

**Someone else's write does not end the loop.** If another writer changed the record first, our write may still be pending. The loop remembers what it saw and keeps going. It only reports `unattributed_match` or `conflicting_change` if its own write never shows up.

**`not_observed` is not "failed".** It means "I could not confirm this within the budget". For an agent, that maps to a different message: "I submitted the change, but I could not confirm it was applied. Here is the operation id." That is less satisfying than "Done", and it is true.

## Timeouts, retries and idempotency

The two timeout rows show why "no response" needs its own handling. In `timeout_after_apply` the write landed and the response was lost. In `timeout_before_apply` it never reached the store. The client sees the same thing in both cases.

`submit_and_verify` handles this by looking before retrying (budget checks omitted):

```python
        try:
            ack = service.submit(
                intent.target,
                intent.expected_value,
                operation_id=intent.operation_id,
                if_revision=intent.base_revision,
            )
        except PreconditionFailed:
            return Outcome(Verdict.PRECONDITION_FAILED, attempt, None, None)
        except TimeoutError:
            ack = None
        result = verify_change(...)
        if result.verdict is not Verdict.NOT_OBSERVED:
            return Outcome(result.verdict, attempt, ack, result)
```

After the first timeout it verifies. In `timeout_after_apply` that confirms the write on the first read and stops: one attempt, applied once. In `timeout_before_apply` the verification finds nothing, so it retries **with the same operation id**. The second attempt applies, and the table shows `tries = 2, applied = 1`.

The retry is only safe because the operation id is reused and the service deduplicates on it. The test suite checks that submitting the same id twice applies it once. That only works if every distinct intent gets its own id. The fake records the target and value first sent with each id; reusing the id for a different target or value raises `IdempotencyConflict` instead of quietly returning the earlier result. RFC 9110 states the general rule: idempotent methods can be retried automatically after a communication failure, and a client "SHOULD NOT automatically retry a request with a non-idempotent method unless it has some means to know that the request semantics are actually idempotent, regardless of the method, or some means to detect that the original request was never applied." The idempotency key provides the first of those. Verify-before-retry approximates the second, but only within the read-path caveats above: a stale read can make an applied request look unapplied.

A precondition failure is *not* retried. The world changed under the agent, and blindly writing again would overwrite someone else's decision. The correct next step is to re-read, re-plan and possibly ask the user.

Asynchronous writes need one more thing. A precondition checked only when a job is *accepted* does not protect the moment it *runs*: another writer can change the record while the job waits in the queue, and the job would then overwrite that change. The fake keeps the expected revision with the queued job and checks it again when the job runs. If the record has moved, the job is rejected, the other writer's value stays, and the verifier reports `conflicting_change` rather than `confirmed`. Replaying that operation id afterwards raises `PreconditionFailed` again. For a real 202-style API, find out when its precondition is evaluated before you rely on it.

## What a "confirmed" verdict actually proves

It helps to be precise about what the verifier has shown when it says `confirmed`:

- at one point in time,
- through one read path that you have decided to trust,
- the target record carried a revision newer than the one you saw before acting,
- that revision was written by your operation id,
- it had the value you intended,
- and the snapshot named the record you asked about.

It does not show that the value is still there now. It does not show that nothing else changed. Even the neighbours you explicitly watched were each read once, one after another, after the target; they were not observed throughout the operation or at one shared instant. In the demo, `wrong_target` is caught only because `user-43` was in the `untouched` set; the tests include the same scenario without the watch, and the verdict there is just `not_observed`. A watched record that did change is reported, but that alone does not prove our operation changed it. And it does not show that the read path is honest.

That is a narrower claim than "done", and it is the one you can defend.

## Wiring this into an agent

The practical change is small. Tools that mutate state should return evidence, not just a status:

- the target identifier the backend actually resolved, not just the echoed input;
- an operation id, or the idempotency key you supplied;
- the new revision or ETag, if there is one;
- for async operations, the status resource to poll.

The agent, or better the harness around it, then runs a verification step with an explicit budget and maps the verdict to the final message:

| Verdict | What the agent may say |
|---|---|
| `confirmed` | Done: observed our operation's intended state at revision R (as of that read) |
| `unattributed_match` | The target shows the requested value, but the last write was not ours; whether this request applied is not established. Report the operation id |
| `not_observed` | Submitted, not confirmed within the budget; operation id for follow-up |
| `precondition_failed` | Not applied: the record changed since it was read |
| `conflicting_change` | The target shows a different value written by another operation; our outcome is unconfirmed. Do not report done; re-read and escalate |
| `collateral_change` | Stop and escalate: a watched record outside the target changed (cause not established) |
| `identity_mismatch` | Stop and escalate: a read returned a different record than the one requested |
| `contradicted` | The last write was ours but the value is not the intended one; escalate |

Keep the verification in deterministic code in the harness rather than asking the model to judge whether a read "looks right". Deciding whether a revision number is greater than another one is not a judgement call.

One more distinction: some intents are "make this change" and some are "make sure this is true". For "make sure", reaching the target state through someone else's write may be perfectly fine, and a fresh value check on a trusted read path is the right postcondition. The report should still say which happened.

## Limits of this demo

- It is a synthetic, in-memory state machine. No real service, network, cache or model is involved.
- The nine scenarios are designed to show specific behaviours. The table reports what each check concluded in those scenarios, not how often anything happens elsewhere.
- "Primary is authoritative" is an assumption built into the fake. In your system you have to establish which read path deserves that trust.
- Operation correlation uses a single last-writer field, which loses information when writers interleave. Real systems should correlate through an operation log or status resource.
- Collateral damage is only detected for records you list, and those are read one at a time, not atomically.
- Fake reads and submits take no time. Real ones need their own timeouts for the polling budget to mean anything.
- The async precondition re-check and the idempotency-key conflict are behaviours of the fake. Whether a real API offers them is something to check, not assume.

## Run it yourself

[Download the example (ZIP)](/assets/downloads/agent-completion-verification.zip). It needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer:

```bash
uv run --locked pytest
uv run --locked python -m donecheck.demo
```

The 55 tests cover the fake service's misbehaviours, every verifier verdict including the unknown, identity and failure paths, rejection of invalid budgets, and every column of the demo table above.

## References

- RFC 9110, *HTTP Semantics*: [§15.3.3 202 Accepted](https://www.rfc-editor.org/rfc/rfc9110.html#name-202-accepted), [§9.2.2 Idempotent Methods](https://www.rfc-editor.org/rfc/rfc9110.html#name-idempotent-methods), [§8.8.3 ETag](https://www.rfc-editor.org/rfc/rfc9110.html#name-etag), [§13.1.1 If-Match](https://www.rfc-editor.org/rfc/rfc9110.html#name-if-match), [§15.5.13 412 Precondition Failed](https://www.rfc-editor.org/rfc/rfc9110.html#name-412-precondition-failed)
- RFC 9111, *HTTP Caching*: [§4.2.4 Serving Stale Responses](https://www.rfc-editor.org/rfc/rfc9111.html#name-serving-stale-responses), [§5.2.1.4 no-cache request directive](https://www.rfc-editor.org/rfc/rfc9111.html#section-5.2.1.4)
- Python documentation: [`dataclasses`](https://docs.python.org/3/library/dataclasses.html), [`time.monotonic`](https://docs.python.org/3/library/time.html#time.monotonic) for real-clock deadlines in place of the demo's `FakeClock`
