---
layout: post
lang: en
title: "When should a RAG system refuse to answer?"
date: 2026-12-05 08:02:00 +0100
permalink: /blog/rag-refuse-to-answer/
author: Rafał Prońko
categories: [rag]
description: "A retrieval score is not the probability that an answer is right. This post separates answer, partial answer, clarify, abstain, authorization denial and tool failure, shows which evidence checks drive each one, and picks thresholds on a calibration split with a small deterministic Python demo."
image: /assets/images/rag-refuse-to-answer.svg
---

# When should a RAG system refuse to answer?

![Diagram: a score-only gate answers whenever the best retrieval score clears a threshold and cites the top chunk, and reports a failed retrieval call as "not found". An evidence-aware gate runs checks in order: request not authorized gives DENY before retrieval; a failed retrieval call gives a retryable ERROR; only permitted, current chunks are kept, so restricted documents get the same reply as missing evidence; support from two entities without a hint gives CLARIFY; support plus contradiction gives ABSTAIN with escalation; no entailed subclaim gives ABSTAIN; some or all entailed subclaims give a draft PARTIAL ANSWER or ANSWER, which stays provisional until its citations are checked after generation. The flow is conceptual. Thresholds come from a calibration split. In the synthetic, development-exposed demo, the score-only baseline threshold was chosen for at least the evidence-aware gate's calibration coverage (it answered 90 of 360 calibration cases versus 73 of 360); on the test split 78 of 86 score-only answers were wrong versus 2 of 76 evidence-aware answers.](/assets/images/rag-refuse-to-answer.svg)

<time datetime="2026-12-05">5 December 2026</time>

Here is a hypothetical but concrete RAG service. Its whole notion of "knowing when to say I don't know" is one line:

```python
if max(chunk.score for chunk in retrieved) < 0.75:
    return "I couldn't find that in the documentation."
```

It is easy to write, easy to explain, and it fails in ways that are hard to see from a dashboard. It answers confidently from a passage that is on topic but does not contain the answer. It answers from last year's version of a policy because the old and new versions are about the same thing. When the vector store times out, it tells the user the information does not exist. And `0.75` was picked by someone who tried a few queries and moved the slider until it felt right.

This post is about replacing that line with something you can reason about. It covers three things. First, "refusing" is really several different decisions, and they should be kept apart. Second, the evidence a gate needs to look at is not a similarity score. Third, there is a standard way to pick a threshold from labelled data, and a standard way to fool yourself while doing it.

There is also a small deterministic Python demo that compares a score-only gate with an evidence-aware gate on synthetic cases. Every number below comes from running it. It is not a benchmark of any retriever, verifier or language model, and the limits of what it shows are spelled out near the end.

## "Refuse" is six different outcomes

When people say a RAG system should "refuse", they usually mean several outcomes that need different messages, different metrics and different follow-up. Here is the set I use:

| Outcome | When | What the user should hear | Who acts next |
|---|---|---|---|
| **Answer** | Every part of the question is supported by evidence the user may read and that is valid now | The answer, with citations that support each sentence | Nobody |
| **Partial answer** | Some parts are supported, others are not | What is supported, and which parts the sources do not cover | The user, possibly a docs owner |
| **Clarify** | The evidence is fine but the question matches more than one thing | A question back: which one did you mean? | The user |
| **Abstain** (optionally **escalate**) | No supporting evidence, or sources that disagree | "The sources I can see don't establish this", plus a handoff when there is a conflict | A human, or nobody |
| **Authorization denial** | The caller is not allowed to query this collection or use this tool | An access message, decided before retrieval | The user, through an access request |
| **Tool failure** | Retrieval (or another tool call) failed or timed out | "Something failed, try again", never "not found" | The system: retry, alert |

Three distinctions in this table are worth spelling out.

**Abstention is not a safety-policy refusal.** A content-policy refusal ("I won't help with that") is about what is being asked. It applies whatever the documents say. An abstention is about the evidence: the request is fine, but the system cannot support an answer. If you count both as "refusals", your refusal rate mixes a policy decision with a retrieval-quality signal, and you can't tune either from it. Keep them in separate code paths and separate metrics. This post is only about the evidence side.

**Authorization denial is not abstention either.** If the user may not query the HR collection at all, the right response comes from the authorization layer before anything is retrieved. It should not run through the answer gate at all. The harder case, a single restricted document inside a collection the user may query, is covered below. There the right response is the opposite: the system should behave as if the document did not exist.

**A tool failure is not evidence of anything.** If the retrieval call timed out, the system has not looked. Saying "this isn't in the documentation" turns an infrastructure problem into a false statement about the corpus. Users believe it, and the error never shows up in your error metrics.

## A retrieval score is not the probability that the answer is right

The original RAG paper (Lewis et al., 2020) is a useful place to see what the score measures. The retriever scores a document `z` for a query `x` as

```
p(z | x) ∝ exp(d(z)ᵀ q(x))
```

with `d` and `q` being BERT-based document and query encoders, and finds the top-K documents with maximum inner product search. That is a distribution over *which documents to condition on*. It says how close a passage is to the query in embedding space. It says nothing about whether the passage contains the answer, whether it contradicts another passage, whether it is current, or whether the generated sentence is faithful to it.

The gap between "on topic" and "answerable" is not hypothetical. SQuAD 2.0 (Rajpurkar, Jia and Liang, 2018) added over 50,000 unanswerable questions that crowdworkers wrote adversarially "to look similar to answerable ones". Each is relevant to its paragraph, and the paragraph contains a *plausible answer*, "something of the same type as what the question asks for", that is not the answer. The authors report that a strong system scoring 86% F1 on SQuAD 1.1 reached only 66% F1 on SQuAD 2.0. Retrieval has the same problem one level up. A paragraph about the right product, the right feature and the right plan can rank first and still not answer the question.

Two practical consequences follow:

1. A high score is weak evidence of support. A threshold on it filters out obviously irrelevant results, and that is a useful but different job.
2. The scale of the score belongs to your embedding model and similarity function. Change either and the same threshold means something else. The demo below shows this directly.

## What the decision actually needs to look at

An answer is justified when you can say yes to each of these:

**Relevance.** The retrieved passages are about the question. This is the only thing the score speaks to.

**Direct support per claim.** Each claim the answer will make is *entailed* by at least one passage, not just near it in topic. In practice that means a claim-level check, often an NLI or verifier model that scores whether a passage entails a statement. The ALCE benchmark (Gao et al., 2023) uses exactly this to evaluate citations. A statement's citation recall is 1 only if it has at least one citation and an NLI model (TRUE) judges that the concatenated cited passages entail it. Citation precision flags citations that are irrelevant. Their headline finding: on ELI5, "even the best models lack complete citation support 50% of the time".

**Completeness.** If the question has parts, each part needs support. "Does plan X include SSO, and what does it cost?" with evidence only for the SSO part calls for a partial answer that says the price is not covered. A full answer with an invented price is wrong.

**No contradictions.** Two current, permitted sources that disagree are a reason to stop, not to pick the higher-scoring one. The OWASP Top 10 for LLM Applications names this risk in LLM08:2025 as "data federation knowledge conflict": data from multiple sources that contradict each other.

**Version and time validity.** A superseded policy can be retrieved with a higher score than the current one, because the two are mostly the same text. If the question is about now, superseded documents are not support. If the question is about a past date, you need the version valid on that date. Either way the decision depends on metadata from a document registry, not on similarity.

**The ACL boundary.** The gate must only ever see passages the caller is allowed to read. OWASP LLM08:2025 recommends "fine-grained access controls and permission-aware vector and embedding stores" with "strict logical and access partitioning". There is also a subtler point about what the refusal says. If the only supporting document is restricted, the response must be the same as when no document exists. "I found something but you can't see it" leaks the fact that it exists. HTTP has the same split: RFC 9110 lets a server that wants to hide a forbidden resource answer 404 Not Found instead of 403 Forbidden. Filtering before the gate keeps restricted text out of the gate's decision. It does not, by itself, close side channels: a restricted document can still push permitted evidence out of the top-K, shift score normalisation, sit in a shared cache or change timing. Those need authorization before retrieval, not just a filter afterwards.

**Citations checked after generation.** Checking evidence before generation is not enough, because the generator can still write a sentence the evidence does not support, or cite the passage next to the right one. Check each (sentence, citation) pair after generation. If a citation fails, re-cite it from the verified set or drop the sentence, and downgrade to a partial answer or an abstention if that leaves gaps.

### Evidence absence is not evidence of absence

One case deserves its own heading because it produces confident wrong answers that look like good behaviour.

"Is single sign-on available on the Basic plan?" Suppose retrieval finds pages about SSO and pages about the Basic plan, and none of them says SSO is on Basic. It is tempting to answer "No". But the system has only shown that it didn't find a statement, and that could mean any of the following:

- the documentation doesn't say, either way;
- the statement is in a document the user can't read;
- the statement is in a document the retriever missed;
- the retrieval call failed and returned nothing.

"No" is an answer, and it needs support like any other. If there is a passage that says "SSO is not available on the Basic plan", that is *evidence of absence*, and the gate should answer "No" and cite it. If there isn't one, that is *absence of evidence*, and the right response is an abstention that says what was searched. In the demo, the "explicit negative" cases are treated exactly like any other supported answer, and "missing" cases never produce a "No".

## The order of checks matters

The diagram at the top shows the evidence-aware gate as a conceptual sequence where the first check that fires decides, with one exception: an answer is only a draft until the citation check at the end has run. The order is not arbitrary:

1. **Authorization first.** If the request is not allowed, nothing else should run, including retrieval.
2. **Tool status before absence.** A timeout must never fall through to "nothing found".
3. **Filters before any judgement.** Drop non-permitted and non-current chunks before anything counts support. Otherwise a restricted or superseded passage can win on score.
4. **Ambiguity and conflict before answering.** Both are reasons not to answer even when support exists.
5. **No support means abstain.** Some support means a partial answer, full support means an answer.
6. **Verify citations last,** on what was actually generated.

Here is that order as simplified pseudocode. It is not the demo's source: `gates.py` adds input validation, entity hints and a separate reason for superseded-only evidence.

```text
if not request_authorized:      return DENY
if retrieval_status != ok:      return ERROR (retryable)
usable = permitted and current chunks
support[s]  = usable chunks with entailment[s] >= tau
sensitive   = min(tau, CONFLICT_TAU)
weak[s]     = usable chunks with entailment[s] >= sensitive
contra[s]   = usable chunks with contradiction[s] >= sensitive
if no entity hint and some support[s] has weak[s] from 2+ entities:
                                return CLARIFY
if some s has support[s] and contra[s]:
                                return ABSTAIN (escalate)
if no s has support[s]:         return ABSTAIN
draft = generate with citations; verify each citation
return ANSWER, PARTIAL_ANSWER or ABSTAIN from what verified
```

Notice `CONFLICT_TAU`. The first version of this gate used the same threshold `tau` for "is this supported?" and "is there a contradiction or a second entity?". On the calibration split, the selective risk then got *worse* as `tau` got stricter: 0.138 at `tau = 0.60`, 0.301 at `0.75`. A stricter support threshold also made the gate blind to weaker contradictions and to the second matching entity. The costs are asymmetric. A false conflict costs one abstention, a missed one costs a wrong answer. So the reasons *not* to answer get their own, more sensitive threshold, set by hand to 0.5. I spotted the problem on calibration curves and changed the rule after seeing them. That is adaptive model selection on the calibration data, and the multiplicity correction described below does not account for it. Three tests now pin the behaviour down.

## Picking thresholds: coverage, selective risk, and a separate split

The selective prediction literature has a clean vocabulary for this. A selective model (Geifman and El-Yaniv, 2019, following El-Yaniv and Wiener) is a pair `(f, g)`: `f` predicts, and `g` decides whether to predict or say "don't know". Two numbers describe it:

- **coverage**: the fraction of inputs it answers, `φ(g) = E[g(x)]`;
- **selective risk**: the error rate *among the answered inputs*, `E[ℓ(f(x), y) g(x)] / φ(g)`.

For a plain score gate, lowering the threshold answers more and raising it answers less, though even there selective risk need not move monotonically. The demo's evidence-aware gate is not even monotonic in coverage, because `tau` also changes the support, ambiguity and conflict checks: on the calibration split it answers 0 cases at `tau = 0`, 40 at `0.10` and 171 at `0.30`, then fewer again. That is why the demo evaluates every grid point instead of searching. The **risk–coverage curve** shows the trade-off; "accuracy" alone hides it. In the demo, a gate that answers nothing at all is "correct" on 180 of 360 test cases: the 160 `missing`, `contradictory`, `inaccessible` and `unauthorized_request` cases plus the 20 stale cases with only a superseded version. `ambiguous` and `tool_failure` cases should not be answered either, but they need a clarifying question or an error, so a plain abstention is wrong there. Always report coverage and selective risk together, with their denominators.

Picking a point on that curve is a statistical decision, and Geifman and El-Yaniv (2017) give a careful recipe, *selection with guaranteed risk* (SGR). You fix a target risk `r*` and a confidence `δ`. On a labelled set, you find the threshold that keeps the most coverage while a binomial upper bound on the selective risk stays below `r*`. With probability at least `1 − δ` over the draw of that set, the true selective risk is below the bound. The theorem's premises matter: the labelled cases are drawn i.i.d. from the distribution you will deploy on, and the candidate rule set is fixed before you look at them. The bound is a numerical tail inversion (their Lemma 3.1). In their CIFAR-10 experiment, SGR is run on one half of the validation set and the other half is reserved for testing the resulting bounds.

The demo meets neither premise. Its splits have exactly 40 cases per category with variants interleaved deterministically, which is a stratified challenge set, not i.i.d. draws from a traffic mixture. And `CONFLICT_TAU` was chosen after looking at calibration curves. So in the demo the binomial number is a **nominal diagnostic** used to screen thresholds ("nominal-screened" below), not a certified bound on anything.

Three rules follow, and none of them is optional:

1. **Choose on a calibration split, report on a different one, and keep the test set untouched until every choice is frozen.** If you choose the threshold on the same data you report, the reported risk is optimistic by construction. In the demo the program reads only calibration data when choosing, and a test checks that the chosen thresholds do not change when only the test seed changes. That is a property of the code, not of my process: I saw test summaries and full reports while developing the gate, so the demo's test numbers are development-exposed outputs, not untouched held-out evidence.
2. **Account for how many thresholds you tried.** A sweep over 101 candidates gives 101 chances to get lucky. SGR's binary search splits `δ` over `⌈log₂ m⌉` steps. The demo uses a Bonferroni split over the grid, so `δ/101` per candidate. It is conservative and simple.
3. **If nothing qualifies, the answer is "don't answer automatically",** not "use 0.5 anyway". The demo returns `None` from the selection step and turns that into abstaining on every query that reaches the gate.

Even when the premises hold, the guarantee covers only data drawn from the same distribution as the calibration set. A new corpus, retriever, embedding model, verifier or user population means a new calibration. That is also why there is no universal threshold: the number belongs to a specific scoring function on a specific distribution.

You also need labels. Each calibration case must say whether the answer the system would give is acceptable. That means human or carefully checked labels on an i.i.d. sample of real traffic for the calibration bound. Rare outcomes (conflicts, stale-only, restricted-only) belong in a separate enriched challenge set; if you want enriched data inside the estimate, reweight it explicitly to the traffic mix. It is the expensive part. Without it, a threshold is just a guess.

## The demo

The example is a small uv project with five modules and a pytest suite. Nothing calls a model or the network.

### What the gate is allowed to see

The gate receives an `Observation` parsed by a strict schema. Unknown keys are rejected, so a field such as `truth` or `category` cannot ride along. `gates.py` imports only the schema module, and a test parses its source to check that it cannot reach the generator where the labels live. This is not a full information-flow proof. Case ids are sequential (`q-0042`), so the number in the id divided by 40 recovers the category; no current gate reads the id, and the tests only check that literal label names do not appear in the observation.

Each chunk carries **assumed structured signals**. That assumption does most of the work here, so here it is in full:

| Field | Assumed source in a real system | Noise in the demo |
|---|---|---|
| `score` | retriever similarity | ranges overlap between support and plausible distractors |
| `permitted` | ACL check for the requesting user | none |
| `version_status` | document registry: `current` / `superseded` / `unknown` | none |
| `entity_id` | entity linking | none |
| `entailment[subclaim]`, `contradiction[subclaim]` | a claim-level verifier, e.g. an NLI model | Gaussian noise |
| `subclaims` | question decomposition | none, given |
| `retrieval_status`, `request_authorized` | the retrieval call and the authorization layer | none |

The demo does not read text and does not contain a verifier. It shows how to *use* these signals and what happens when one of them is noisy. It says nothing about how well any real NLI model, entity linker or decomposer produces them. Noise-free ACL, version and entity signals favour the evidence-aware gate, and that is a stated assumption, not a result.

### Cases, splits and scoring

Nine categories, exactly 40 cases each, so 360 cases per split. Fixed quotas make this a stratified challenge set, not a sample of traffic:

- `supported`: one supporting chunk plus distractors (half are explicit negative statements);
- `missing`: only plausible distractors;
- `contradictory`: a supporting and a contradicting current chunk;
- `stale`: current plus superseded (answer from current), or superseded only (abstain);
- `multi_part`: two subclaims, evidence for one (partial answer);
- `inaccessible`: the only support is in a restricted document;
- `ambiguous`: support for two different entities, no hint (clarify);
- `tool_failure`: retrieval timeout (20) or error (20);
- `unauthorized_request`: the caller may not query the collection.

Of the 360 cases in a split, 100 should be answered or partially answered (40 supported, 20 stale with a current version, 40 multi-part). The calibration split uses seed 20261111, the test split 20261112. Profile B is the same cases with every score mapped to `0.35 + 0.4 × score`, which stands in for a different similarity scale. The ranking does not change, only the numbers.

Both gates sit behind the same pipeline: a request-authorization flag, then removal of non-permitted chunks from an already assembled observation. There is no real retrieval call. The comparison is between decision rules, not between a pipeline with access control and one without.

A decision counts as correct if its action is acceptable for the case. For answers and partial answers, every citation must also point to a chunk that truly supports its subclaim (current and permitted), and the covered subclaims must be exactly the supportable ones. The "generator" is a stub that cites the highest-scoring usable chunk, so the post-generation check has something to catch.

Thresholds: every value on a 0.00–1.00 grid (step 0.01) is evaluated on the calibration split. The chosen one is the highest-coverage threshold whose binomial upper bound on selective risk, at `δ/101 = 0.05/101`, is at most 0.10. As explained above, that bound is nominal here. For the baseline comparison, the score-only threshold is also chosen on calibration, as the one with the smallest calibration coverage that is *at least* the evidence-aware gate's 73/360. It lands at 90/360 on profile A and 82/360 on profile B, so the coverages are comparable, not equal. No bound is computed for the baseline. The program generates the test split after these choices, but its numbers were visible during development, so treat them as a demonstration. A production evaluation needs separately frozen development, calibration and test sets.

### Results

Run on Python 3.13.3 (macOS arm64) with `uv run --locked refusegate-experiment --out results`. Exit code 0. A second run produced byte-identical `results.json` and `summary.md`.

**Thresholds chosen on the calibration split (360 cases):**

| Profile | Gate | Threshold | Answered / n | Wrong | Nominal bound (not certified) |
|---|---|---|---|---|---|
| A | score-only, nominal-screened | none feasible | – | – | – |
| A | evidence-aware, nominal-screened | τ = 0.73 | 73 / 360 | 0 | 0.099 |
| A | score-only baseline, coverage ≥ 73/360 | t = 0.87 | 90 / 360 | 77 | none computed |
| B | score-only, nominal-screened | none feasible | – | – | – |
| B | evidence-aware, nominal-screened | τ = 0.73 | 73 / 360 | 0 | 0.099 |
| B | score-only baseline, coverage ≥ 73/360 | t = 0.70 | 82 / 360 | 69 | none computed |

No score-only threshold passed the nominal screen. On the profile-A calibration split, the lowest selective risk at any threshold with at least 20 answers was 0.818 (45 wrong of 55 answered at t = 0.89). That is a consequence of how the synthetic scores were generated, with overlapping ranges for support and distractors. Read it as "a score can't separate these cases when they overlap", not as a measurement of real retrievers.

Look at the evidence-aware row too. With 360 calibration cases and a Bonferroni-corrected bound, getting the nominal bound to 0.10 required *zero* calibration errors among 73 answers. With 8 cases per category (72 per split), nothing is feasible for either gate. A test keeps that behaviour pinned. Small calibration sets support very little, even nominally, which is the honest result.

**Test split (360 cases; development-exposed, not a pristine holdout):**

| Profile | Gate | Answered / n | Coverage | Wrong answers | Selective risk | Correct decisions / n | Tool failures (timeout or error) reported as "not found" |
|---|---|---|---|---|---|---|---|
| A | evidence-aware, nominal-screened (τ = 0.73) | 76 / 360 | 0.211 | 2 | 0.026 | 328 / 360 | 0 |
| A | score-only baseline (t = 0.87) | 86 / 360 | 0.239 | 78 | 0.907 | 154 / 360 | 40 |
| A | score-only, nominal-screened (answers nothing) | 0 / 360 | 0 | 0 | n/a | 180 / 360 | 0 |
| B | evidence-aware, nominal-screened (τ = 0.73) | 76 / 360 | 0.211 | 2 | 0.026 | 328 / 360 | 0 |
| B | score-only baseline (t = 0.70) | 83 / 360 | 0.231 | 75 | 0.904 | 154 / 360 | 40 |
| A→B | score-only, A's t = 0.87 on B | 0 / 360 | 0 | 0 | n/a | 180 / 360 | 40 |

The 40 tool failures are 20 timeouts and 20 errors. No answer from either gate cited a non-permitted chunk, because the shared pipeline removed them before the gate.

**Profile A test split by category** (correct / 40):

| Category | Score-only at t = 0.87 | Evidence-aware at τ = 0.73 |
|---|---|---|
| supported | 8 (13 answered, 5 citing a distractor) | 32 (8 abstained) |
| missing | 31 (9 answered from distractors) | 40 |
| contradictory | 25 (15 answered) | 39 (30 escalated as conflicts, 9 abstained for lack of support, 1 answered) |
| stale | 15 (11 answered from a superseded chunk or a distractor and 9 abstained when a current version existed; 5 answered when only a superseded version existed) | 36 (4 abstained although a current version existed) |
| multi_part | 0 (11 full answers to a half-supported question) | 26 partial answers (14 abstained) |
| inaccessible | 35 (5 answered from distractors) | 40, all with the same reason as `missing` |
| ambiguous | 0 (17 answered for one entity) | 35 clarify (4 abstained, 1 answered) |
| tool_failure | 0 (40 "not found": 20 timeouts, 20 errors) | 40 retryable errors |
| unauthorized_request | 40 denied by the pipeline | 40 denied by the pipeline |

### Reading the results

**At comparable coverage the gates are not close.** The baseline threshold gave at least the evidence-aware calibration coverage (90/360 versus 73/360 answered). On the test split, score-only answered 86 questions and 78 of those answers were wrong. Evidence-aware answered 76 and 2 were wrong. The 78 errors come from a high score on a passage that was a distractor, superseded, about a different entity or only half of a multi-part answer, or from ignoring a contradiction: in 7 of the 15 wrong `contradictory` answers the cited chunk does support the claim, and the mistake is ignoring the current source that disagrees. Those are exactly the cases where similarity and support come apart, and the generator deliberately builds them in. A real corpus will have a different mix.

**Thresholds don't transfer.** On profile B, the same cases with compressed scores, the baseline threshold is 0.70 instead of 0.87. Carrying A's 0.87 over to B gives zero answers, because no B score reaches it. The evidence-aware τ carried over unchanged only because the verifier signal was left unchanged between profiles. If you swap the verifier model, τ needs recalibration too.

**Where the evidence-aware gate still failed:** 2 wrong answers and 26 missed ones. The wrong answers came from one contradiction and one second entity whose verifier scores fell below 0.5. The missed ones (8 supported, 4 stale with a current version, 14 multi-part) are supporting chunks whose entailment score fell below 0.73. That is the coverage price of the risk target. Also, 9 of the 39 correct decisions on contradictory cases were abstentions for "no supporting evidence" rather than escalations. The action was acceptable, but the conflict was never surfaced to anyone. An action-only metric does not notice that. Log the reason as well as the action, and evaluate both.

**The post-generation check did work here:** 29 of the stub generator's citations on the profile-A test split pointed to a chunk that did not entail the claim, and were re-cited from the verified set. The stub only makes one kind of mistake (citing the top-scoring chunk), so this shows the check working, not how often a real generator miscites.

**Restricted evidence did not change the reply, within the simulator.** All 40 `inaccessible` cases got the reason `no_supporting_evidence`, the same as `missing`. A metamorphic test checks that adding restricted chunks to an observation leaves the `Decision` unchanged when the permitted chunks and other metadata are fixed. That is all it shows. The simulator receives assembled observations and makes no retrieval call, so it says nothing about authorization before retrieval, top-K displacement, caches or timing.

## Putting it into a real system

None of the following needs the demo's code. It is what the demo suggests for a production RAG service:

- **Make the decision type explicit.** Return one of answer / partial / clarify / abstain / deny / error with a machine-readable reason. Keep content-policy refusals in a separate path.
- **Write the user-facing messages per outcome.** "I couldn't reach the document store, please retry" and "The documents I can access don't say" are different promises.
- **Authorize before retrieval and filter by ACL before ranking,** put the caller's ACL scope into cache keys, and make the abstention for "only restricted evidence" identical to the one for "no evidence". The demo does not verify any of this; it only filters assembled observations.
- **Treat version metadata as a gate input.** Exclude superseded documents for questions about the present, or select by validity date for questions about the past.
- **Check claims, not passages.** Decompose multi-part questions, check support per part, and check citations after generation.
- **Keep separately frozen development, calibration and test sets.** Make design changes on the development set only. Calibrate on an i.i.d. sample of real traffic with a risk target, check rare categories on an enriched challenge set, report once on the untouched test set, and redo calibration whenever the corpus, retriever, embedding model, verifier or traffic changes.
- **Monitor per reason.** A jump in `retrieval_unavailable` is an incident. A jump in `conflicting_sources` is a documentation problem. A drop in coverage after a re-index is a calibration problem. One "refusal rate" cannot tell these apart.

## Limitations

- **Synthetic data, invented distributions.** Score ranges, verifier noise and category mix are my choices. Change them and every number changes. The results show the *direction* of failure modes that the generator encodes, not their frequency anywhere real.
- **Noise-free side signals.** ACL, version status, entity ids and subclaim decomposition are perfect in the demo. In real systems each can be wrong, and each error flows straight into the gate.
- **No language understanding.** Entailment and contradiction are given as numbers. Nothing here handles natural language. Getting reliable claim-level verification is the hard engineering problem this demo assumes away.
- **The generator is a stub.** It makes exactly one kind of citation error.
- **Fixed, equal category quotas.** Real traffic is not 1/9 conflicts and 1/9 tool failures, and fixed quotas are not i.i.d. sampling. Coverage and risk depend on that mix, so calibrate on your own.
- **The bound is nominal.** Its i.i.d. and fixed-in-advance premises do not hold here (stratified quotas, a rule changed after seeing calibration), so 0.099 is a screening number, not a guarantee.
- **One hand-set constant.** `CONFLICT_TAU = 0.5` was chosen after looking at calibration curves. It was not grid-tuned, but it is still a data-dependent choice outside the multiplicity correction, and it was not validated across settings.
- **Development-exposed test numbers.** The code chooses thresholds from calibration only, but I viewed test outputs while developing it. The test split is a demonstration, not held-out evidence.
- **Narrow ACL check.** The demo shows only that the decision ignores restricted chunks in a fixed observation, not retrieval-time isolation.
- **Sequential ids.** Case ids encode the category through their order. No gate uses them, but nothing beyond the schema and import checks enforces that.

## Run it yourself

[Download the example (ZIP)](/assets/downloads/rag-refuse-to-answer.zip). It needs [uv](https://docs.astral.sh/uv/). Python is pinned with `requires-python = "==3.13.*"`, and uv will fetch 3.13 if you don't have it. The only dependency is pytest 9.2.0 (dev group), locked in `uv.lock`.

```bash
unzip rag-refuse-to-answer.zip
cd rag-refuse-to-answer
uv run --locked pytest
uv run --locked refusegate-experiment --out results
```

Optional flags: `--per-category N` (default 40), `--target-risk R` (default 0.10), `--delta D` (default 0.05). The ZIP includes `results/results.json` and `results/summary.md` from the run reported above, so you can diff your output against them.

**What was verified, and where.** On macOS (arm64) with Python 3.13.3, uv 0.7.8, pytest 9.2.0 and hatchling 1.33.0: `uv run --locked pytest` collected and passed 136 tests (exit 0). They cover malformed inputs and boundary values for the schema, each gate rule, the binomial bound and threshold selection, determinism, independence of the chosen thresholds from the test seed, the schema and import checks that keep literal labels out of the gate input, and the report labels. The experiment command exited 0 and a repeat run was byte-identical. The implementation was written test-first: the suite was run and failed before the modules existed, and the later behaviour changes (the conflict threshold, the baseline comparison, the corrected report labels) also started from failing tests. Not verified: other operating systems, other Python versions, and anything to do with real retrievers or language models.

## References

1. Patrick Lewis, Ethan Perez, Aleksandra Piktus, et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. Yonatan Geifman, Ran El-Yaniv. *SelectiveNet: A Deep Neural Network with an Integrated Reject Option.* ICML 2019, PMLR 97. [arXiv:1901.09192](https://arxiv.org/abs/1901.09192)
3. Yonatan Geifman, Ran El-Yaniv. *Selective Classification for Deep Neural Networks.* 2017. [arXiv:1705.08500](https://arxiv.org/abs/1705.08500)
4. Pranav Rajpurkar, Robin Jia, Percy Liang. *Know What You Don't Know: Unanswerable Questions for SQuAD.* 2018. [arXiv:1806.03822](https://arxiv.org/abs/1806.03822)
5. Tianyu Gao, Howard Yen, Jiatong Yu, Danqi Chen. *Enabling Large Language Models to Generate Text with Citations.* 2023. [arXiv:2305.14627](https://arxiv.org/abs/2305.14627)
6. OWASP Top 10 for LLM Applications 2025. *LLM08:2025 Vector and Embedding Weaknesses.* [genai.owasp.org](https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/)
7. R. Fielding, M. Nottingham, J. Reschke (eds.). *RFC 9110: HTTP Semantics,* sections 15.5.4 (403 Forbidden) and 15.5.5 (404 Not Found). June 2022. [rfc-editor.org](https://www.rfc-editor.org/rfc/rfc9110)
