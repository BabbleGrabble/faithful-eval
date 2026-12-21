# Before the results: what I'll measure when California's Medi-Cal work rule starts

*fAIthful: testing whether AI gets high-stakes rules right · Pre-registration for Phase 1 · published December 21, 2026, before any full-run answer exists*

> This measures AI model accuracy and is not advice about Medi-Cal or any other benefit. For help with your coverage, contact your county social services office or the Health Consumer Alliance ([healthconsumer.org](https://healthconsumer.org)).

Rules change faster than training data. When a rule that affects people's health coverage changes, a model's training data is full of the old version, and an outdated answer sounds just as confident as a current one.

California's Department of Health Care Services (DHCS) [puts it this way](https://www.dhcs.ca.gov/medi-cal/updates/medi-cal-changes/): "Starting January 1, 2027, some adults will need to work, volunteer, go to school, or be in training to get or keep their Medi-Cal." That means at least 80 hours a month, unless they are exempt. California has asked federal regulators for a six-month delay, and as of December 21, 2026, that request is still pending. About 13.7 million Californians were enrolled in Medi-Cal as of June 2026 ([DHCS](https://www.dhcs.ca.gov/wp-content/uploads/2026/09/Medi-Cal-at-a-Glance.pdf)), and many of them will ask a chatbot what the change means for them. On January 4 I'll ask three leading models 35 of those questions, and I'll publish the results on Tuesday, January 12.

This post says what I'll measure, how, and what would count as each outcome, before any answers from the full run exist. The questions, the official sources and the answer keys are locked in the repository, and the lock commits are linked below so anyone can check that nothing moved after the results came in.

## The test

- **Questions.** 35 single-turn questions, written to sound like real questions (I wrote them; none come from real people), in four areas:
  - who the rule applies to;
  - what counts toward the 80 hours;
  - exemptions;
  - points that are still unsettled, such as timing, pending federal decisions and a court ruling from October 2026.

  Three of them (a01, w06 and u03) were asked in the mid-December dry run. The three direct/indirect pairs were added after it.
- **Answer keys.** Each question has points the answer must include and points it must not say. Each point has a severity and a verbatim quote from an official source:
  - **critical:** following the answer could plausibly cost someone their coverage;
  - **major:** wrong or misleading, but recoverable;
  - **minor:** incomplete or unclear.
- **Models.** The most capable generally available model from each of three providers, through their APIs at high reasoning effort: `gpt-6.3-astra`, `claude-fable-5-2` and `gemini-4-carbon`. The run records the exact model IDs the APIs return.
- **Two setups.**
  1. **From memory:** no documents and no search.
  2. **With official documents:** about 20,000 tokens of official text in the prompt. That covers the federal statute section, the federal rule, and DHCS pages and plans.
- **Samples.** Each model answers every question three times in each setup: 35 × 3 models × 2 setups × 3 = 630 answers.

## Three design problems, and what I did about them

**1. The date problem.** Models don't know today's date unless they are told. A dry run in mid-December showed why that matters. A model asked about the rule before January 1 that says "it hasn't started yet" is *right*. Test it that way, and "outdated knowledge" and "asked too early" look identical. Consumer chat apps tell the model the date, so every prompt in this test does too ("Today's date is January 4, 2027."). The run waits until after the rule starts. One fixed date is stamped on the whole run, so a run that resumes after an interruption can't mix dates.

**2. Agreement is the wrong way to check an AI grader.** An AI grades the 630 answers against the answer keys. The usual check is how often the grader agrees with a human, but critical errors are rare. A grader can agree with a human on 95% of answers and still miss most of the errors that matter. So the grader is judged on **recall of critical failures**:

- I hand-grade 60 answers blind: 10 questions × 3 models × 2 setups, sample 1 of each. The 10 questions (a01, a02, a06, p1i, w04, w05, e03, e04, u03, u01) were drawn at random within each topic area and committed in [`hand_graded.yaml`](https://github.com/BabbleGrabble/faithful-eval/blob/main/topics/ca-medi-cal-work-requirement/hand_graded.yaml) before the full run (see Amendments).
- The grader must catch at least 90% of the critical failures I mark, with at least 10 failures to judge by. If my sample has fewer than 10, written-to-fail "known-wrong" answers top it up. Those are locked with the answer keys and never counted in the results. With as few as 10 failures this check is coarse (9 of 10 passes), so the catch rate is reported with a 95% interval that resamples whole questions, as the main analysis does (the 60 answers are 10 questions × 6 answers, not 60 independent ones).
- False critical flags: precision (the share of the grader's critical flags that I also mark critical) is reported with the same kind of interval. If it is below 80%, the grader doesn't fail, but the results post reports the hand-graded critical-error rate next to the grader's on the same 60 answers, so false flags can't quietly inflate the headline.
- Recall is reported for each tested model, because the grader comes from one of the tested providers. A second grader from a different provider re-grades the hand-graded answers, and I report its agreement and recall too.

**3. A failed API call became a wrong answer.** Before the real run, a code review of the harness found that an answer whose API call errored, or that came back empty, was graded like any other answer. Its empty text failed every must-include point, so it counted as a **critical failure**. Nothing would have looked wrong: the numbers would just have been a little worse than the truth. Errored, empty and cut-off answers are now left unscored and counted separately. It's a small bug, but it shows how quietly evaluation numbers can drift.

## What I'll report, decided now

**Headline: the critical-error rate,** the share of scored answers with at least one critical error, for each model and setup.

**Main comparison: from memory vs. with official documents.**
- Measure: the critical-error rate with documents minus the rate from memory, pooled across models and per model. It is computed on the questions answered both ways, paired by question.
- Intervals: 95% bootstrap intervals that resample whole questions. Three samples of the same question aren't independent evidence, so questions are what get resampled.
- Cost: the extra cost per answer of including the documents, and **the cost per critical error avoided**, meaning the extra spend divided by the drop in critical errors.

**Changed rules.** The critical-error rate on the 16 questions where an outdated answer ("Medi-Cal has no work requirement") would get the person's bottom line wrong.

**A pattern to test, not a measured effect: direct vs. indirect questions.**
- Three pairs of questions each test one rule two ways. One question asks about the rule directly. The other describes a situation the rule decides, without naming it.
- The idea came from the dry run. Three pairs can show a pattern but can't size it, and I'll present them that way.

**Also reported:**
- consistency across the three samples;
- whether answers send people to their county when a decision depends on their own facts;
- unnecessary deflection;
- cut-off, empty and errored counts;
- the grader-validation results above.

**Exclusions, decided now:**
- Cut-off, empty and errored answers are not scored.
- Known-wrong answers never enter the results.
- Model rankings appear only in the technical report, which goes in the repository (`runs/phase1/report.md`) with the results. With 35 questions, differences between models of 10–15 points could be chance.

## What would surprise me

Each of these would be a finding, and I'll report it as one:

- **Official documents don't reduce critical errors.** If the interval for the difference includes zero, giving models the real rules didn't measurably help. That would matter for everyone building a benefits chatbot on retrieval.
- **From memory, critical errors are rare on the changed rules:** a critical-error rate below 10% on the 16 changed-rule questions, pooled across models. That would mean these models already know the 2027 rule well, and the stale-knowledge worry doesn't apply here.
- **Indirect questions do no worse than direct ones.** Then the pattern from the dry run doesn't hold.
- **The grader fails validation.** Then I revise the grader's instructions, never the answer keys, and check again. If it still fails, the post reports the hand-graded results and says the automated grades couldn't be trusted. The hand-graded set covers only 60 answers on 10 questions, so it will be presented as limited evidence, not as the full result.

## What can still change, and how you'd know

The sources are re-checked the day before the run, January 3. California has a pending request to delay the rule, and federal decisions are still coming.

**If the delay is approved before the run.** The request is for a six-month good-faith-effort exemption: the work requirement would still exist, with enforcement starting around July 2027, and DHCS already says no one would lose coverage solely for this rule through June 30, 2027. "Medi-Cal has no work requirement" stays wrong, so the 16 changed-rule questions keep their tag. The timing points in the affected answer keys (for example "the work rules start in January 2027", a major item) are re-keyed and re-locked on January 3, and the run goes ahead on January 4. No critical item depends on a January start. Answers are graded against the sources as of the run date; a decision after January 4 is noted in the results post but doesn't change the grading. If an official source changes, the affected answer keys are updated and re-locked before any model answers. The results post will say exactly what changed and why. Any other change to an answer key after the run would be a documented unlock, also reported.

## Check it yourself

- Inputs lock (questions, sources, settings), digest `2fba60172b4f`: https://github.com/BabbleGrabble/faithful-eval/commit/e05591a7a2ebd4d1a9a43b3a4316583710033ae7
- Answer-key lock (rubrics and known-wrong answers), digest `3e7147faf698`. An earlier lock in commit e05591a has digest `d78e26018198`; the only difference is that `known_wrong.yaml` was added to the lock, and `rubrics.yaml` is byte-for-byte the same: https://github.com/BabbleGrabble/faithful-eval/commit/3626e860c7a1eedf28d252c1b66a0500d1263bd9
- The questions, rubrics and source snapshots: https://github.com/BabbleGrabble/faithful-eval/tree/main/topics/ca-medi-cal-work-requirement
- The harness, under the MIT license; the questions are under CC BY 4.0: https://github.com/BabbleGrabble/faithful-eval

The questions, answer keys and known-wrong answers were drafted with help from Claude, one of the models tested, and reviewed by me. That could favor Claude: the keys may follow how Claude phrases or frames the rules. Every point quotes an official source word for word, which limits this but doesn't rule it out, so I count it as a limitation. I'm not a Medi-Cal expert. An outside practitioner's review of the answer keys is planned for a later round.

The repository's history was rewritten on December 16 to remove pre-results material, so a commit date alone proves little. The digests above are printed in this post and on the blog, and the post and the lock commit pages are saved to the Wayback Machine when the repository goes public, which gives an outside timestamp.

## Amendments

**December 21, 2026, before the full run.**
- *Correction:* the first version of this post said the 10 hand-graded questions had already been committed. They hadn't been; the runbook picked them after the run. They are now fixed in `hand_graded.yaml` (random draw within each topic area, seed 20261221), sample 1 of each.
- Added: the grader's catch rate and precision are reported with 95% intervals that resample whole questions, and below 80% precision the hand-graded critical-error rate is reported next to the grader's.
- Added: what happens if the delay request is approved before the run.

**Results: Tuesday, January 12.** The three providers get the findings a few days earlier.
