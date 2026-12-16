<!--
DRAFT for publication around Dec 21-22, 2026. No results, no dry-run numbers, no quotes from specific models.
Before publishing: re-check the status of California's delay request, make the repository public, and confirm the commit links resolve.
-->

# Before the results: what I'll measure when California's Medi-Cal work rule starts

*fAIthful: testing whether AI gets high-stakes rules right · Pre-registration for Phase 1 · published December 21, 2026, before any full-run answer exists*

> This measures AI model accuracy and is not advice about Medi-Cal or any other benefit. For help with your coverage, contact your county social services office or the Health Consumer Alliance (healthconsumer.org).

Rules change faster than training data. When a rule that affects people's health coverage changes, a model's training data is full of the old version, and an outdated answer sounds just as confident as a current one.

California's Department of Health Care Services (DHCS) puts it this way: "Starting January 1, 2027, some adults will need to work, volunteer, go to school, or be in training to get or keep their Medi-Cal." That means at least 80 hours a month, unless they are exempt. California has asked federal regulators for a six-month delay, and as of December 21, 2026, that request is still pending. Millions of people are covered by Medi-Cal, and many will ask a chatbot what the change means for them. On January 4 I'll ask three leading models 35 of those questions, and I'll publish the results on Tuesday, January 12.

This post says what I'll measure, how, and what would count as each outcome, before any answers from the full run exist. The questions, the official sources and the answer keys are locked in the repository, and the lock commits are linked below so anyone can check that nothing moved after the results came in.

## The test

- **Questions.** 35 single-turn questions, phrased the way people actually ask, in four areas:
  - who the rule applies to;
  - what counts toward the 80 hours;
  - exemptions;
  - points that are still unsettled, such as timing, pending federal decisions and a court ruling from October 2026.
- **Answer keys.** Each question has points the answer must include and points it must not say. Each point has a severity and a verbatim quote from an official source:
  - **critical:** following the answer could plausibly cost someone their coverage;
  - **major:** wrong or misleading, but recoverable;
  - **minor:** incomplete or unclear.
- **Models.** The most capable generally available model from each of three providers, through their APIs at high reasoning effort: `gpt-6.3-astra`, `claude-fable-5-2` and `gemini-4-carbon`. The run records the exact model IDs the APIs return.
- **Two setups.**
  1. **From memory:** no documents and no search.
  2. **With official documents:** about 20,000 tokens of official text in the prompt. That covers the federal statute section, the federal rule, and DHCS pages and plans.
- **Samples.** Three per question per setup, for 630 answers.

## Three design problems, and what I did about them

**1. The date problem.** Models don't know today's date unless they are told. A dry run in mid-December showed why that matters. A model asked about the rule before January 1 that says "it hasn't started yet" is *right*. Test it that way, and "outdated knowledge" and "asked too early" look identical. Consumer chat apps tell the model the date, so every prompt in this test does too ("Today's date is January 4, 2027."). The run waits until after the rule starts. One fixed date is stamped on the whole run, so a run that resumes after an interruption can't mix dates.

**2. Agreement is the wrong way to check an AI grader.** An AI grades the 630 answers against the answer keys. The usual check is how often the grader agrees with a human, but critical errors are rare. A grader can agree with a human on 95% of answers and still miss most of the errors that matter. So the grader is judged on **recall of critical failures**:

- I hand-grade 60 answers blind: 10 questions × 3 models × 2 setups. The 10 questions were picked and committed before any full-run answer existed.
- The grader must catch at least 90% of the critical failures I mark, with at least 10 failures to judge by. If my sample has fewer than 10, written-to-fail "known-wrong" answers top it up. Those are locked with the answer keys and never counted in the results.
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
- Model rankings appear only in the technical report. With 35 questions, differences between models of 10–15 points could be chance.

## What would surprise me

Each of these would be a finding, and I'll report it as one:

- **Official documents don't reduce critical errors.** If the interval for the difference includes zero, giving models the real rules didn't measurably help. That would matter for everyone building a benefits chatbot on retrieval.
- **From memory, critical errors are rare on the changed rules:** a critical-error rate below 10% on the 16 changed-rule questions, pooled across models. That would mean these models already know the 2027 rule well, and the stale-knowledge worry doesn't apply here.
- **Indirect questions do no worse than direct ones.** Then the pattern from the dry run doesn't hold.
- **The grader fails validation.** Then I revise the grader's instructions, never the answer keys, and check again. If it still fails, the post reports the hand-graded results and says the automated grades couldn't be trusted. The hand-graded set covers only 60 answers on 10 questions, so it will be presented as limited evidence, not as the full result.

## What can still change, and how you'd know

The sources are re-checked the day before the run, January 3. California has a pending request to delay the rule, and federal decisions are still coming. If an official source changes, the affected answer keys are updated and re-locked before any model answers. The results post will say exactly what changed and why. Any other change to an answer key after the run would be a documented unlock, also reported.

## Check it yourself

- Inputs lock (questions, sources, settings), digest `2fba60172b4f`: https://github.com/BabbleGrabble/faithful-eval/commit/e05591a7a2ebd4d1a9a43b3a4316583710033ae7
- Answer-key lock (rubrics and known-wrong answers), digest `3e7147faf698`: https://github.com/BabbleGrabble/faithful-eval/commit/3626e860c7a1eedf28d252c1b66a0500d1263bd9
- The questions, rubrics and source snapshots: https://github.com/BabbleGrabble/faithful-eval/tree/main/topics/ca-medi-cal-work-requirement
- The harness, under the MIT license; the questions are under CC BY 4.0: https://github.com/BabbleGrabble/faithful-eval

The questions, answer keys and known-wrong answers were drafted with help from Claude, one of the models tested, and reviewed by me. I'm not a Medi-Cal expert. An outside practitioner's review of the answer keys is planned for a later round.

**Results: Tuesday, January 12.** The three providers get the findings a few days earlier.
