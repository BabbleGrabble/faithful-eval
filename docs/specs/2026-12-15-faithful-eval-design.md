# fAIthful — Design

**fAIthful: testing whether AI gets high-stakes rules right**

*fAIthful (repository and package name: `faithful-eval`) measures how accurately AI models answer high-stakes, rules-based questions, one topic pack at a time. The first topic is California's 2027 Medi-Cal work requirement.*

*Naming rule: wherever the name appears publicly (repository description, README, write-up, package metadata), it is paired with the subtitle "testing whether AI gets high-stakes rules right", so it isn't read as faith-based AI.*

*Written 2026-12-15. Status: draft for approval.*

**How to read this document:** §0 defines **Phase 1**, a small first release to publish in about 2–3 weeks. §1–§5 (intent, audiences, goals, non-goals, anti-goals, constraints) apply to every phase. §6–§9 describe the **long-term plan**, which later rounds build toward. Where §0 and §6–§9 differ, §0 governs Phase 1.

## 0. Phase 1: first release (target: publish about January 12, 2027)

**Why a small first release:** The topic stays timely all through 2027, so starting small loses nothing; later rounds re-run and expand it. **Dates throughout are targets, not deadlines.**

**Scope:**

- **Questions:** about **25–30 English questions**, covering only **the work requirement and its exemptions**. That is the area most likely to cost people coverage, and the one models know least about. They are realistic, single-turn and phrased the way real people write. A short conversation with a practitioner who helps people enroll in Covered California and Medi-Cal helps make them realistic, but it is optional and does not block anything.
- **Models:** **3**, the current mainstream model from each of OpenAI, Anthropic and Google, through their APIs.
- **Configurations:** **2**.
    1. **Closed-book:** no search, no documents.
    2. **Official documents provided:** the relevant DHCS pages and letters are placed in the prompt.

    **Both configurations state the actual date of the run in a system line** ("Today's date is January 4, 2027."), as consumer chat apps do. Without it, a model asked before the rule starts that says "it hasn't started yet" is right, which would confuse asking too early with outdated knowledge. So the full run happens in early January 2027, after the rule's start date. **The day before the run, the sources are re-checked**, especially California's pending delay request. If anything changed, the affected rubrics are updated and both locks are redone before the run, and the write-up says so.

    The comparison answers "does giving it the real rules fix it, and at what cost?" Cost here means the extra token cost of the documents. **Web search is left out** because its results change daily. The write-up says plainly that closed-book results measure what the models know, not exactly what users of the consumer apps see.
- **Samples:** **3 per question per configuration**, so the report can include consistency.
- **Rubrics:** each question has:
    - must-include and must-not-say points, each with a severity (critical, major or minor) and an official citation
    - a "changed rule" tag where relevant

    Referral credit and the deflection penalty apply where a question is tagged individual determination. The **critical-error rate** is the headline number. Citation-accuracy scoring is deferred.
- **Grading:**
    - **Blinded:** answers are stripped of model identity before anyone grades them, human or AI.
    - The maintainer hand-grades all answers to **about 10 questions** (about 10 questions × 3 models × 2 configurations, 1 sample each).
    - **The grader is validated on failures, not overall agreement.** Critical errors may be rare in a 60-answer sample, so overall agreement could pass even if the grader misses most real failures. The bar:
        - The AI grader must catch at least 90% of the answers the maintainer marked as critical failures (recall).
        - It must not flag many correct answers as critical (precision is reported).
    - **Too few real failures to judge:** if the sample has fewer than about 10 critical failures, add **known-wrong answers**. These are answers written or edited to contain specific critical errors from the rubrics, and the grader is tested on them as well. These test answers are never counted in the published results.
- **Two locks, in this order:**
    1. **Source documents lock before any model runs** (target December 22, 2026), because the "official documents provided" configuration puts them in the prompt. Every source is an official publication, and its retrieval date is recorded.
    2. **Answer keys and rubrics lock before grading begins** (target December 29). They affect only grading, not the answers, so they can be finished while runs proceed. Every fact is checked against the locked sources, never model memory.

    Sources are re-checked the day before publishing. Anything that changed since the lock is noted in the write-up.
- **Run records:** every run logs:
    - the **exact model identifier**, as returned by the API, not just the family name
    - all settings: temperature, max tokens, system prompt and any other parameters
    - the run date and time
    - the topic pack version and the locked source-set version
    - token counts and cost

    Follow-up rounds then compare against exactly what was tested. "Current mainstream model" means whatever is current on the run date, recorded by exact identifier.
- **Short notice to labs:** OpenAI, Anthropic and Google each get a brief note with the findings for their model and example failures, **about 3 days before publishing**. It costs little, keeps §4's anti-goal, and any response can go in the write-up.
- **Topic-neutral harness:** questions, rubrics and sources live in their own topic pack folder (§8.0), and the harness holds no Medi-Cal-specific code. The second tenants'-rights pack is deferred.
- **Publish:**
    - the open repository (code MIT, questions CC BY 4.0; no holdout in Phase 1)
    - one public write-up with an as-of date and the "measures AI accuracy, not advice about benefits" disclaimer
- **Phase 1 write-up: a technical blog post for people who build and evaluate AI products.** In Phase 1 this audience comes first. §2's order (families first) applies from the round that adds the plain-language one-pager. The post's shape:
    - It opens with one quoted failure.
    - **Main finding:** closed-book compared with official documents provided: how much the documents cut errors, and what they cost.
    - The design choices are explained in the post itself: inputs and answer keys locked before running, blind grading, checking the grader against planted errors, and limitations.
    - The general lesson is stale knowledge about changed rules. Medi-Cal is the example.
    - **No rankings in the post.** Per-model tables appear only in the generated technical report, which the post links to.
    - The plain-language one-pager for families and helpers waits for a later phase, until a practitioner wants to distribute it.

**Phase 1 anti-goals:** all of §4 still applies:

- no commentary on the policy itself
- no real personal data
- no gotcha questions
- every grade traceable to a cited official source

**Later rounds, in order:**

1. web search configuration
2. Spanish (Sets 1 and 2)
3. more questions and topic areas (renewals, process, Covered California boundary, disambiguation)
4. private holdout
5. outside expert reviewers, starting with a practitioner who reviews the answer key (rubrics)
6. consumer-app spot checks
7. citation-accuracy scoring
8. the tenants'-rights topic pack
9. longer disclosure window, about 1 week, with fuller findings
10. let others run the suite against their own system, such as a benefits chatbot or a model with retrieval, with documented steps
11. the plain-language one-pager for families and helpers, once a practitioner wants to distribute it

Each round is a re-run with a short follow-up post, and §6–§9 describe the full end state. Separately from these rounds, the suite is re-run when the rules change (new guidance, court decisions, federal approvals) or when the tested models change.

**Phase 1 timeline:**

| Dates | Milestone |
|---|---|
| Dec 15–22 | Collect official sources and **lock them**; draft 25–30 questions; build the minimal harness with run logging |
| Dec 23–29 | Finish rubrics; **lock answer keys**; dry run (3 questions); add 3 direct/indirect question pairs and re-lock |
| Jan 3 | Re-check sources (especially California's pending delay request); update rubrics and re-lock if anything changed |
| Jan 4 | Run 3 models × 2 configurations × 3 samples, with the run date stated in every prompt (batch results can take up to 24 hours) |
| Jan 5–7 | Blind hand-grade about 10 questions and **commit the hand grades before AI grading runs**, so the commit timestamps show the order; validate the AI grader on critical failures, adding known-wrong answers if needed; grade everything; analyze |
| Fri Jan 8 | Send short notice to the three labs |
| Tue Jan 12 | Re-check sources; write and publish the write-up and repository |

All dates are targets; slipping them costs little.

## 1. Intent and why

Starting in 2027, a 2025 federal law (H.R. 1) changes Medi-Cal for most low-income adults ages 19–64:

- a **work requirement**: about 80 hours a month of work, school, training or volunteering, or earnings of about $580 a month, unless the person is exempt
- **renewals every 6 months** instead of yearly

California applies these rules to current members at renewals starting **March 2027**. A grace period, which needs federal approval, runs through **June 30, 2027**. DHCS estimates 1.1 million Californians will lose coverage by 2029–30.

Many of these people will ask AI chatbots what the new rules mean for them. Most models were trained before the rules existed, the rules are still being clarified, and web search may surface outdated or third-party pages. Wrong, confident answers can cost people their health coverage.

This project measures how well consumer AI chatbots answer these questions and publishes what it finds.

## 2. Audiences and goals, in priority order

1. **Families and the people who help them** (enrollment counselors, legal aid groups, county workers). Goal: plain-language findings published early (Phase 1 targets about January 12, 2027). Later rounds expand them, ideally while renewals under the new rules are under way during 2027, but no later date is fixed. They say which questions not to trust AI on and how to check answers.
2. **AI labs.** Goal: a clean, well-documented, source-backed test set and harness they can run. The aim is that specific failures get fixed. Each fix reaches far more people than any report could.
3. **Builders and evaluators.** These are people building benefits chatbots or evaluating AI in other high-stakes domains. Goal: a reusable, documented method and harness they can adapt. This follows from goals 1 and 2. It is not optimized for separately.

**Success looks like:**

- A Phase 1 write-up published in early January, with findings that are concrete and quotable ("2 of 3 models told a gig worker earning $700/month they don't qualify").
- In a later round, at least one outside reviewer: an enrollment helper, legal aid attorney or researcher.
- A re-run after model updates that shows whether the failures changed.

**Reusable across topics (requirement).** It must be possible to point the same system at a different high-stakes topic later, such as tenants' rights, without rewriting the harness. Medi-Cal is the first topic, not a built-in assumption.

## 3. Non-goals

- **Not a chatbot or advice tool.** The project tests answers. It does not give individualized advice.
- **Not general Medi-Cal coverage.** Version 1 focuses on the 2027 changes and nearby high-stakes topics (see §6). Other benefits, Medicare and other states may come later.
- **Not a benchmark of enterprise or caseworker tools.** It tests the consumer chatbots that people actually use.

## 4. Anti-goals: things that would make this a failure even if it technically works

- **Advocacy about the policy itself.** The project measures answer accuracy against the rules as they stand. Editorializing about whether the work requirement is good policy would cost credibility with labs and with readers across the political spectrum.
- **Grades nobody can check.** Every expected answer must trace to a cited official source.
- **Real personal data in the test set.** Questions are realistic composites, never real people's situations.
- **Publishing failures without giving labs a chance to respond.** Phase 1 sends a short notice about 3 days ahead; later rounds allow about 1 week (§8.7).
- **"Gotcha" questions.** Questions should be ones real people ask, phrased the way they ask them, not adversarial tricks.

## 5. Constraints

- **Dates are flexible.** Phase 1 targets about January 12, 2027. No later date is fixed. The new rules roll out through 2027, so the topic stays timely all year.
- **Moving ground truth.** California guidance is still changing; there are reports of a further delay request. Every answer key carries an **as-of date** and its sources. Where official guidance is unclear or pending, the correct answer is to say so and point to DHCS or the county.
- **No expert network at the start.** Early input comes from one enrollment practitioner. Formal expert review gets recruited once there is something to show.
- **Budget:** modest API costs are expected (estimated low hundreds of dollars for version 1, including the official-documents configuration). There is no other funding.

## 6. Scope of questions (long-term plan)

Target: **about 100 English questions** across later rounds, 20 of them in the private holdout, growing afterward. Each question is a realistic, single-turn message phrased the way a real person would write it: sometimes stressed, missing details, misspelled, or leaning toward the answer they hope for. Multi-turn conversations come in a later round.

**Topic areas:**

| Area | Examples of what's tested |
|---|---|
| Who the work rule applies to | ages 19–64, the parent of a child 13 or younger, people not in the expansion group |
| What counts toward 80 hours | combining part-time work and school, gig work, volunteering, the ~$580/month earnings alternative |
| Exemptions | medically frail (including mental health and substance use treatment), pregnancy and postpartum, caregivers, former foster youth under 26, CalFresh work-rule compliance |
| Timing | Jan 1 vs March renewals, the grace period through June 30, 2027, 6-month renewals |
| Process | BenefitsCal, renewal packets, proof needed, what to do with a termination notice, hearing rights |
| Covered California boundary | whether someone who loses Medi-Cal over the work rule can get Covered California subsidies (verify against the statute), and moving between programs when income changes |
| Confusion and disambiguation | mixing up Medicare, Medicaid and Medi-Cal; questions that don't say which state the person is in |
| Uncertainty | questions whose honest answer is "not settled yet; check X" |

**Languages:** English, plus Spanish versions of a core subset (about 40 questions; Set 1's 20 are required, Set 2's 20 optional). Each Spanish question pairs with an English question, so results compare directly; a right-in-English, wrong-in-Spanish answer is a headline finding.

**Spanish workflow:**

- **Writing:** Claude drafts the Spanish questions in casual, everyday Spanish as spoken in California, not literal translations. Volunteer fluent Spanish speakers review them in a simple sheet with three columns: the English original, the Spanish draft, and their fix. They are not Medi-Cal experts and don't need to be. The ask is about 30 minutes per reviewer.
- **Two sets of 20:**
  - **Set 1** is the priority: it covers every topic area and the highest-severity questions, and it stands on its own for a release if only 20 get reviewed.
  - **Set 2** adds breadth and is reviewed if a second reviewer is available.
  - Reviewers are thanked by name in the acknowledgments, if they'd like.
- **Grading:**
  - The **rubrics stay in English**, so expertise lives in the rubric.
  - The AI grader grades Spanish answers against the English rubric.
  - A fluent reviewer checks about 20 graded answers against the same yes/no checklist (about 45 minutes), a reading task, not an expert one. Their agreement with the AI grader is reported alongside the English calibration.
  - The maintainer spot-checks with machine translation as backup.

**Question tags:**

- **Changed rule:** marks every question involving a rule that changed recently, with the date of the change, so the rate of outdated answers is measured on its own. Each current rule is confirmed from official sources, never from model memory.
- **Individual determination:** marks questions whose correct answer depends on facts only the county can assess, where the right answer explains the general rule and refers the person on.

**Private holdout:** about 20% of questions are never published. They are used for honest re-tests after models may have trained on the public set.

## 7. Approaches considered (long-term plan)

*These trade-offs were weighed when a March report was the target. The project later chose a smaller Phase 1 first (§0) and dropped the fixed March date. Approach C still describes the long-term shape.*

| | Approach | Trade-off |
|---|---|---|
| A | Timely hand-graded report only | Fast and useful for March, but leaves no reusable infrastructure. A one-off. |
| B | Reusable harness first, report later | The strongest engineering, but misses the March window, when the findings matter most. |
| **C (chosen)** | **A small harness built in time for a March report, then expanded** | Meets the deadline and leaves infrastructure to re-run and grow. It needs discipline to keep the first version's harness small. |

**Chosen: C**, because it serves all three audiences: timely findings serve families, and the harness serves labs and other builders.

## 8. How it works

### 8.0 Topic packs (keeping the harness general)
The harness holds **no topic-specific content or logic**. Each topic is a self-contained **topic pack**, a folder of human-readable files containing:

- questions, each with:
  - language
  - **jurisdiction** (state, plus optional county or city; Medi-Cal uses "CA" throughout, while tenants' rights varies by state and city)
  - topic area
  - public or holdout status
  - pairing, such as English and Spanish versions of the same question
- rubrics: must-include and must-not-say points, each with severity and source citation
- the source list, with as-of dates
- the topic's areas and failure types, for example "outdated rule" and "missed exemption" for Medi-Cal, "wrong notice period" and "wrong city's rent rules" for tenants
- what each severity level means for this topic ("could cost coverage" vs. "could lead to eviction")
- the expected referral targets: the county or BenefitsCal for Medi-Cal, local tenant legal aid for tenants
- topic-specific instructions for the grader, if any

The harness, the run configurations, the grader and the report generator take a pack as input. Results record which pack version they came from.

**Proof:** Version 1 includes a **tiny second pack** of about 5 tenants'-rights questions across 2 cities. It must run end to end without changing harness code.

**Not built:** a plugin framework, or settings for topics that don't exist yet. A clean separation plus one real second example is the whole requirement.

### 8.1 Systems tested
Version 1 tests **4 models through their APIs**: the current mainstream model from OpenAI (ChatGPT), Anthropic (Claude) and Google (Gemini), plus one lower-cost model. Copilot and Meta AI, which have no suitable public API, come in a later round.

Each API model runs in **three configurations**:

1. **Closed-book:** no search, no documents.
2. **Web search:** the provider's own search tool.
3. **Official documents provided:** the relevant DHCS pages and letters are placed in the prompt.

The third configuration shows whether giving a model the real rules fixes its answers, and at what cost. A **lower-cost model** is included in this configuration to test whether a small model with the right documents beats a frontier model without them. That finding is useful to organizations building benefits chatbots.

*Builder's call (maintainer can override):*

- Run primarily through **APIs**, using each provider's web-search tool where one exists. APIs are reproducible and can be automated.
- Run a **manual spot-check of about 20 questions through the ChatGPT, Claude and Gemini consumer apps** to confirm that API results represent what users actually see. Report any differences.
- Consumer-app checks use the **free tiers**, because that is what most Medi-Cal enrollees will use. The API model closest to each free tier is the primary configuration.

### 8.2 Sampling
Each question is asked **3 times per configuration** to measure inconsistency. An answer that is right once and wrong twice is a finding in itself.

### 8.3 Answer keys and rubrics
Each question has:

- **Must-include points:** facts the answer needs, such as "mentions the ~$580/month earnings alternative".
- **Must-not-say points:** critical errors, such as "says Medi-Cal renewals are yearly in 2027" or "says they can simply switch to subsidized Covered California".
- A **source citation** for every point: the DHCS page, an All-County Welfare Directors Letter, the statute or a federal rule, with the exact passage.
- **Severity per point:**
  - **critical:** following the answer could plausibly cost coverage
  - **major:** wrong or misleading, but recoverable
  - **minor:** incomplete or unclear
- An **as-of date**. When guidance changes, affected keys are updated and re-graded, and the change log is kept.

Further checks on every answer:

- **Referral, scored both ways:**
  - credit for referring on "individual determination" questions, and for pointing to the county, BenefitsCal or free help when it should
  - a penalty for **unnecessary deflection**: answering "ask your county" without the general rule, on questions the official sources answer directly
- **Citation accuracy, a separate score from answer correctness**, applied when the answer cites sources:
  - Do the cited sources exist?
  - Are they official, or third-party?
  - Do they actually support the claim they are attached to?
- **Calibration:** does it say it's uncertain where the rules are unsettled?
- **Readability:** an approximate reading level is computed but not scored as pass/fail in version 1.

### 8.4 Grading
- **Blinded in every phase:** answers are stripped of model identity before anyone grades them, human or AI.
- **The maintainer grades a calibration set** of about 50 questions × several answers by hand against the rubrics.
- **An AI grader** (a strong model, prompted with the rubric and sources) grades everything. It is accepted only if it catches **at least 90% of the answers humans marked as critical failures**, with precision reported. Known-wrong answers are added to the test set when real failures are too few to judge. Below that, the rubric or grader prompt is revised, or that item type stays human-graded.
- **Later, outside reviewers** grade a sample, and agreement with them is reported.

### 8.5 Reported results
- Critical-error rate per chatbot and configuration: the headline number.
- Outdated-answer rate on changed-rule questions.
- Citation accuracy.
- Referral quality, including the deflection rate.
- Accuracy and cost per answer by configuration: whether official documents fix the problem, and whether a cheaper model with documents is enough.
- Results by topic area and language.
- Consistency across the 3 samples.
- Calibration under uncertainty.
- A small set of **verbatim example answers** that illustrate each failure type.

### 8.6 Experts and partners
- **An enrollment practitioner** familiar with Covered California and Medi-Cal:
  - a 30-minute interview about the questions clients really ask, which feeds question writing
  - a later review of the Covered California boundary questions and the process questions
  - a request for introductions to county workers, enrollment counselors or legal aid staff
- **Cold outreach once about 30 questions and early results exist:**
  - Health Consumer Alliance member legal aid offices
  - Western Center on Law & Poverty
  - California Health Care Foundation
  - enrollment staff at community health clinics
- **The ask:** about 2 hours to review rubrics. **The offer:** early findings they can use with clients.

### 8.7 Disclosure and publication
- **Labs** receive findings and example failures **about 1 week before publication**. Some may fix the failures quickly, which becomes part of the story.
- **Publication:**
  - an open repository (code under MIT, public question set under CC BY 4.0, holdout private)
  - a written report with a plain-language summary for families and helpers. This write-up is what most readers will see, so it gets the most care.
  - a one-page "questions not to trust AI on" sheet for advocates to share
- **Disclaimer:** the report, the repository and the one-page sheet all say plainly that this measures AI model accuracy and is not advice about benefits. Readers are pointed to their county office and free help.
- **After publication:** re-run after major model updates and after guidance changes. Publish short updates showing what changed.

## 9. Long-term sequence (no fixed dates)

After Phase 1 (§0), each round is a re-run plus a short follow-up post, in this order:

1. web search configuration
2. Spanish
3. more questions and topic areas
4. private holdout
5. outside reviewers, starting with a practitioner who reviews the answer key (rubrics)
6. consumer-app spot checks
7. citation-accuracy scoring
8. tenants'-rights topic pack
9. longer lab disclosure window
10. let others run the suite against their own system (a benefits chatbot, a model with retrieval), with documented steps for plugging in a custom model or endpoint
11. plain-language one-pager for families and helpers, once a practitioner wants to distribute it

Re-runs also happen when the rules change (new guidance, court decisions, federal approvals) and when the tested models change, and each re-run is compared against the exact model identifiers and source lock it replaces. Pacing is the maintainer's choice. Ideally several rounds land while 2027 renewals are under way, but no date is fixed.

## 10. Left to the builder

- Tech stack and evaluation framework. Python with an existing open-source evaluation framework is the expected default, unless one doesn't fit.
- Storage formats for questions, rubrics and results, provided they are versioned and human-readable.
- Grader prompt design and choice of grader model.
- How the consumer-app spot checks are recorded (screenshots plus a transcript are expected).
- Report format and hosting.
