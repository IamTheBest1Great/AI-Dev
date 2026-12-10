# Three applied AI platforms

## Table of contents

**Platform boundaries**

- [Which parts of the telecom, compliance, and commerce projects can share infrastructure?](#q1)

**Customer intelligence**

- [How could chat and voice safely reuse a telecom support capability?](#q2)

**Compliance documents**

- [Why must regulatory search track effective dates as well as publication dates?](#q3)

**Claims processing**

- [Which claim checks should remain deterministic?](#q4)

**Commerce discovery**

- [How should ranking differ for a laptop description and an exact marine part code?](#q5)

**Evaluation**

- [Can the three platforms use one acceptance score?](#q6)


## Platform boundaries

<a id="q1"></a>

### Which parts of the telecom, compliance, and commerce projects can share infrastructure?

Share document acquisition, provenance, access filtering, evaluation tooling, and observability where contracts agree. Keep authoritative business rules, domain schemas, and acceptance thresholds with each application. Reuse a component only after demonstrating that its permission and failure behavior fits both consumers.


## Customer intelligence

<a id="q2"></a>

### How could chat and voice safely reuse a telecom support capability?

Translate each channel into a scoped customer request and call the same authorized business service. Preserve channel-specific turn state, delivery receipts, and interruption behavior. Test the same account lookup through both channels and a denied lookup through each.


## Compliance documents

<a id="q3"></a>

### Why must regulatory search track effective dates as well as publication dates?

An amendment can be published before it takes effect or replace only part of an earlier document. Model the relevant jurisdiction, provision, scope, and time interval. Test the same question on dates before and after a known change and verify the cited provision.


## Claims processing

<a id="q4"></a>

### Which claim checks should remain deterministic?

Validate required fields, amounts, arithmetic, and explicit business rules against trusted policy data. Use a model to help extract or summarize ambiguous evidence, retain source regions, and route uncertain cases to an authorized reviewer. Evaluate false acceptance separately from review volume.


## Commerce discovery

<a id="q5"></a>

### How should ranking differ for a laptop description and an exact marine part code?

For a descriptive request, parse constraints and rank candidates by attributes and relevance. For an exact part code, preserve identifier matching and verified compatibility. If compatibility evidence is missing, surface that uncertainty before helping draft a quotation request.


## Evaluation

<a id="q6"></a>

### Can the three platforms use one acceptance score?

Use shared evaluation machinery but define outcomes per workflow: correct authorized resolution in telecom, auditable extraction or policy mapping in compliance, and valid matches in commerce. A single average can hide a serious failure in the smallest workflow.

