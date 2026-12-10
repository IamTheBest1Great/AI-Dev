# Clinical knowledge assistant

## Table of contents

**Scope and evidence**

- [What is a useful first release for a clinical knowledge assistant?](#q1)

**Data and tenancy**

- [Why build an early demonstration with synthetic or properly authorized de-identified examples?](#q2)

**Document pipeline**

- [A scanned guideline loses the condition attached to a recommendation. What should be fixed first?](#q3)

**Retrieval and grounding**

- [How would you handle two approved documents that give different answers?](#q4)

**Evaluation**

- [What would you measure before a pilot?](#q5)

**Delivery**

- [How would you demonstrate operational readiness to the client?](#q6)


## Scope and evidence

<a id="q1"></a>

### What is a useful first release for a clinical knowledge assistant?

Start with authorized staff searching a small collection of approved reference documents. Return cited passages, source revision, and an explicit insufficient-evidence outcome. Keep patient-specific diagnosis and treatment decisions outside that initial scope.


## Data and tenancy

<a id="q2"></a>

### Why build an early demonstration with synthetic or properly authorized de-identified examples?

It allows the team to evaluate extraction, permissions, retrieval, and citation behavior without using identifiable records by default. Verify data rights and deployment requirements with the responsible organization before introducing real clinical data. A convincing demo does not establish that a deployment meets those requirements.


## Document pipeline

<a id="q3"></a>

### A scanned guideline loses the condition attached to a recommendation. What should be fixed first?

Compare the page image, recognized text, layout blocks, and indexed passage. Restore the relationship at the first stage that broke it. Have an appropriate reviewer verify that the relevant condition and source location survive retrieval.


## Retrieval and grounding

<a id="q4"></a>

### How would you handle two approved documents that give different answers?

Resolve scope, population, effective dates, and supersession using authoritative metadata. When both remain applicable and the conflict is unresolved, present the evidence and escalate to an appropriate reviewer. Do not ask a similarity score to choose clinical authority.


## Evaluation

<a id="q5"></a>

### What would you measure before a pilot?

Measure retrieval of sufficient approved evidence, citation accuracy, unsupported claims, appropriate abstention, and access isolation. Include superseded documents, ambiguous questions, and plausible passages from the wrong policy. Have qualified reviewers assess consequential cases.


## Delivery

<a id="q6"></a>

### How would you demonstrate operational readiness to the client?

Walk through a permitted question, a forbidden document, a revised guideline, and a withdrawal. Show the exact evidence visible at each stage and rehearse rollback. Deliver the evaluation set, release identities, ownership, and a process for reporting incorrect answers.

