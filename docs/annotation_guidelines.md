# Annotation Guidelines for Treatment-Outcome Expectations

## 1. Task overview

The goal of this annotation task is to identify and label patients' expectations about treatment outcomes in Reddit posts.

An expectation of treatment outcome is defined as:

> Any explicit or implicit expression of a belief, anticipation, hope or doubt about a treatment outcome, whether referring to a future anticipated effect or a past expected outcome.

Core requirements:

- An expectation must express a treatment -> outcome relationship.

Examples:

- "I hope this medication will reduce my pain"
- "I think this won't work"
- "I'm optimistic about this treatment"

## 2. Scope of annotation

A treatment includes any intervention undertaken to prevent, manage, or improve a health condition, symptom, health-related functional limitation, or health-related aspect of overall well-being, regardless of prescription status.

| Annotate | Do NOT annotate |
| --- | --- |
| Medication (prescribed or over the counter) | General self-improvement not linked to health (e.g., "digital detox" without health framing) |
| Medical procedures | Vague lifestyle changes without health or symptom relevance |
| Therapy (e.g., CBT, psychotherapy) | Purely abstract or non-health-related goals |
| Self-help interventions (CBT apps, meditation for anxiety) |  |
| Lifestyle interventions when used for health improvement (e.g., exercise for depression, diet changes for symptoms) |  |
| Supplements when explicitly linked to health outcomes |  |

### 2.1 Outcome scope rule

Annotate outcomes that refer to:

- Symptoms (e.g., anxiety, pain, insomnia)
- Functional improvement (e.g., working, leaving the house, attending school)
- Quality-of-life improvements (e.g., feeling normal again, regaining daily functioning)
- Emotional/psychological state changes linked to health conditions

| Annotate | Do NOT annotate |
| --- | --- |
| "reduce anxiety" | "become more productive in general" |
| "sleep better" | "improve my life overall" (if not health-linked) |
| "stop panic attacks" | "start going out more" (if no health context) |
| "go back to work without anxiety" |  |
| "leave the house again" |  |
| "function normally at school" |  |

### 2.2 Mixed cases rule

For mixed expressions, extract the health-relevant component including functional context.

| Example | Extract |
| --- | --- |
| "I hope therapy will help me leave the house without anxiety and become more productive in general" | "I hope therapy will help me leave the house without anxiety" |

## 3. Unit of annotation

The unit of annotation is a single expectation instance.

- An expectation instance is a single, coherent expectation about a treatment outcome expressed within a Reddit post.
- Each Reddit post may contain zero, one or multiple expectation instances.
- Each expectation instance must be annotated as a separate row in the dataset.
- The full Reddit post is used as contextual information to support identification and interpretation of expectation instances.
- Annotation is performed at the expectation-span level. Each expectation instance is annotated independently.
- Each expectation instance must express one coherent expectation.
- The expectation instance must be extracted according to the definition in Section 4.

A text span is considered an expectation if it expresses a belief, hope, concern, doubt or an anticipation about a treatment outcome, including:

- What a treatment will do
- What a treatment will not do
- What might happen if it started, stopped or changed
- What was expected in the past (retrospective expectation)

## 4. Expectation text span (Minimal Span Rule)

The expectation span is the smallest text segment that expresses a single coherent expectation while preserving the information required for interpretation. The complete post may be used to resolve treatment references and other contextual information.

The selected span must preserve the expectation's meaning by retaining all information needed for its interpretation. The necessary information may include:

- Expression of expectation (e.g., hope, belief or doubt)
- Treatment reference (when needed for clarity)
- Expected outcome (explicit or implicit)
- Modifiers including negation or uncertainty markers (e.g., "not" and "might")

The annotators must not extract fragments that fail to express a coherent expectation when interpreted with the complete post.

| Annotate | Do NOT annotate |
| --- | --- |
| "this will reduce my pain" | Full paragraphs |
| "I don't think this will work" | Unrelated context |
| "hopefully this helps" | Partial fragments that lose meaning (e.g., "reduce pain") |
|  | Extremely short fragments without meaning ("will work", "helps") |

Expectation spans should follow the Minimal Span Rule. Explanatory or justificatory clauses (e.g., introduced by *because*, *since*, or similar discourse markers) should be excluded whenever the expectation remains fully interpretable without them. Such clauses provide context or motivation for the expectation but do not themselves express an expectation about a treatment outcome.

| Example | Extract |
| --- | --- |
| "I'm really hoping this works because I've tried so many things that didn't seem to make a difference." | "I'm really hoping this works." |

## 5. Implicit vs explicit expectations

- **Explicit expressions:** the outcome is directly stated (e.g., "This will reduce my anxiety.")
- **Implicit expressions:** the outcome is not directly stated but can be inferred from the stance or context (e.g., "Hopefully this helps", "I'm optimistic about this")

Annotate implicit expectations only when both of the following conditions are met:

- A treatment is present.
- An outcome can be reasonably inferred.

Only annotate generic expressions such as "we'll see" or "We'll see how this goes" when they are clearly linked to a treatment context and imply an expectation about an outcome.

See Section 6 for additional guidance on determining whether an expectation is sufficiently linked to a treatment.

## 6. Treatment context rule

An expectation must be linked to a treatment. The treatment may be mentioned in the same sentence or inferred from the surrounding context.

| Annotate | Do NOT annotate |
| --- | --- |
| "Started Zoloft today. We'll see what happens" | "We'll see what happens" |
| "I'm optimistic about this therapy" | "Hopefully things improve" |

## 7. Multiple expectations

A sentence may contain more than one independent expectation. In such cases, extract and annotate each expectation separately.

Examples:

| Example | Two expectations |
| --- | --- |
| "I'll need it forever or be worse if I stop taking it" | 1. "I'll need it forever"<br>2. "be worse if I stop taking it" |

## 8. Schema dimensions

| Dimension | Definition | Labels |
| --- | --- | --- |
| Outcome type | The anticipated result of a treatment. | positive / negative / neutral |
| Degree of certainty | The strength of confidence expressed in the expectation. | low / medium / high |
| Temporal orientation | Whether the expectation refers to a future or past outcome. | prospective / retrospective |
| Source of belief | The origin of the expectation. | professional / personal / self-efficacy / social / media / not specified |

### Outcome type labels

| Labels | Definition | Example |
| --- | --- | --- |
| positive | The patient expects improvement or benefit. | "I hope this medication will reduce my pain" |
| negative | The patient expects that the treatment will fail to provide benefit or may worsen the condition. | "I think this probably won't work." |
| neutral | The expectation does not clearly indicate improvement or worsening or expresses a non-directional expectation. | "This might help or might not help my anxiety" |

Decision rules:

- If the statement expresses an expectation but does not indicate a positive or negative anticipated outcome, annotate it as neutral.
- Expressions such as "we'll see", "let's see", or "not sure" should only be annotated when they express an expectation according to the Treatment Context Rule (Section 6).
- Expressions such as "I hope...", "Hopefully...", and "I'm optimistic..." express an expectation of improvement and should be annotated as positive outcome. Their certainty should be assigned according to the linguistic cues present (see Degree of Certainty).
- Expressions such as "I don't think..." or "I think it won't..." express a directional expectation of insufficient benefit or failure and should therefore be annotated as negative outcome.
- Expressions such as "I'm not sure..." are generally annotated as neutral outcome when they express uncertainty about whether the treatment will be effective. However, when the uncertainty concerns an explicitly negative proposition (e.g., "I'm not sure it'll be enough", "I'm not sure this will be sufficient") the outcome should be annotated as negative, while the certainty reflects the speaker's uncertainty.
- Expressions expressing hope that a treatment will avoid worsening or adverse effects (e.g., "I hope it won't make things worse", "Hopefully it doesn't cause side effects") should be annotated as positive outcome, because the expected treatment outcome is beneficial (i.e., the absence of harm or worsening).

### Degree of certainty labels

| Labels | Definition | Example |
| --- | --- | --- |
| low | The speaker is explicitly unsure whether the expected outcome will happen. | "I'm not sure if the higher dose will reduce my pain" |
| medium | Some confidence but hedged. | "This new treatment might work" |
| high | The speaker presents the anticipated outcome with explicit and strong confidence. | "I'm certain this medication will prevent another flare up" |

Decision rules:

- Use linguistic cues (e.g., *maybe*, *probably*, *definitely*).
- When the text contains no certainty marker, use the medium label. Choose another label only when the surrounding context clearly support it.
- Explicit expressions of doubt or uncertainty are labelled as low certainty (e.g., "not sure", "I doubt").
- Do not over interpret subtle differences, instead base each label on clear linguistic cues and apply the same criteria throughout.
- "Probably", which expresses moderate confidence instead of strong certainty, is labelled as medium.
- Expressions such as "Hopefully...", or "I really hope..." indicate a positive anticipated outcome. On their own, however, these expressions do not justify a high-certainty label.
- The modifier "really" strengthens the speaker's desire rather than their confidence. Unless explicit certainty markers such as "definitely", "certain", or "I know" are present, these expressions should generally be annotated as medium certainty.

| Example | Label |
| --- | --- |
| "I'm not sure", "I doubt" | low |
| "maybe", "might", "probably" | medium |
| no marker | medium |
| "definitely", "for sure" | high |

More Examples:

| More Examples | Outcome Label | Certainty Label |
| --- | --- | --- |
| "I hope it helps" | Positive | Medium |
| "Hopefully this works" | Positive | Medium |
| "I'm optimistic this will work" | Positive | Medium |
| "This will definitely work" | Positive | High |
| "I'm certain it will help" | Positive | High |
| "I'm not sure it'll work" | Neutral | Low |
| "I'm not sure it'll be enough" | Negative | Low |
| "We'll see how it goes" | Neutral | Low |
| "It might work" | Neutral | Medium |
| "It might not work" | Neutral | Medium |
| "I don't think it'll work" | Negative | Medium |
| "I think it won't work" | Negative | Medium |
| "I'm convinced it won't work" | Negative | High |

### Temporal orientation labels

| Labels | Definition | Example |
| --- | --- | --- |
| prospective | Refers to an anticipated future outcome. | "I hope this treatment works." |
| retrospective | Reflects on a past expected outcome. | "I thought this would help but it didn't"<br>"I was disappointed because I had expected it to work"<br>"I expected better results" |

Decision rules:

- If the statement reflects on a failed expectation, label as retrospective.
- Retrospective expectations refer to past expected outcomes or violated expectations.
  - Do NOT annotate: pure facts ("It didn't work") or statements with no expectations ("I took it for 2 weeks").

### Source of belief labels

| Labels | Definition | Example |
| --- | --- | --- |
| professional | Based on advice or information from healthcare professionals. | "My doctor said this should help, so I expect it will work." |
| personal | Based on personal prior experience. | "Last time this worked for me." |
| self-efficacy | Based on confidence in one's own behaviour or ability to influence outcomes. | "If I stick to it, I think it will help." |
| social | Based on the experiences, opinions, beliefs, or norms of friends, family members, communities, or other social groups. | "My friend said this therapy helped her a lot" |
| media | The expectation is based on online content, articles, reviews or forums. | "I saw on a forum that this medication has helped people, so now I'm sure it will help me" |
| not specified | The source of belief is not clearly stated and it cannot be clearly implied. | "I hope this will finally help" |

Decision rules:

- Assign not specified when the text neither states nor clearly implies a source of belief.
- Do not infer a source from weak or ambiguous contextual evidence.
- The source of belief refers to where the expectation originates from. If the speaker adopts or expresses a belief based on an external source (e.g., doctor, friend, media), it should be annotated accordingly.
- Personal refers to past personal experience ("this worked for me before")
- Self-efficacy refers to belief in one's own actions influencing the outcome ("if I stick to it, it will help")

## 9. Ambiguous expectation cases

### Goal-directed statements

Goal-directed statements describe actions or intentions and are only annotated if they clearly imply an expected treatment outcome.

| Annotate | Do NOT annotate |
| --- | --- |
| "I'm trying therapy because I think it will help me sleep better" | "I'm trying to get back to a normal rhythm with therapy" |
|  | "I'm trying to sleep earlier" |

### Adopted beliefs

The speaker presents a belief about a treatment outcome that is used in reasoning or decision-making, regardless of whether it originates from personal or external sources. Annotate adopted beliefs only when the speaker expresses or relies on the belief as part of their own reasoning or expectation.

| Annotate | Do NOT annotate |
| --- | --- |
| Beliefs from:<br>- Personal Experience<br>- Doctors / Clinicians<br>- Friends Or Family<br>- Online Sources, Articles, Forums ("I Read That...") | - "My doctor said this works" (without indicating belief or expectation)<br>- Neutral reporting with no relevance to expectation<br>- Abstract fears not linked to treatment belief |

### Treatment outcome vs functional / quality-of-life outcomes

This section clarifies the application of the Outcome Scope Rule (Section 2.1) in cases where it may be unclear whether a functional or quality-of-life statement constitutes a treatment outcome.

| Annotate | Do NOT annotate |
| --- | --- |
| "I hope I can work again without panic attacks" -> work again without panic attacks | "go back to work" (if not explicitly linked to a health condition) |
| "so I can sleep better" -> sleep better | "be more productive in life" |
| "leave the house without anxiety" -> leave the house without anxiety | "start going out more" (if unrelated to health condition) |
| "function normally at school again" -> function normally at school |  |

### Fear / worry statements

Expressions of worry, fear, or concern (e.g., "I'm worried about X", "I'm scared of X") are not annotated as expectations unless they also include an explicit or implicit prediction that the outcome will occur. Fear or worry alone is not sufficient; the statement must imply a predicted outcome.

| Annotate | Do NOT annotate |
| --- | --- |
| "I'm worried this medication will cause weight gain" | "I'm worried about side effects" |
| "I think this medication will cause fatigue" | "I'm worried about fatigue and weight gain" |

### Preference statements

Preferences are NOT expectations. Preferences describe desired properties of a treatment, not beliefs about what a treatment will do.

| Annotate | Do NOT annotate |
| --- | --- |
| "I think this medication won't cause anxiety" | "I need something that doesn't cause anxiety" |
| "I think this won't affect histamine" | "Looking for something that won't affect histamine" |

### Hypothetical statements

Do NOT annotate causal speculation unless it clearly expresses a treatment outcome belief. Annotate hypothetical statements only when they reflect the speaker's own belief about a treatment outcome.

| Annotate | Do NOT annotate |
| --- | --- |
| "I think stopping it will make my reflux worse" | "getting off it would cause worse reflux" (if reported or external belief) |
| "I'm afraid reducing the dose will worsen symptoms" | "I read that stopping causes rebound acid" (unless adopted as belief) |

### Hope about avoiding adverse outcomes

See the Outcome Type decision rules (Section 8). Expressions such as "I hope it won't make things worse" are annotated as positive outcome because they express an expected beneficial treatment outcome.

### Non-expectation cases

Do NOT annotate:

- Symptoms ("I feel anxious")
- Factual statements ("This medication is used for...")
- Questions without belief ("Does this work?")
- Treatment actions without expectation ("I started therapy")
- General life statements not tied to treatment outcomes
- Actual outcomes without an expressed expectation:
  - Statements reporting observed or completed treatment outcomes without expressing a prior or future expectation should not be annotated.
  - Annotate: "I expected it to help, but it didn't."
  - Do NOT annotate: "It didn't help me."
- Current observations rather than expectations:
  - Statements about current treatment effects, such as "I'm not sure it's helping", fall outside the definition of an expectation. They are included only when they also convey a belief about a future treatment outcome.
  - Annotate: "I'm not sure it will help."
  - Do NOT annotate: "I'm not sure it's helping."
- Posts discussing treatment history, symptoms, or frustration with medication (unless a belief about treatment outcomes is explicitly or implicitly expressed)
- General fears or causation speculation without treatment outcome link ("I might have damaged my throat")
- Requirement statements without prediction ("I need something that doesn't cause anxiety")
