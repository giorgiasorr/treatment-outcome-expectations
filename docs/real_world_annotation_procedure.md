# Real-World Annotation Procedure

This procedure should be used together with the "Annotation Guidelines for Treatment Outcome Expectations," which defines the annotation schema, decision rules, and ambiguous cases.

## 1. Annotation Dataset Structure

The annotation data is stored in a structured XLSX file. Each row corresponds to one expectation instance extracted from a Reddit post. The columns capture both the raw text and the annotation labels derived from the expectation schema.

- `id`: Unique identifier for each expectation instance. Each row has a unique id.
- `post_id`: Identifier for the Reddit post. Multiple rows may share the same `post_id` when a post contains more than one expectation instance.
- `post_text`: The full original Reddit post text as collected from the source dataset.
- `expectation_text`: The extracted text span expressing a single expectation instance within the post.
- `outcome_type`: The type of expected outcome expressed. Possible labels are:
  - `positive` = expected improvement or benefit.
  - `negative` = expected failure to provide benefit or possible worsening.
  - `neutral` = non-evaluative or unclear direction.
- `certainty`: Degree of confidence in the expectation. Possible labels are:
  - `low` = explicit uncertainty or doubt.
  - `medium` = moderate or hedged confidence (default if unclear).
  - `high` = strong certainty or conviction.
- `temporal`: Temporal orientation of the expectation. Possible labels are:
  - `prospective` = refers to a future expected outcome.
  - `retrospective` = reflects on a past expected outcome (including unmet or violated expectations).
- `source`: Source of belief behind the expectation. Possible labels are:
  - `professional` = medical advice or healthcare provider.
  - `personal` = prior personal experience.
  - `self-efficacy` = belief in own ability to influence outcome.
  - `social` = friends, family, or others’ experiences.
  - `media` = online sources, articles, reviews.
  - `not_specified` = no clear source is identifiable.
- `annotator_notes`: Free-text field for uncertainties, edge cases, or comments about difficult annotations. Annotators should use this field whenever they are unsure about label assignment or span selection.

## 2. Annotation Workflow

The annotation process is divided into two stages to ensure consistency and reduce annotator workload:

### Stage 1: Data preparation (span extraction and dataset curation)

Expectation instances are identified and extracted during the dataset preparation stage. This stage also includes filtering Reddit posts to retain only those containing treatment-related expectations.

Each expectation instance is extracted as a minimal, self-contained text span according to the expectation instance definition and extraction rules defined in Section 3.

The output of this stage is a structured dataset containing pre-extracted expectation spans ready for annotation.

### Stage 2: Label annotation

Annotators are provided with pre-extracted expectation instances and assign labels for each schema dimension:

- Outcome type
- Degree of certainty
- Temporal orientation
- Source of belief

Annotators do not extract or modify spans. Their task focuses exclusively on labelling the provided instances.

This separation of tasks improves annotation consistency and reduces cognitive load during labelling.

## 3. Expectation Instance Extraction Procedure

This section describes the expectation extraction process used to prepare the annotation dataset. Label annotators are provided with pre-extracted expectation instances and do not perform these extraction steps.

1. Identify spans that express an explicit or implicit expectation linked to a treatment outcome.
2. Extract the minimal span necessary to preserve the full meaning of the expectation.
3. Ensure that the extracted span is as self-contained and interpretable as possible, while using the full post as context where necessary.
4. Include surrounding words only when necessary for meaning (e.g., negation, uncertainty, or reference).
5. Split multiple expectations into separate instances.
6. Exclude general descriptions, medical history, or factual statements without an expectation component.
7. For implicit expectations, ensure that both a treatment and an inferred outcome are clearly present in context.

## 4. Label Annotation Procedure

1. Independently annotate each expectation instance in the annotation file.
2. Read the Reddit post and the pre-extracted `expectation_text` carefully.
3. Annotate only the provided expectation spans. Do not add, remove, split, merge, or rewrite expectation instances during the label-annotation stage.
4. For each expectation instance, assign one label per dimension (outcome type, certainty, temporal orientation, source of belief).
5. Use `annotator_notes` to flag ambiguous or unclear cases.
6. In cases of uncertainty or disagreement, document the issue in `annotator_notes` and mark the instance for adjudication. Disagreements should be resolved through consensus discussion, without overwriting the original independent annotations before agreement analysis is completed.
7. Document recurring issues separately (e.g., Word file) in a decision log for later discussion and possible guideline refinement.
