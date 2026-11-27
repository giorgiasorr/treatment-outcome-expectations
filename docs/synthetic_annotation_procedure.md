# Synthetic Evaluation Set Annotation Procedure

This procedure should be used together with the Annotation Guidelines for Treatment Outcome Expectations, which define the annotation schema, decision rules, and ambiguous cases.

The manually annotated synthetic evaluation set was created by manually validating the automatically extracted expectation spans from the original held-out partition and independently annotating each validated expectation instance after removing the original LLM-generated labels to prevent annotation bias.

## 1. Dataset Structure

The manually annotated synthetic evaluation data are provided in a structured XLSX file. Each row corresponds to one automatically extracted expectation instance from a Reddit post.

- `annotation_id`: Unique identifier for each expectation instance.
- `post_id`: Identifier for the Reddit post. Multiple rows may share the same `post_id` when a post contains more than one expectation instance.
- `subreddit`: Name of the source subreddit.
- `strategy`: Prompting strategy used to generate the automatic extraction.
- `post_text`: Full original Reddit post used as contextual information.
- `expectation_text`: Automatically extracted text span expressing an expectation instance.
- `dataset_type`: Indicates the dataset split (e.g., training, validation, or test).
- `is_expectation`: Indicates whether the extracted span is a valid treatment outcome expectation.
- `outcome_type`: positive / negative / neutral
- `certainty`: low / medium / high
- `temporal`: prospective / retrospective
- `source`: professional / personal / self-efficacy / social / media / not_specified
- `status`: Validation status assigned during manual review.
- `annotation_action`: Action performed during validation.
- `annotator_notes`: Free-text field for documenting uncertainties, difficult cases, or comments regarding extraction or label assignment.

Label definitions and decision rules are provided in the accompanying annotation guidelines.

## 2. Workflow

The synthetic validation process consists of two stages.

### Stage 1: Validation of expectation extraction

Automatically extracted expectation instances are manually reviewed to determine whether the extraction is correct.

For each extracted instance, the annotator:

- Reads the complete Reddit post for context.
- Verifies that the extracted span expresses a valid treatment outcome expectation.
- Confirms correct extractions.
- Modifies incorrectly extracted spans when necessary.
- Removes extracted spans that do not express expectations.
- Adds expectation instances that were missed during automatic extraction.

The output of this stage is a corrected set of expectation instances for each Reddit post.

### Stage 2: Manual annotation

After validating the extraction, the annotator independently assigns annotation labels to each validated expectation instance according to the accompanying annotation guidelines.

Each instance receives one label for:

- Outcome type
- Degree of certainty
- Temporal orientation
- Source of belief

The manually assigned labels, together with the corrected expectation spans, form the final manually annotated synthetic evaluation set.

## 3. Expectation Extraction Validation Procedure

1. Read the complete Reddit post before reviewing the extracted expectation.
2. Determine whether the extracted span expresses a valid treatment outcome expectation according to the annotation guidelines.
3. Confirm correctly extracted expectation spans.
4. Modify spans that are incomplete, overly broad, or incorrectly bounded.
5. Remove extracted spans that do not express treatment outcome expectations.
6. Add expectation instances that were missed during automatic extraction.
7. Record the appropriate validation status and annotation action.
8. Document uncertain or ambiguous cases in `annotator_notes`.

**Note:** During validation, correctly extracted expectation spans were generally preserved, even when they contained multiple expectation statements. Spans were modified only when necessary to correct extraction errors (e.g., incorrect span boundaries, missed expectations, or non-expectation extractions). Consequently, the validation process focused on correcting the automatically generated extraction rather than reconstructing the extraction independently from the original Reddit posts.

## 4. Validation Status and Actions

The following validation statuses and corresponding actions should be used during manual validation.

| Situation | Status | Annotation Action |
| --- | --- | --- |
| Correct extraction | `confirmed` | `keep` |
| Same expectation, incorrect span boundaries | `wrong_span` | `modify` |
| Extracted text is not an expectation | `not_an_expectation` | `remove` |
| Automatically missed expectation | `missing_expectation` | `add_new` |
| Guideline unclear or uncertain case | `ambiguous` | `keep` or `modify`, depending on the final annotation decision |

## 5. Label Annotation Procedure

1. Independently review each validated expectation instance.
2. Read both the full Reddit post and the validated `expectation_text`.
3. Assign one label for each annotation dimension:
   - Outcome type
   - Degree of certainty
   - Temporal orientation
   - Source of belief
4. Use the accompanying annotation guidelines to determine the appropriate labels.
5. Document uncertain or ambiguous cases in `annotator_notes`.
6. Record recurring annotation issues in a decision log for later discussion and possible refinement of the annotation guidelines.

## 6. Final Manually Annotated Synthetic Evaluation Set

Following manual validation and annotation, the dataset contains:

- Corrected expectation spans.
- Newly added expectation instances.
- Removal of automatically extracted non-expectation spans.
- Annotation labels assigned according to the accompanying annotation guidelines.
- Documentation of validation decisions through the `status`, `annotation_action`, and `annotator_notes` fields.

The resulting dataset provides the reference annotations for (1) assessing the quality of the original LLM-generated annotations and (2) evaluating the performance of the downstream classification models.

The completed manually annotated dataset was saved as a separate evaluation set, preserving the original label-blind annotation template for reproducibility.

## 7. Validation Decision Log

During the validation process, a separate manual error analysis spreadsheet was maintained to document extraction errors, recurring issues, and annotation decisions observed during the review of the automatically generated expectation instances. This log was used to support consistent validation decisions, identify systematic extraction errors, and facilitate later analysis of model performance.

The error analysis log file contained the following fields:

- `annotation_id`: Identifier of the corresponding expectation instance.
- `post_id`: Identifier of the Reddit post.
- `strategy`: Prompting strategy that generated the automatic extraction.
- `LLM_span`: The original expectation span produced by the LLM.
- `Human_observation`: Description of the issue identified during manual validation.
- `error_type`: Category of the observed extraction or annotation error.
- `notes`: Additional comments or observations recorded during validation.

This error analysis file served as an internal quality assurance resource and was not part of the final manually annotated synthetic evaluation set.
