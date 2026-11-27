# Data Release and Ethical Considerations

This document summarises the data-release decisions and ethical considerations associated with this project. Further detail is provided in the *Ethical considerations* section of the thesis.

## Released Materials

This repository releases the code, prompts, configurations, aggregate statistics, and synthetic resources produced for the study. These materials support inspection and reproduction of the synthetic-data generation, processing, evaluation, and classification procedures without requiring access to the real-world text.

The synthetic resources should be treated as model-generated research artefacts rather than authentic patient testimony. Their language and label coverage depend on Qwen2.5-7B-Instruct, the prompting strategies, and the supplied annotation schema. The generated posts may contain stereotypes, implausible experiences, or medically inaccurate statements.

## Materials Not Released

The derived real-world resource is not released publicly. The public repository does not contain:

- the raw Reddit-derived corpora;
- the working real-world datasets;
- verbatim real-world posts or expectation spans;
- usernames or profile information;
- original Reddit identifiers;
- URLs or permalinks;
- timestamps or post titles.

Aggregate statistics derived from the real-world evaluation set may be reported because they do not reproduce the underlying posts or expectation spans.

## Data Provenance and Permitted Use

We constructed the real-world resource from existing Reddit-derived corpora rather than through direct data collection from Reddit. Posts from AskDocs and medical advice originate from the subreddit corpora distributed through ConvoKit. Posts from anxiety, bipolarreddit, depression, healthanxiety, mentalhealth, and ptsd come from the Reddit Mental Health Dataset.

The original collection procedures and access conditions are those established by the respective corpus creators, while the present study is responsible for source selection, filtering, span extraction, and annotation. The Reddit Mental Health Dataset is distributed under the Open Data Commons Public Domain Dedication and License 1.0, and its documentation states that reuse remains subject to Reddit API terms. The MIT License attached to ConvoKit applies to the software, and we do not interpret it as a separate license for the underlying user-authored Reddit text.

We discussed the source documentation and intended thesis use with the thesis supervisors before processing began. These conditions supported use of the corpora for the study, but they did not constitute sufficient permission to redistribute the resulting real-world resource publicly.

## Privacy and Data Handling

The annotation resources did not retain usernames, profile information, original Reddit identifiers, URLs, permalinks, timestamps, or post titles. The working datasets contained the post body, extracted expectation span, schema labels, and a thesis-generated post identifier. This identifier linked expectations originating from the same post and supported traceability across the processing stages, but it did not reproduce an original Reddit identifier. Subreddit and source-corpus information was retained for aggregate analysis.

Removing direct identifiers did not make the text fully anonymous. Health-related posts may contain distinctive experiences or combinations of details, and verbatim passages may remain discoverable through text search. The real-world resource is therefore described as de-identified while acknowledging residual search-based identifiability. We do not assume that publicly accessible content is free from privacy risk. For this reason, the thesis and repository use synthetic annotation examples and do not reproduce verbatim real-world posts or expectation spans.

During the study, the raw corpora and working datasets were stored on the thesis author’s password-protected personal computer and were not committed to a public repository. Access to the complete source and processing files was limited to the thesis author. Annotator 2 received only the workbook required for the independent annotation task.

## Consent, Ethical Review, and Annotation Safeguards

We did not contact Reddit users or seek their direct consent. The study relied on previously distributed secondary datasets and involved no interaction with the original post authors. We made no attempt to identify users, link accounts across resources, or infer conclusions about an individual user’s clinical status.

Following consultation with the thesis supervisors, a separate institutional ethics application was not required for this secondary-data study. Since health-related social media data may expose researchers and annotators to distressing or highly sensitive material, sensitive-content filtering was applied before manual screening. This reduced, but could not eliminate, possible exposure and also narrowed the range of health-related discourse represented in the final dataset. Annotator 1 reviewed the selected material before it was shared. Both annotators could organise the task according to their own schedules, pause the annotation process, and skip or flag material they found distressing.

## Intended Use and Limitations

The resources were developed to study linguistic expressions of treatment-outcome expectations. Their labels describe how expectations are expressed in text. They do not establish that an author genuinely held the inferred belief, received the reported treatment, or experienced the anticipated outcome. Classifier predictions should not be interpreted as assessments of a person’s diagnosis, treatment adherence, mental state, or clinical risk.

The datasets and resulting models are not intended for clinical decision-making, automated patient monitoring, individual profiling, or intervention without review by a qualified professional. The real-world resource reflects self-selected users from a limited set of Reddit communities and cannot be assumed to represent patients generally. Its composition is shaped by source availability, heuristic retrieval, manual screening, and sensitive-content filtering.

Qwen2.5 and RoBERTa were pretrained on corpora constructed outside this study and may encode harmful associations present in their training data. The study does not evaluate demographic representation or group-specific classifier performance. Balanced coverage of expectation labels should not be interpreted as evidence of social or demographic fairness, and we cannot determine whether classification errors are distributed unevenly across patient groups.

## Future Release of the Real-World Resource

No public release of the derived real-world resource is currently planned. If release is considered in the future, the authors of the posts will be contacted before publication, and the applicable licensing, platform, and privacy conditions will be reviewed again. Original Reddit identifiers will not be released.
