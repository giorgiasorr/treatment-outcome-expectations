# From Synthetic to Real-World Data: Detecting Patient Expectations of Treatment Outcomes

Master's thesis, University of Stuttgart (2026) · [Read the thesis (PDF)](docs/thesis_GiorgiaSorrentino.pdf)

## Overview

Treatment-outcome expectations are expressions of belief, hope, or doubt about the effects of a health intervention. They can concern a future outcome or one the writer had previously expected. In online health discussions, including those on Reddit, people describe these expectations in their own words. Analysing what benefits and harms people anticipate, how certain they are, and what shapes their beliefs can help identify recurring concerns and information needs.

To study these patterns across many posts with classifiers, we need labelled examples. Suitable annotations of patient-authored text are limited and time-consuming to produce. This thesis defines how to identify and label treatment-outcome expectations and examines whether synthetic Reddit-style posts can provide useful training data. We evaluate the generated posts and their annotations, then test whether classifiers trained on them generalise to real-world health discussions.

## Research Questions

1. **RQ1.** How do different prompting strategies influence the quality and diversity of synthetic data representing patients’ expectations about treatment outcomes?
2. **RQ2.** To what extent do classifiers trained on synthetic data generalise to real-world health-related texts, and which expectation types are most challenging to detect?

## Contributions

- **Annotation schema and guidelines.** We operationalise treatment-outcome expectations through a four-dimensional schema and [annotation guidelines](docs/annotation_guidelines.md) for identifying valid expectations, selecting spans, and handling ambiguous cases.
- **Synthetic data and prompting study.** We construct a corpus of synthetic Reddit-style posts with structured annotations and compare three prompting strategies in terms of generation reliability, label coverage and distributions, linguistic variation, and annotation fidelity.
- **Two manually annotated evaluation sets.** The synthetic set provides a reference for assessing generated spans and labels and testing classifiers within the synthetic domain. The separately constructed real-world set is independently labelled by two annotators and adjudicated by consensus to support evaluation on naturally occurring text. Only aggregate results are released for the real-world set.
- **Synthetic-to-real classifier comparison.** We compare Logistic Regression and RoBERTa across the four dimensions and examine which expectation labels remain difficult on real-world data.

## Approach

1. **Define and pilot the annotation task.** We select the smallest coherent span that expresses one treatment-outcome expectation and keep the full post available as context. Each span receives one label for outcome type, degree of certainty, temporal orientation, and source of belief. We refine the guidelines in a 50-post pilot and exclude the pilot posts from the final real-world evaluation set.
2. **Construct the real-world evaluation set.** We shortlist candidate posts from existing Reddit-derived corpora using rule-based retrieval. The thesis author screens 450 non-pilot posts and extracts the expectation spans. The author and a second annotator independently label the same supplied spans. We measure [inter-annotator agreement](results/real_world_data_annotation/agreement_summary.csv) before resolving disagreements by consensus.
3. **Generate and review synthetic data.** We use Qwen2.5-7B-Instruct under zero-shot, few-shot, and controlled prompting. Controlled prompting specifies intended label combinations before generation. To construct the synthetic evaluation set, one annotator reviews the 152 held-out posts with the generated labels hidden, corrects or removes proposed spans, adds missed expectations, and assigns manual labels using the same guidelines.
4. **Train and evaluate the classifiers.** For each dimension, we fit a Logistic Regression classifier with TF-IDF features and fine-tune a RoBERTa classifier. Training and model selection use only automatically annotated synthetic data, partitioned at post level. The classifiers label a supplied span in its post context; they do not extract it. We evaluate the same trained classifiers on both manually annotated sets to compare in-domain performance with transfer to real-world text.

## Key Findings

**RQ1. Quality and diversity of the generated data.** Of the 1,002 requested generation positions, 998 pass the automatic checks. Manual review nevertheless identifies [69 missing expectations](results/synthetic_annotation/evaluation/extraction/extraction_summary.csv), and the generated and manual annotations agree on all four labels for [72 of 169 exact span matches (42.6%)](results/synthetic_annotation/evaluation/classification/exact_label_agreement.csv). Controlled prompting produces more even label distributions for [outcome type](results/synthetic_generation/strategy_comparison/outcome_by_strategy.png) and source of belief. The selected recurring openings are also less frequent. Zero-shot prompting obtains the highest strict span extraction F1, while few-shot prompting obtains the highest extraction precision. No strategy performs best on all measures.

**RQ2. Generalisation to real-world text.** Both architectures obtain lower macro-F1 on the real-world set than on the synthetic set for all four dimensions. The largest decrease occurs for source of belief. Neutral outcomes, low and high certainty, retrospective orientation, and several source of belief distinctions remain particularly challenging. The evaluation sets differ in textual origin, label distribution, and annotation provenance, so the comparison does not isolate any one cause of the decrease.

![Macro-F1 falls on real-world data for Logistic Regression and RoBERTa across all four dimensions, with the largest decrease for source of belief.](results/classification/figures/synthetic_to_real_macro_f1.png)

*Macro-F1 by expectation dimension on the manually annotated synthetic and adjudicated real-world evaluation sets (thesis, Table 25).*

[Logistic Regression results](results/classification/evaluation/logreg/generalisation/generalisation_table.csv) · [RoBERTa results](results/classification/evaluation/roberta/generalisation/generalisation_table.csv)

## Data Availability

| Resource | Posts | Expectation instances | Public release |
| --- | ---: | ---: | --- |
| Processed synthetic expectation dataset | 997 | 1,281 | [CSV](data/synthetic/processed/synthetic_expectations_v2.csv) |
| Manually annotated synthetic evaluation set | 149 | 243 | [CSV](data/processed/synthetic_test_gold.csv) |
| Adjudicated real-world evaluation set | 131 | 145 | Aggregate results only |

The [original held-out partition](data/processed/classification_splits/test.csv) contains automatic annotations. Manual review of those posts produces the separate synthetic evaluation set used to test the classifiers in the synthetic domain.

## Ethical Considerations

The real-world resource is constructed from existing Reddit-derived corpora. Removing direct identifiers does not make health-related posts fully anonymous, since distinctive passages can still be found through text search. We therefore do not release real-world post text, extracted spans, individual annotations, or original Reddit identifiers.

Synthetic posts are model-generated research artefacts, not authentic patient testimony. The resources and classifiers are intended for linguistic analysis, not for clinical decision-making or individual profiling. See [Data release and ethics](docs/data_release_and_ethics.md) for the rationale and safeguards.

## Project Structure

| Path | Contents |
| --- | --- |
| [`src/generation/`](src/generation/) | Prompts, configuration, and synthetic post generation |
| [`src/data/`](src/data/) | Data preparation, dataset construction, and analysis |
| [`src/classification/`](src/classification/) | Feature extraction, model training, and classifier evaluation |
| [`src/evaluation/`](src/evaluation/) | Assessment of prompting and annotation fidelity, and classifier reporting |
| [`data/`](data/) | Released synthetic data, split definitions, manual synthetic annotations, and generation metadata |
| [`results/`](results/) | Selected tables and figures |
| [`docs/`](docs/) | Thesis, [annotation guidelines](docs/annotation_guidelines.md), [synthetic annotation procedure](docs/synthetic_annotation_procedure.md), and [real-world annotation procedure](docs/real_world_annotation_procedure.md) |

To analyse the processed synthetic dataset, run the following from the repository root with `pandas` and `matplotlib` installed:

```bash
python -m src.data.analysis.analyze_processed_synthetic_dataset --output-dir local_outputs/synthetic_dataset
```

This command uses the released synthetic files and writes its outputs separately from the included results. The [requirements file](requirements.txt) lists dependencies for the wider project.

Re-running preprocessing or the prompting-strategy comparison for the original run requires the raw generation files. Re-running the real-world evaluation requires the withheld data.

## License

The source code is licensed under the [MIT License](LICENSE). This licence does not cover the thesis PDF or the datasets.

## Author

**Giorgia Sorrentino**

MSc in Computational Linguistics, University of Stuttgart