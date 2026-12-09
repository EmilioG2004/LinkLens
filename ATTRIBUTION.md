# Attribution

This document discloses generative-AI assistance, data/model provenance, external software, and work that still requires student authorship. It is required in addition to attribution comments in source files.

## Generative AI usage

OpenAI Codex was used in an agentic workflow on December 8, 2026 to help:

- interpret the master specification and course rubric;
- scaffold the repository and dependency configuration;
- implement data acquisition, URL parsing, feature extraction, tokenization, domain-grouped splitting, classifiers, PyTorch architectures, training/evaluation utilities, inference services, Streamlit pages, tests, and documentation;
- propose experiment controls, hyperparameter configurations, the 2×2 ablation, plots, error analysis, and artifact manifests;
- run commands, install dependencies, execute tests/linting, and diagnose integration issues; and
- draft explanations, study materials, video outlines, and rubric evidence mappings.

AI-generated or substantially AI-assisted Python modules include file-, class-, or function-level attribution docstrings. AI assistance is also disclosed at the project level here. The submitting student remains fully responsible for correctness, security, reproducibility, citation, and understanding; “the AI generated it” is not a defense for an error.

## Substantive AI-assisted debugging and rework

The initial greedy domain allocator passed a small synthetic test but produced an undesirable full-data class shift: training was 41.01% phishing while validation and test were each 46.50%. Codex diagnosed the effect of several large phishing-only hosting-domain groups, replaced the greedy allocator with a deterministic seeded proportional search, and added a regression test. The regenerated splits are 42.81%, 42.61%, and 42.33% phishing with zero domain overlap. The student should independently reproduce and explain this rework.

The experiment and application workstreams also reconciled an interface mismatch: the lexical model consumes a 20-feature matrix, TF-IDF/majority models consume URL strings, and neural predictors require the matching tokenizer plus an optional lexical scaler. Adapters and the model manifest isolate those differences behind a common prediction interface.

Visible browser verification found a launch-path defect that health checks alone had missed: `streamlit run src/app.py` initially failed to import the local `src` package when the first real browser session executed the script. The entry point now establishes the repository root before local imports, and the corrected app was rechecked across all four pages with five trained models.

In the review follow-up, Codex reproduced the benchmark formatting shortcut and the dashboard state bugs. It helped implement isolated experiment releases, shared scoring adapters, a CPU scoring benchmark, and a frozen-model external comparison. The student authorship section below records only work the student personally carried out.

For submission preparation, Codex helped implement and run the data-quality intervention study, verify exact source and result pointers, and populate evidence fields in a copy of the official self-assessment template.

## Dataset and research source

- **Dataset:** Arvind Prasad and Shalini Chandra, “PhiUSIIL Phishing URL (Website),” UCI Machine Learning Repository, dataset 967, donated 2024. Official page: <https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset>. Introductory paper DOI: <https://doi.org/10.1016/j.cose.2023.103545>.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0): <https://creativecommons.org/licenses/by/4.0/>.
- **Use:** only the raw URL and documented class label are used. Page-content, reputation-like, derived, and label-adjacent dataset features are excluded. Download code contacts the UCI archive only and never the listed URLs.
- **Independent evaluation:** Dalton et al., [PhreshPhish](https://arxiv.org/abs/2507.10854). The [dataset card](https://huggingface.co/datasets/phreshphish/phreshphish) lists CC BY 4.0. The external comparison uses a pinned test export and projects URL, label, and collection date columns. Models see URL strings only.

## Models

LinkLens does not use pretrained model weights. The majority baseline, scikit-learn logistic regressions, character CNN, and hybrid network are fit for this project. PyTorch parameters begin from library initialization and are learned from the training partition.

## External libraries

The packages are declared in `requirements.txt`. Upstream distributions remain authoritative for license terms.

| Library | Role | Upstream license/source |
|---|---|---|
| Python | Runtime/standard library | PSF License, <https://www.python.org/psf-landing/> |
| PyTorch | Neural architectures/training | BSD-style, <https://github.com/pytorch/pytorch> |
| scikit-learn | Logistic regression, TF-IDF, scaling, metrics | BSD-3-Clause, <https://github.com/scikit-learn/scikit-learn> |
| pandas | Tabular data/results | BSD-3-Clause, <https://github.com/pandas-dev/pandas> |
| NumPy | Numerical arrays | BSD-3-Clause, <https://github.com/numpy/numpy> |
| Streamlit | Dashboard | Apache-2.0, <https://github.com/streamlit/streamlit> |
| Matplotlib | Static figures | PSF-based, <https://github.com/matplotlib/matplotlib> |
| Seaborn | Visualization dependency | BSD-3-Clause, <https://github.com/mwaskom/seaborn> |
| tldextract | Offline public-suffix parsing | BSD-3-Clause, <https://github.com/john-kurkowski/tldextract> |
| joblib | Artifact persistence | BSD-3-Clause, <https://github.com/joblib/joblib> |
| Apache Arrow / PyArrow | Column-projected benchmark reads and Streamlit tables | Apache-2.0, <https://github.com/apache/arrow> |
| fsspec with HTTP support | Optional range access for external benchmark shards | BSD-3-Clause, <https://github.com/fsspec/filesystem_spec> |
| pytest / pytest-cov | Tests/coverage | MIT, <https://github.com/pytest-dev/pytest> |
| Ruff | Lint/format | MIT, <https://github.com/astral-sh/ruff> |

No external API, paid service, secret, reputation service, DNS lookup, or webpage retriever is part of inference.

## External documentation consulted

Implementation used public documentation for Python URL parsing, PyTorch modules/optimizers/data loaders, scikit-learn preprocessing/classification/metrics, Streamlit caching/widgets, tldextract offline configuration, pandas CSV handling, and the UCI dataset page. Add any additional paper, blog, snippet, or documentation the student personally consults.

## Student modifications, debugging, testing, and validation

**The student must complete this section in first person before submission. Do not delete this prompt.** Include files or algorithms personally changed; bugs reproduced or fixed; commands/experiments personally run; outputs checked; validation-driven tradeoffs selected; app flows exercised; and concepts understood well enough to explain unaided.

Suggested structure:

> I reviewed/modified …
>
> I reproduced and fixed …
>
> I ran … on … hardware and verified …
>
> I rejected/changed the AI suggestion … because …
> I can explain …

## Responsibility statement

Before submitting, confirm that every reported metric came from committed code, every rubric checkbox has cited evidence, all AI-assisted code is understood, both videos match the repository, and no course handout or secret was published unnecessarily.

