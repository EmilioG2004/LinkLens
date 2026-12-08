# LinkLens Architecture

## System view

LinkLens separates safe offline data preparation, model-specific learning, evaluation,
artifact persistence, and presentation. The Streamlit UI never trains models or duplicates
preprocessing logic.

```mermaid
flowchart LR
    UCI[UCI archive] --> DM[Dataset manager]
    DM --> CLEAN[Cleaning and label mapping]
    CLEAN --> SPLIT[Domain-grouped splitter]
    SPLIT --> TRAIN[Train partition]
    SPLIT --> VAL[Validation partition]
    SPLIT --> TEST[Held-out test partition]
    TRAIN --> PRE[Train-fitted tokenizer / scaler / TF-IDF]
    PRE --> EXP[Experiment runner]
    VAL --> EXP
    EXP --> REPO[Model and result artifacts]
    TEST --> FINAL[Final evaluator]
    REPO --> FINAL
    FINAL --> RESULTS[Metrics, errors, and figures]
    REPO --> SERVICE[PredictionService facade]
    RESULTS --> UI[Streamlit dashboard]
    SERVICE --> UI
```

## Responsibilities

- `src.preprocessing`: schema detection, safe URL parsing, registrable-domain grouping,
  duplicate/conflict policy, group-disjoint splitting, lexical extraction, and character
  tokenization.
- `src.classifiers`: interchangeable sklearn adapters and PyTorch architectures.
- `src.training`: Dataset/DataLoader creation and a reusable neural training lifecycle.
- `src.evaluation`: phishing-positive metrics, latency measurement, and result structures.
- `src.experiments`: configuration-driven orchestration and artifact generation.
- `src.services`: persistence adapters and the prediction facade consumed by the UI.
- `src.ui` and `src.app`: presentation and user interaction only.

## Data flow and invariants

Raw source label `1` means legitimate and `0` means phishing. Cleaning maps phishing to
internal positive label `1`. The split occurs by offline-derived registrable-domain group;
pairwise group intersections must be empty. Every learned preprocessing object is fit only
on the training partition and serialized beside the model it serves. The final evaluator is
the only component that reads the held-out test labels after model selection.

## Object-oriented design and patterns

- **Strategy:** classifiers expose a common scoring/prediction contract, allowing the
  experiment runner and service to substitute majority, sklearn, CNN, and hybrid models.
- **Adapter:** sklearn probability estimators and PyTorch logit models are translated to a
  consistent phishing-score interface.
- **Factory:** configuration selects architectures without conditionals leaking into callers.
- **Facade:** `PredictionService` coordinates validation, preprocessing, scoring, latency,
  risk bands, and explanations behind a small UI-facing API.
- **Dependency injection:** the service receives predictor mappings and the trainer receives
  model/optimizer/configuration dependencies, enabling isolated tests.
- **Repository:** serialized estimators, tokenizers, scalers, neural state dictionaries, and
  manifests are loaded through persistence helpers rather than UI code.

Composition is preferred: the hybrid model owns a character encoder and a lexical branch;
it does not inherit behavior from either. Dataclasses hold configuration and result values,
while focused services own behavior.

```mermaid
classDiagram
    class Predictor {
      <<Protocol>>
      +predict_score(url) float
    }
    class SklearnAdapter
    class TorchAdapter
    class PredictionService {
      -predictors: Mapping
      +scan(url) PredictionResult
      +compare(url) list
    }
    class CharacterCNN
    class HybridClassifier
    class URLFeatureExtractor
    class CharacterTokenizer
    Predictor <|.. SklearnAdapter
    Predictor <|.. TorchAdapter
    PredictionService o-- Predictor
    TorchAdapter o-- CharacterTokenizer
    TorchAdapter o-- URLFeatureExtractor
    TorchAdapter o-- CharacterCNN
    TorchAdapter o-- HybridClassifier
```

## Tradeoffs

- Character truncation bounds memory and latency but can lose evidence at the end of very
  long URLs; length-stratified error analysis measures this limitation.
- Domain-grouped splitting is harder than random row splitting and may shift class balance,
  but provides a more credible test of unseen-domain generalization.
- Lexical logistic regression is interpretable and fast; character models can learn subtle
  sequences but need more compute and their raw sigmoid outputs are not automatically
  calibrated real-world probabilities.
- Offline public-suffix parsing prioritizes safety and reproducibility over live suffix-list
  freshness. The bundled snapshot and limitation are documented.

