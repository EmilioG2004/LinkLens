# Architecture

## Purpose and boundaries

LinkLens is a local, offline URL-string classification system. Its central engineering rule is that acquiring the public dataset is the only network operation: preprocessing and inference never resolve a hostname, query reputation services, or retrieve page content. The code separates data preparation, learned models, experiment orchestration, artifact loading, application services, and presentation so a UI change cannot silently alter training logic.

## System view

```mermaid
flowchart LR
    UCI[Official UCI ZIP] -->|download + SHA-256| RAW[Raw CSV]
    RAW --> CLEAN[DatasetManager cleaning]
    CLEAN --> SPLIT[DatasetSplitter by registrable domain]
    SPLIT --> TR[Train]
    SPLIT --> VA[Validation]
    SPLIT --> TE[Test]
    TR --> PRE[Train-fitted tokenizer / scaler / TF-IDF]
    PRE --> EXP[ExperimentRunner]
    VA --> EXP
    EXP -->|freeze configuration + threshold| FINAL[Final evaluator]
    TE --> FINAL
    FINAL --> RESULTS[JSON / CSV / figures]
    EXP --> MODELS[Predictors / checkpoints / manifest]
    MODELS --> REPO[ModelRepository]
    REPO --> SERVICE[PredictionService facade]
    RESULTS --> UI[Streamlit performance pages]
    SERVICE --> UI
```

## Repository components

| Component | Responsibility | Important types/files |
|---|---|---|
| Safe acquisition | Download only the official archive, reject ZIP traversal, record provenance/checksum | `data/download_dataset.py` |
| Data preparation | Schema discovery, label inversion, quality audit, grouped split, persisted evidence | `DatasetManager`, `CleaningReport`, `DatasetSplitter` in `src/preprocessing/` |
| URL-only preprocessing | Local parsing, offline suffix extraction, 20 lexical features, train-fitted character IDs | `parse_url`, `URLFeatureExtractor`, `CharacterTokenizer` |
| Traditional strategies | Majority, standardized lexical logistic regression, character TF-IDF logistic regression | `src/classifiers/traditional.py` |
| Neural architectures | Configurable CNN/mean-pool character encoder, character-only head, fused lexical branch | `CharacterEncoder`, `CharacterCNN`, `HybridClassifier` |
| Training | Typed datasets/loaders, AdamW loop, BCE loss, scheduler, clipping, early stopping, checkpoint restoration | `URLDataset`, `create_data_loader`, `ModelTrainer` |
| Evaluation | Phishing-positive metrics, curves, threshold selection, synchronized latency | `ModelEvaluator`, `compute_binary_metrics`, `select_f1_threshold` |
| Experiments | Shared membership, baselines, tuning, 2×2 ablation, final test, plots, error analysis, manifest | `ExperimentConfig`, `ExperimentRunner`, `src/experiments/` |
| Persistence/adaptation | Reconstruct artifacts and adapt URL strings to each model’s required input | `ModelRepository`, `TraditionalURLPredictor`, `NeuralURLPredictor` |
| Application service | Validate input, derive risk bands/indicators, compare models, occlusion, batch orchestration | `PredictionService`, `BatchProcessor`, immutable result dataclasses |
| Presentation | Four Streamlit pages that contain no training code and never invent missing evidence | `src/app.py`, `src/ui/pages.py`, `ResultCatalog` |

## Critical data invariants

1. UCI source label `1` means legitimate and `0` means phishing. Cleaning intentionally computes `internal_label = 1 - source_label`, so phishing is always positive class `1` downstream.
2. Exact duplicates are removed; every URL in a conflicting-label group would be removed as ambiguous.
3. `tldextract.TLDExtract(suffix_list_urls=())` prevents a live suffix-list request. IP literals form their own domain groups.
4. A registrable domain belongs to exactly one partition. The persisted summary records zero overlap.
5. Tokenizers, scalers, TF-IDF vocabulary, logistic regressions, and neural weights are fit from training data. Validation chooses thresholds/configurations. Test outcomes do not influence those choices.
6. The UI uses the same `URLFeatureExtractor`, tokenizer, scaler, and artifact adapters as experiments; it does not reimplement features.
7. Model outputs are scores. They are not described as calibrated real-world probabilities or proof of malicious intent.

## Object model and design patterns

```mermaid
classDiagram
    class ClassifierProtocol {
      <<Protocol>>
      +fit(inputs, labels)
      +predict_scores(inputs)
      +save(path)
    }
    class PredictorProtocol {
      <<Protocol>>
      +predict_score(url) float
    }
    class MajorityClassifier
    class LexicalLogisticClassifier
    class TfidfClassifier
    class TraditionalURLPredictor
    class NeuralURLPredictor
    class CharacterCNN
    class HybridClassifier
    class PredictionService
    class ModelRepository
    ClassifierProtocol <|.. MajorityClassifier
    ClassifierProtocol <|.. LexicalLogisticClassifier
    ClassifierProtocol <|.. TfidfClassifier
    PredictorProtocol <|.. TraditionalURLPredictor
    PredictorProtocol <|.. NeuralURLPredictor
    PredictionService o-- PredictorProtocol
    ModelRepository --> PredictorProtocol : loads/adapts
    NeuralURLPredictor o-- CharacterCNN
    NeuralURLPredictor o-- HybridClassifier
```

- **Strategy:** `ClassifierProtocol` and `PredictorProtocol` let training/evaluation/services substitute concrete models without branching on every caller.
- **Factory:** `ModelFactory.create` reconstructs a neural or traditional model from a type and configuration; checkpoint restoration does not hard-code constructors in UI code.
- **Adapter:** traditional classifiers require different inputs (URLs versus a 20-column matrix), while neural models require tensors and preprocessing artifacts. Service/experiment adapters expose a uniform `predict_score(url)` method.
- **Facade:** `PredictionService` presents `scan`, `compare`, and `character_occlusion`; the UI does not coordinate validation, timing, thresholding, explanations, or exception translation itself.
- **Dependency injection:** predictors, feature providers, validators, optimizer/loss overrides, and artifact loaders are constructor arguments. Tests inject simple fakes instead of requiring full models.
- **Repository:** `ModelRepository` resolves a trusted project-relative manifest, rejects unsafe paths/unknown formats, loads artifacts, and returns a `LoadedModelSet` plus warnings.
- **Composition over inheritance:** `HybridClassifier` owns a character encoder, optional lexical encoder, and prediction head. It does not inherit one branch from another model.
- **Dataclass value objects:** configurations, metrics, predictions, comparisons, batch rows, and training results make contracts explicit and reduce mutable global state.

These patterns solve real interoperability and testability problems; they are not added solely to name patterns in a report.

## Neural data flow and tensor shapes

For batch size `B`, maximum URL length `L=200`, embedding width `D`, filters per kernel `F`, and 20 lexical features:

```text
character IDs [B, L]
  -> embedding [B, L, D]
  -> transpose [B, D, L]
  -> Conv1d(k=3,5,7) + ReLU [B, F, L-k+1]
  -> global max per kernel [B, F]
  -> concatenate + LayerNorm [B, 3F]

standardized lexical features [B, 20]
  -> LayerNorm + Linear + ReLU + Dropout [B, lexical_hidden_dim]

concatenate [B, 3F + lexical_hidden_dim]
  -> Linear + ReLU + LayerNorm + Dropout
  -> one logit [B]
```

The full configuration uses `D=48`, `F=96`, a 64-wide lexical branch, and a 192-wide fusion layer: the character vector is 288 wide and the fused vector is 352 wide. The order-insensitive ablation replaces the convolutions with masked mean pooling, producing `[B, D]`.

## Artifact contract

`models/checkpoints/manifest.json` identifies the validation-selected recommended model and each trusted artifact. Saved predictors encapsulate their fitted preprocessing so the UI cannot accidentally fit anything from user input. `results/` contains measured tables/figures; `ResultCatalog` confines paths below that directory and treats missing files as unavailable rather than fabricating values.

## Security and production considerations

- URL validation is local and bounded; non-HTTP schemes, malformed hosts, whitespace, and oversized values are rejected.
- Batch uploads are limited to 2 MB and 10,000 rows. Exports prefix formula-like cells to reduce spreadsheet injection.
- Streamlit caches loaded model resources, not submitted URLs.
- Logging and errors avoid recording raw user URLs unnecessarily.
- Artifact paths are resolved below the project root; unsupported formats and missing manifests degrade to explicit warnings.
- The app can start without artifacts, but that is not the same as verified trained-model inference or public deployment.

## Tradeoffs and limitations

- Domain-grouped splitting produces a harder, more credible unseen-domain test than random rows, but large shared hosting domains make balancing nontrivial. The allocator was revised after measuring full-data class drift.
- Truncating at 200 characters bounds memory and latency but can discard evidence near the end of very long URLs; length-stratified error analysis measures the risk.
- TF-IDF can be highly competitive but has a large sparse vocabulary. The CNN is compact and order-sensitive but more expensive to train and less directly interpretable.
- Logistic coefficients are transparent in standardized feature space; neural occlusion measures sensitivity, not causality, and can create out-of-distribution masked strings.
- Offline suffix data improves safety/reproducibility but can lag future suffix changes.
- MPS accelerates the measured run but PyTorch reports nondeterministic embedding backward on that backend. Seeded MPS results are best-effort; CPU is the stricter portable fallback, and latency comparisons are device-specific.
- A locally launched Streamlit app is not a public deployment. Deployment credit must wait for an actually verified hosted application.

