<!-- Auto-generated from osdk/ontology.mts + osdk/ontology.oac.kotoba. Do not hand-edit. -->
# kotoba-lang/dllm-qwen38 — Palantir OSDK & Kotoba OaC

- **Ontology RID**: `ri.ontology.main.ontology.kotoba-lang-dllm-qwen38-v1`
- **Display Name**: dLLM Qwen3.8 Weight-Space Experiment Ontology
- **Verification State**: `confirmed`
- **Canonical Interface**: `gov.DomainGovernedArtifact` (zero local interface duplication)
- **Canonical Parent Target**: `oac.SekaiShushuDomain`
- **Cross-Ontology Links (2)**: `dllmQwen38WeightSpaceToRepositoryAnchor` -> `gov.RepositoryAnchor`, `dllmQwen38WeightSpaceToCanonicalParent` -> `oac.SekaiShushuDomain`
- **Indexed Markdown Artifacts**: 3 (`osdk/docs-manifest.oac.kotoba`)

## Local ObjectTypes (6)
- `TrainingRun` (PK: `runId`) — A single FSDP or smoke training run producing a checkpoint or report artifact.
- `WeightSpaceProtocol` (PK: `protocolId`) — A defined protocol for weight-space surgery, direction derivation, or controller recovery used in experiments.
- `EquivalenceReport` (PK: `reportId`) — A report artifact comparing outputs between reference and candidate model configurations for numerical equivalence.
- `EvaluationBenchmark` (PK: `benchmarkId`) — An evaluation benchmark run against a model checkpoint on a specific task suite such as GSM8K or MATH.
- `UncertaintyDiagnostic` (PK: `diagnosticId`) — A diagnostic artifact capturing uncertainty metrics from weight-space experiments, including symbolic grader outputs and process deadlines.
- `CheckpointArtifact` (PK: `checkpointId`) — A model checkpoint produced by a training run, stored in DataLad/B2 and referenced by experiments.
