export const REPO_FULL_NAME = "kotoba-lang/dllm-qwen38" as const;
export const ONTOLOGY_RID = "ri.ontology.main.ontology.kotoba-lang-dllm-qwen38-v1" as const;
export const ONTOLOGY_NAMESPACE = "kotoba.lang.dllmqwen38weightspace" as const;
export const ONTOLOGY_API_NAME = "kotobaLangDllmQwen38" as const;
export const ONTOLOGY_DISPLAY_NAME = "dLLM Qwen3.8 Weight-Space Experiment Ontology" as const;
export const ONTOLOGY_SUMMARY = "Ontology for tracking block-diffusion fine-tuning experiments, weight-space surgery protocols, equivalence validation, and evaluation benchmarks for the Qwen3.8-27B dLLM adaptation." as const;
export const INTERFACE_API_NAME = "gov.DomainGovernedArtifact" as const;
export const CROSS_ONTOLOGY_MODE = true as const;
export const ONTOLOGY_VERIFICATION_STATE = "confirmed" as const;
export const CANONICAL_PARENT_OBJECT = "oac.SekaiShushuDomain" as const;
export const CANONICAL_PARENT_INTERFACE = "gov.DomainGovernedArtifact" as const;
export const IMPORTED_ONTOLOGY_REFS = ["west-manifest.governance-core (gov.DomainGovernedArtifact, gov.RepositoryAnchor)","itonami.oac.keisan.shushu (oac.SekaiShushuDomain)"] as const;
export const CROSS_ONTOLOGY_LINKS = [
  {
    "apiName": "dllmQwen38WeightSpaceToRepositoryAnchor",
    "fromObject": "TrainingRun",
    "targetObject": "gov.RepositoryAnchor",
    "targetOntology": "west-manifest.governance-core",
    "foreignKey": "repositoryAnchorId"
  },
  {
    "apiName": "dllmQwen38WeightSpaceToCanonicalParent",
    "fromObject": "TrainingRun",
    "targetObject": "oac.SekaiShushuDomain",
    "targetOntology": "itonami.oac.keisan.shushu",
    "foreignKey": "canonicalTargetId"
  }
] as const;
export const MD_DOCS_INDEXED = 3 as const;
export const SDK_PACKAGE_NAME = "@itonami/dllm-qwen38-weight-space-osdk/1" as const;
export const GREEN_CROSS_ADR = "ADR-2608130100" as const;
export const CREDENTIAL_CARDS_ADR = "ADR-0093" as const;
export const RESERVED_YATAVERSE_PORT = 8788 as const;

export const EXECUTION_MODES = ["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"] as const;
export type ExecutionMode = (typeof EXECUTION_MODES)[number];

export const GOVERNANCE_STATUSES = ["admitted", "passed", "recorded", "blocked"] as const;
export type GovernanceStatus = (typeof GOVERNANCE_STATUSES)[number];

export const OBJECT_TYPE_PRIMARY_KEYS = {
  "TrainingRun": "runId",
  "WeightSpaceProtocol": "protocolId",
  "EquivalenceReport": "reportId",
  "EvaluationBenchmark": "benchmarkId",
  "UncertaintyDiagnostic": "diagnosticId",
  "CheckpointArtifact": "checkpointId"
} as const;
export const ACTION_BINDINGS = {
  "register-training-run": {
    "objectType": "TrainingRun",
    "primaryKey": "runId"
  },
  "promote-weight-space-protocol": {
    "objectType": "WeightSpaceProtocol",
    "primaryKey": "protocolId"
  },
  "validate-equivalence-report": {
    "objectType": "EquivalenceReport",
    "primaryKey": "reportId"
  },
  "score-evaluation-benchmark": {
    "objectType": "EvaluationBenchmark",
    "primaryKey": "benchmarkId"
  },
  "flag-uncertainty-diagnostic": {
    "objectType": "UncertaintyDiagnostic",
    "primaryKey": "diagnosticId"
  }
} as const;
export type ActionApiName = keyof typeof ACTION_BINDINGS;
