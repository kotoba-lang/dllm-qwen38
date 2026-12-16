import {
  type InterfaceType,
  type ObjectType,
  OntologyEntityTypeEnum,
  defineCreateObjectAction,
  defineLink,
  defineObject,
  importOntologyEntity,
  importSharedPropertyType,
} from "@osdk/maker";

const str = () => ({ type: "string" as const });
const int = () => ({ type: "integer" as const });
const dbl = () => ({ type: "double" as const });
const bool = () => ({ type: "boolean" as const });
const ts = () => ({ type: "timestamp" as const });

const oneOf = (values: readonly string[]) => ({
  type: "oneOf" as const,
  oneOf: values.map((value) => ({
    label: value,
    value: { type: "string" as const, string: value },
  })),
});

const reqStr = () => ({ customParameterType: "string" as const, required: true });
const reqInt = () => ({ customParameterType: "integer" as const, required: true });
const reqDbl = () => ({ customParameterType: "double" as const, required: true });
const reqBool = () => ({ customParameterType: "boolean" as const, required: true });
const reqTs = () => ({ customParameterType: "timestamp" as const, required: true });
const reqChoice = (values: readonly string[]) => ({
  customParameterType: "string" as const,
  required: true,
  allowedValues: oneOf(values),
});

// Canonical SharedPropertyTypes imported from com-junkawasaki/west-manifest governance-core (zero local duplication)
export const sptValidationDigest = importSharedPropertyType({
  apiName: "validationDigest",
  packageName: "gov",
  typeHint: "string",
});
export const sptExecutionMode = importSharedPropertyType({
  apiName: "executionMode",
  packageName: "gov",
  typeHint: "string",
});
export const sptEgressPermitted = importSharedPropertyType({
  apiName: "egressPermitted",
  packageName: "gov",
  typeHint: "boolean",
});
export const sptGovernanceStatus = importSharedPropertyType({
  apiName: "governanceStatus",
  packageName: "gov",
  typeHint: "string",
});

// Canonical InterfaceType imported from west-manifest.governance-core
export const extDomainGovernedArtifact = {
  __type: OntologyEntityTypeEnum.INTERFACE_TYPE,
  apiName: "gov.DomainGovernedArtifact",
  displayMetadata: {
    displayName: "DomainGovernedArtifact",
    description: "Canonical governed artifact interface imported from west-manifest governance-core.",
  },
  status: { type: "active" as const },
  extendsInterfaces: [],
  links: [],
  propertiesV2: {
    "gov.validationDigest": { required: true, sharedPropertyType: sptValidationDigest },
    "gov.executionMode": { required: true, sharedPropertyType: sptExecutionMode },
    "gov.egressPermitted": { required: true, sharedPropertyType: sptEgressPermitted },
    "gov.governanceStatus": { required: true, sharedPropertyType: sptGovernanceStatus },
  },
  propertiesV3: {
    "gov.validationDigest": { required: true, sharedPropertyType: sptValidationDigest },
    "gov.executionMode": { required: true, sharedPropertyType: sptExecutionMode },
    "gov.egressPermitted": { required: true, sharedPropertyType: sptEgressPermitted },
    "gov.governanceStatus": { required: true, sharedPropertyType: sptGovernanceStatus },
  },
} as const;
importOntologyEntity(extDomainGovernedArtifact as unknown as Parameters<typeof importOntologyEntity>[0]);

// Canonical parent ObjectTypes imported for cross-ontology defineLink
export const extRepositoryAnchor = {
  __type: OntologyEntityTypeEnum.OBJECT_TYPE,
  apiName: "gov.RepositoryAnchor",
  displayName: "Repository Anchor",
  pluralDisplayName: "Repository Anchors",
  primaryKeyPropertyApiName: "repoId",
  titlePropertyApiName: "repoId",
  properties: [
    { apiName: "repoId", type: "string", displayName: "Repository ID" },
    { apiName: "org", type: "string", displayName: "Owned Organization" },
    { apiName: "verificationState", type: "string", displayName: "Verification State" },
  ],
} as const;
importOntologyEntity(extRepositoryAnchor as unknown as Parameters<typeof importOntologyEntity>[0]);

export const extCanonicalParent = {
  __type: OntologyEntityTypeEnum.OBJECT_TYPE,
  apiName: "oac.SekaiShushuDomain",
  displayName: "Sekai Shushu Domain",
  pluralDisplayName: "Sekai Shushu Domains",
  primaryKeyPropertyApiName: "domainId",
  titlePropertyApiName: "domainId",
  properties: [
    { apiName: "domainId", type: "string", displayName: "Canonical Parent ID" },
    { apiName: "canonicalCode", type: "string", displayName: "Canonical Code" },
  ],
} as const;
importOntologyEntity(extCanonicalParent as unknown as Parameters<typeof importOntologyEntity>[0]);

const interfaceMapping = [
  {
    implements: extDomainGovernedArtifact as unknown as InterfaceType,
    propertyMapping: [
      { interfaceProperty: "gov.validationDigest", mapsTo: "validationDigest" },
      { interfaceProperty: "gov.executionMode", mapsTo: "executionMode" },
      { interfaceProperty: "gov.egressPermitted", mapsTo: "egressPermitted" },
      { interfaceProperty: "gov.governanceStatus", mapsTo: "governanceStatus" },
    ],
  },
];

export const objTrainingRun = defineObject({
  apiName: "TrainingRun",
  displayName: "Training Run",
  pluralDisplayName: "Training Runs",
  description: "A single FSDP or smoke training run producing a checkpoint or report artifact.",
  primaryKeyPropertyApiName: "runId",
  titlePropertyApiName: "runId",
  implementsInterfaces: interfaceMapping,
  properties: {
    runId: str(),
    modelSize: str(),
    precision: str(),
    blockSize: int(),
    tokenCount: int(),
    startedAt: ts(),
    completedAt: ts(),
    protocolId: str(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objWeightSpaceProtocol = defineObject({
  apiName: "WeightSpaceProtocol",
  displayName: "Weight-Space Protocol",
  pluralDisplayName: "Weight-Space Protocols",
  description: "A defined protocol for weight-space surgery, direction derivation, or controller recovery used in experiments.",
  primaryKeyPropertyApiName: "protocolId",
  titlePropertyApiName: "protocolId",
  implementsInterfaces: interfaceMapping,
  properties: {
    protocolId: str(),
    protocolName: str(),
    targetModel: str(),
    surgeryType: str(),
    isReproducible: bool(),
    createdDate: ts(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objEquivalenceReport = defineObject({
  apiName: "EquivalenceReport",
  displayName: "Equivalence Report",
  pluralDisplayName: "Equivalence Reports",
  description: "A report artifact comparing outputs between reference and candidate model configurations for numerical equivalence.",
  primaryKeyPropertyApiName: "reportId",
  titlePropertyApiName: "reportId",
  implementsInterfaces: interfaceMapping,
  properties: {
    reportId: str(),
    referenceConfig: str(),
    candidateConfig: str(),
    maxAbsError: dbl(),
    meanRelError: dbl(),
    passThreshold: bool(),
    generatedAt: ts(),
    checkpointId: str(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objEvaluationBenchmark = defineObject({
  apiName: "EvaluationBenchmark",
  displayName: "Evaluation Benchmark",
  pluralDisplayName: "Evaluation Benchmarks",
  description: "An evaluation benchmark run against a model checkpoint on a specific task suite such as GSM8K or MATH.",
  primaryKeyPropertyApiName: "benchmarkId",
  titlePropertyApiName: "benchmarkId",
  implementsInterfaces: interfaceMapping,
  properties: {
    benchmarkId: str(),
    taskSuite: str(),
    split: str(),
    accuracy: dbl(),
    sampleCount: int(),
    completedAt: ts(),
    runId: str(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objUncertaintyDiagnostic = defineObject({
  apiName: "UncertaintyDiagnostic",
  displayName: "Uncertainty Diagnostic",
  pluralDisplayName: "Uncertainty Diagnostics",
  description: "A diagnostic artifact capturing uncertainty metrics from weight-space experiments, including symbolic grader outputs and process deadlines.",
  primaryKeyPropertyApiName: "diagnosticId",
  titlePropertyApiName: "diagnosticId",
  implementsInterfaces: interfaceMapping,
  properties: {
    diagnosticId: str(),
    diagnosticType: str(),
    entropyScore: dbl(),
    deadlineExceeded: bool(),
    generatedAt: ts(),
    protocolId: str(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objCheckpointArtifact = defineObject({
  apiName: "CheckpointArtifact",
  displayName: "Checkpoint Artifact",
  pluralDisplayName: "Checkpoint Artifacts",
  description: "A model checkpoint produced by a training run, stored in DataLad/B2 and referenced by experiments.",
  primaryKeyPropertyApiName: "checkpointId",
  titlePropertyApiName: "checkpointId",
  implementsInterfaces: interfaceMapping,
  properties: {
    checkpointId: str(),
    stepCount: int(),
    precision: str(),
    isReentrant: bool(),
    savedAt: ts(),
    runId: str(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const linkRunProducedCheckpoint = defineLink({
  apiName: "runProducedCheckpoint",
  one: {
    object: objTrainingRun,
    metadata: {
      apiName: "checkpoints",
      displayName: "checkpoints",
      pluralDisplayName: "checkpoints",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objCheckpointArtifact,
    metadata: {
      apiName: "producingRun",
      displayName: "producingRun",
      pluralDisplayName: "producingRun",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "runId",
});

export const linkProtocolAppliedToRun = defineLink({
  apiName: "protocolAppliedToRun",
  one: {
    object: objWeightSpaceProtocol,
    metadata: {
      apiName: "appliedRuns",
      displayName: "appliedRuns",
      pluralDisplayName: "appliedRuns",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objTrainingRun,
    metadata: {
      apiName: "applyingProtocol",
      displayName: "applyingProtocol",
      pluralDisplayName: "applyingProtocol",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "protocolId",
});

export const linkRunEvaluatedByBenchmark = defineLink({
  apiName: "runEvaluatedByBenchmark",
  one: {
    object: objTrainingRun,
    metadata: {
      apiName: "benchmarks",
      displayName: "benchmarks",
      pluralDisplayName: "benchmarks",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objEvaluationBenchmark,
    metadata: {
      apiName: "evaluatingRun",
      displayName: "evaluatingRun",
      pluralDisplayName: "evaluatingRun",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "runId",
});

export const linkCheckpointComparedInEquivalence = defineLink({
  apiName: "checkpointComparedInEquivalence",
  one: {
    object: objCheckpointArtifact,
    metadata: {
      apiName: "equivalenceReports",
      displayName: "equivalenceReports",
      pluralDisplayName: "equivalenceReports",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objEquivalenceReport,
    metadata: {
      apiName: "comparedCheckpoint",
      displayName: "comparedCheckpoint",
      pluralDisplayName: "comparedCheckpoint",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "checkpointId",
});

export const linkProtocolGeneratedDiagnostic = defineLink({
  apiName: "protocolGeneratedDiagnostic",
  one: {
    object: objWeightSpaceProtocol,
    metadata: {
      apiName: "diagnostics",
      displayName: "diagnostics",
      pluralDisplayName: "diagnostics",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objUncertaintyDiagnostic,
    metadata: {
      apiName: "generatingProtocol",
      displayName: "generatingProtocol",
      pluralDisplayName: "generatingProtocol",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "protocolId",
});

export const linkToRepositoryAnchor = defineLink({
  apiName: "dllmQwen38WeightSpaceToRepositoryAnchor",
  one: {
    object: extRepositoryAnchor as unknown as ObjectType,
    metadata: {
      apiName: "dllmQwen38WeightSpaceGovernedRecords",
      displayName: "dllmQwen38WeightSpaceGovernedRecords",
      pluralDisplayName: "dllmQwen38WeightSpaceGovernedRecords",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objTrainingRun,
    metadata: {
      apiName: "repositoryAnchor",
      displayName: "repositoryAnchor",
      pluralDisplayName: "repositoryAnchor",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "repositoryAnchorId",
});

export const linkToCanonicalParent = defineLink({
  apiName: "dllmQwen38WeightSpaceToCanonicalParent",
  one: {
    object: extCanonicalParent as unknown as ObjectType,
    metadata: {
      apiName: "dllmQwen38WeightSpaceDomainItems",
      displayName: "dllmQwen38WeightSpaceDomainItems",
      pluralDisplayName: "dllmQwen38WeightSpaceDomainItems",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objTrainingRun,
    metadata: {
      apiName: "canonicalDomain",
      displayName: "canonicalDomain",
      pluralDisplayName: "canonicalDomain",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "canonicalTargetId",
});

export const actionRegisterTrainingRun = defineCreateObjectAction({
  objectType: objTrainingRun,
  apiName: "register-training-run",
  displayName: "Register Training Run",
  description: "Register a new training run with model size, precision, and block-size metadata, linking it to a checkpoint upon completion.",
  status: "active",
  parameterConfiguration: {
    runId: reqStr(),
    modelSize: reqStr(),
    precision: reqStr(),
    blockSize: reqInt(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionPromoteWeightSpaceProtocol = defineCreateObjectAction({
  objectType: objWeightSpaceProtocol,
  apiName: "promote-weight-space-protocol",
  displayName: "Promote Weight-Space Protocol",
  description: "Mark a weight-space protocol as reproducible after verification across multiple runs, enabling downstream experiment reuse.",
  status: "active",
  parameterConfiguration: {
    protocolId: reqStr(),
    protocolName: reqStr(),
    targetModel: reqStr(),
    surgeryType: reqStr(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionValidateEquivalenceReport = defineCreateObjectAction({
  objectType: objEquivalenceReport,
  apiName: "validate-equivalence-report",
  displayName: "Validate Equivalence Report",
  description: "Re-evaluate an equivalence report against the current pass/fail threshold and update the pass status.",
  status: "active",
  parameterConfiguration: {
    reportId: reqStr(),
    referenceConfig: reqStr(),
    candidateConfig: reqStr(),
    maxAbsError: reqDbl(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionScoreEvaluationBenchmark = defineCreateObjectAction({
  objectType: objEvaluationBenchmark,
  apiName: "score-evaluation-benchmark",
  displayName: "Score Evaluation Benchmark",
  description: "Record the accuracy and sample count for a completed benchmark run against a checkpoint.",
  status: "active",
  parameterConfiguration: {
    benchmarkId: reqStr(),
    taskSuite: reqStr(),
    split: reqStr(),
    accuracy: reqDbl(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionFlagUncertaintyDiagnostic = defineCreateObjectAction({
  objectType: objUncertaintyDiagnostic,
  apiName: "flag-uncertainty-diagnostic",
  displayName: "Flag Uncertainty Diagnostic",
  description: "Flag a diagnostic as indicating a failure-taxonomy event or resource-boundary violation requiring rollback.",
  status: "active",
  parameterConfiguration: {
    diagnosticId: reqStr(),
    diagnosticType: reqStr(),
    entropyScore: reqDbl(),
    deadlineExceeded: reqBool(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});
