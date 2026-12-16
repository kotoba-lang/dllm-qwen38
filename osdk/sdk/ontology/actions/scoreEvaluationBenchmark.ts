import type {
  ActionDefinition,
  ActionMetadata,
  ActionParam,
  ActionReturnTypeForOptions,
  ApplyActionOptions,
  ApplyBatchActionOptions,
} from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';

export namespace scoreEvaluationBenchmark {
  // Represents the definition of the parameters for the action
  export type ParamsDefinition = {
    accuracy: {
      displayName: 'Accuracy';
      multiplicity: false;
      nullable: false;
      type: 'double';
    };
    benchmarkId: {
      displayName: 'BenchmarkId';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    canonicalTargetId: {
      displayName: 'CanonicalTargetId';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    completedAt: {
      displayName: 'CompletedAt';
      multiplicity: false;
      nullable: true;
      type: 'timestamp';
    };
    createdAt: {
      displayName: 'CreatedAt';
      multiplicity: false;
      nullable: false;
      type: 'timestamp';
    };
    egressPermitted: {
      displayName: 'EgressPermitted';
      multiplicity: false;
      nullable: false;
      type: 'boolean';
    };
    executionMode: {
      displayName: 'ExecutionMode';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    governanceStatus: {
      displayName: 'GovernanceStatus';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    ontologyVerificationState: {
      displayName: 'OntologyVerificationState';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    repositoryAnchorId: {
      displayName: 'RepositoryAnchorId';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    runId: {
      displayName: 'RunId';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    sampleCount: {
      displayName: 'SampleCount';
      multiplicity: false;
      nullable: true;
      type: 'integer';
    };
    split: {
      displayName: 'Split';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    taskSuite: {
      displayName: 'TaskSuite';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    updatedAt: {
      displayName: 'UpdatedAt';
      multiplicity: false;
      nullable: true;
      type: 'timestamp';
    };
    validationDigest: {
      displayName: 'ValidationDigest';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
  };

  /**
   * Record the accuracy and sample count for a completed benchmark run against a checkpoint.
   */
  export interface Params {
    readonly accuracy: ActionParam.PrimitiveType<'double'>;

    readonly benchmarkId: ActionParam.PrimitiveType<'string'>;

    readonly canonicalTargetId?: ActionParam.PrimitiveType<'string'> | null;

    readonly completedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly createdAt: ActionParam.PrimitiveType<'timestamp'>;

    readonly egressPermitted: ActionParam.PrimitiveType<'boolean'>;

    readonly executionMode: ActionParam.PrimitiveType<'string'>;

    readonly governanceStatus: ActionParam.PrimitiveType<'string'>;

    readonly ontologyVerificationState?: ActionParam.PrimitiveType<'string'> | null;

    readonly repositoryAnchorId?: ActionParam.PrimitiveType<'string'> | null;

    readonly runId?: ActionParam.PrimitiveType<'string'> | null;

    readonly sampleCount?: ActionParam.PrimitiveType<'integer'> | null;

    readonly split: ActionParam.PrimitiveType<'string'>;

    readonly taskSuite: ActionParam.PrimitiveType<'string'>;

    readonly updatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly validationDigest: ActionParam.PrimitiveType<'string'>;
  }

  // Represents a fqn of the action
  export interface Signatures {
    /**
     * Record the accuracy and sample count for a completed benchmark run against a checkpoint.
     */
    applyAction<OP extends ApplyActionOptions>(
      args: scoreEvaluationBenchmark.Params,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;

    batchApplyAction<OP extends ApplyBatchActionOptions>(
      args: ReadonlyArray<scoreEvaluationBenchmark.Params>,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;
  }
}

/**
 * Record the accuracy and sample count for a completed benchmark run against a checkpoint.
 *
 * **Note on null values:** _For optional parameters, explicitly providing a null value instead of undefined
 * can change the behavior of the applied action. If prefills are configured, null prevents them
 * from being applied. If a parameter modifies an object's property, null will clear the data from
 * the object, whereas undefined would not modify that property._
 * @param {ActionParam.PrimitiveType<"double">} accuracy
 * @param {ActionParam.PrimitiveType<"string">} benchmarkId
 * @param {ActionParam.PrimitiveType<"string">} [canonicalTargetId]
 * @param {ActionParam.PrimitiveType<"timestamp">} [completedAt]
 * @param {ActionParam.PrimitiveType<"timestamp">} createdAt
 * @param {ActionParam.PrimitiveType<"boolean">} egressPermitted
 * @param {ActionParam.PrimitiveType<"string">} executionMode
 * @param {ActionParam.PrimitiveType<"string">} governanceStatus
 * @param {ActionParam.PrimitiveType<"string">} [ontologyVerificationState]
 * @param {ActionParam.PrimitiveType<"string">} [repositoryAnchorId]
 * @param {ActionParam.PrimitiveType<"string">} [runId]
 * @param {ActionParam.PrimitiveType<"integer">} [sampleCount]
 * @param {ActionParam.PrimitiveType<"string">} split
 * @param {ActionParam.PrimitiveType<"string">} taskSuite
 * @param {ActionParam.PrimitiveType<"timestamp">} [updatedAt]
 * @param {ActionParam.PrimitiveType<"string">} validationDigest
 */
export interface scoreEvaluationBenchmark extends ActionDefinition<scoreEvaluationBenchmark.Signatures> {
  __DefinitionMetadata?: {
    apiName: 'scoreEvaluationBenchmark';
    description: 'Record the accuracy and sample count for a completed benchmark run against a checkpoint.';
    displayName: 'Score Evaluation Benchmark';
    modifiedEntities: {
      EvaluationBenchmark: {
        created: true;
        modified: false;
      };
    };
    parameters: scoreEvaluationBenchmark.ParamsDefinition;
    rid: 'ri.action.score-evaluation-benchmark';
    status: 'ACTIVE';
    type: 'action';
    unsanitizedApiName: 'score-evaluation-benchmark';

    signatures: scoreEvaluationBenchmark.Signatures;
  };
  apiName: 'scoreEvaluationBenchmark';
  type: 'action';
  unsanitizedApiName: 'score-evaluation-benchmark';
  osdkMetadata: typeof $osdkMetadata;
}

export const scoreEvaluationBenchmark: scoreEvaluationBenchmark = {
  apiName: 'scoreEvaluationBenchmark',
  type: 'action',
  unsanitizedApiName: 'score-evaluation-benchmark',
  osdkMetadata: $osdkMetadata,
};
