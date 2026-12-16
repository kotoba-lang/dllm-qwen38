import type {
  ActionDefinition,
  ActionMetadata,
  ActionParam,
  ActionReturnTypeForOptions,
  ApplyActionOptions,
  ApplyBatchActionOptions,
} from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';

export namespace validateEquivalenceReport {
  // Represents the definition of the parameters for the action
  export type ParamsDefinition = {
    candidateConfig: {
      displayName: 'CandidateConfig';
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
    checkpointId: {
      displayName: 'CheckpointId';
      multiplicity: false;
      nullable: true;
      type: 'string';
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
    generatedAt: {
      displayName: 'GeneratedAt';
      multiplicity: false;
      nullable: true;
      type: 'timestamp';
    };
    governanceStatus: {
      displayName: 'GovernanceStatus';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    maxAbsError: {
      displayName: 'MaxAbsError';
      multiplicity: false;
      nullable: false;
      type: 'double';
    };
    meanRelError: {
      displayName: 'MeanRelError';
      multiplicity: false;
      nullable: true;
      type: 'double';
    };
    ontologyVerificationState: {
      displayName: 'OntologyVerificationState';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    passThreshold: {
      displayName: 'PassThreshold';
      multiplicity: false;
      nullable: true;
      type: 'boolean';
    };
    referenceConfig: {
      displayName: 'ReferenceConfig';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    reportId: {
      displayName: 'ReportId';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    repositoryAnchorId: {
      displayName: 'RepositoryAnchorId';
      multiplicity: false;
      nullable: true;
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
   * Re-evaluate an equivalence report against the current pass/fail threshold and update the pass status.
   */
  export interface Params {
    readonly candidateConfig: ActionParam.PrimitiveType<'string'>;

    readonly canonicalTargetId?: ActionParam.PrimitiveType<'string'> | null;

    readonly checkpointId?: ActionParam.PrimitiveType<'string'> | null;

    readonly createdAt: ActionParam.PrimitiveType<'timestamp'>;

    readonly egressPermitted: ActionParam.PrimitiveType<'boolean'>;

    readonly executionMode: ActionParam.PrimitiveType<'string'>;

    readonly generatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly governanceStatus: ActionParam.PrimitiveType<'string'>;

    readonly maxAbsError: ActionParam.PrimitiveType<'double'>;

    readonly meanRelError?: ActionParam.PrimitiveType<'double'> | null;

    readonly ontologyVerificationState?: ActionParam.PrimitiveType<'string'> | null;

    readonly passThreshold?: ActionParam.PrimitiveType<'boolean'> | null;

    readonly referenceConfig: ActionParam.PrimitiveType<'string'>;

    readonly reportId: ActionParam.PrimitiveType<'string'>;

    readonly repositoryAnchorId?: ActionParam.PrimitiveType<'string'> | null;

    readonly updatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly validationDigest: ActionParam.PrimitiveType<'string'>;
  }

  // Represents a fqn of the action
  export interface Signatures {
    /**
     * Re-evaluate an equivalence report against the current pass/fail threshold and update the pass status.
     */
    applyAction<OP extends ApplyActionOptions>(
      args: validateEquivalenceReport.Params,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;

    batchApplyAction<OP extends ApplyBatchActionOptions>(
      args: ReadonlyArray<validateEquivalenceReport.Params>,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;
  }
}

/**
 * Re-evaluate an equivalence report against the current pass/fail threshold and update the pass status.
 *
 * **Note on null values:** _For optional parameters, explicitly providing a null value instead of undefined
 * can change the behavior of the applied action. If prefills are configured, null prevents them
 * from being applied. If a parameter modifies an object's property, null will clear the data from
 * the object, whereas undefined would not modify that property._
 * @param {ActionParam.PrimitiveType<"string">} candidateConfig
 * @param {ActionParam.PrimitiveType<"string">} [canonicalTargetId]
 * @param {ActionParam.PrimitiveType<"string">} [checkpointId]
 * @param {ActionParam.PrimitiveType<"timestamp">} createdAt
 * @param {ActionParam.PrimitiveType<"boolean">} egressPermitted
 * @param {ActionParam.PrimitiveType<"string">} executionMode
 * @param {ActionParam.PrimitiveType<"timestamp">} [generatedAt]
 * @param {ActionParam.PrimitiveType<"string">} governanceStatus
 * @param {ActionParam.PrimitiveType<"double">} maxAbsError
 * @param {ActionParam.PrimitiveType<"double">} [meanRelError]
 * @param {ActionParam.PrimitiveType<"string">} [ontologyVerificationState]
 * @param {ActionParam.PrimitiveType<"boolean">} [passThreshold]
 * @param {ActionParam.PrimitiveType<"string">} referenceConfig
 * @param {ActionParam.PrimitiveType<"string">} reportId
 * @param {ActionParam.PrimitiveType<"string">} [repositoryAnchorId]
 * @param {ActionParam.PrimitiveType<"timestamp">} [updatedAt]
 * @param {ActionParam.PrimitiveType<"string">} validationDigest
 */
export interface validateEquivalenceReport extends ActionDefinition<validateEquivalenceReport.Signatures> {
  __DefinitionMetadata?: {
    apiName: 'validateEquivalenceReport';
    description: 'Re-evaluate an equivalence report against the current pass/fail threshold and update the pass status.';
    displayName: 'Validate Equivalence Report';
    modifiedEntities: {
      EquivalenceReport: {
        created: true;
        modified: false;
      };
    };
    parameters: validateEquivalenceReport.ParamsDefinition;
    rid: 'ri.action.validate-equivalence-report';
    status: 'ACTIVE';
    type: 'action';
    unsanitizedApiName: 'validate-equivalence-report';

    signatures: validateEquivalenceReport.Signatures;
  };
  apiName: 'validateEquivalenceReport';
  type: 'action';
  unsanitizedApiName: 'validate-equivalence-report';
  osdkMetadata: typeof $osdkMetadata;
}

export const validateEquivalenceReport: validateEquivalenceReport = {
  apiName: 'validateEquivalenceReport',
  type: 'action',
  unsanitizedApiName: 'validate-equivalence-report',
  osdkMetadata: $osdkMetadata,
};
