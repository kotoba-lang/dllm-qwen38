import type {
  ActionDefinition,
  ActionMetadata,
  ActionParam,
  ActionReturnTypeForOptions,
  ApplyActionOptions,
  ApplyBatchActionOptions,
} from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';

export namespace flagUncertaintyDiagnostic {
  // Represents the definition of the parameters for the action
  export type ParamsDefinition = {
    canonicalTargetId: {
      displayName: 'CanonicalTargetId';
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
    deadlineExceeded: {
      displayName: 'DeadlineExceeded';
      multiplicity: false;
      nullable: false;
      type: 'boolean';
    };
    diagnosticId: {
      displayName: 'DiagnosticId';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    diagnosticType: {
      displayName: 'DiagnosticType';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    egressPermitted: {
      displayName: 'EgressPermitted';
      multiplicity: false;
      nullable: false;
      type: 'boolean';
    };
    entropyScore: {
      displayName: 'EntropyScore';
      multiplicity: false;
      nullable: false;
      type: 'double';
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
    ontologyVerificationState: {
      displayName: 'OntologyVerificationState';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    protocolId: {
      displayName: 'ProtocolId';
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
   * Flag a diagnostic as indicating a failure-taxonomy event or resource-boundary violation requiring rollback.
   */
  export interface Params {
    readonly canonicalTargetId?: ActionParam.PrimitiveType<'string'> | null;

    readonly createdAt: ActionParam.PrimitiveType<'timestamp'>;

    readonly deadlineExceeded: ActionParam.PrimitiveType<'boolean'>;

    readonly diagnosticId: ActionParam.PrimitiveType<'string'>;

    readonly diagnosticType: ActionParam.PrimitiveType<'string'>;

    readonly egressPermitted: ActionParam.PrimitiveType<'boolean'>;

    readonly entropyScore: ActionParam.PrimitiveType<'double'>;

    readonly executionMode: ActionParam.PrimitiveType<'string'>;

    readonly generatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly governanceStatus: ActionParam.PrimitiveType<'string'>;

    readonly ontologyVerificationState?: ActionParam.PrimitiveType<'string'> | null;

    readonly protocolId?: ActionParam.PrimitiveType<'string'> | null;

    readonly repositoryAnchorId?: ActionParam.PrimitiveType<'string'> | null;

    readonly updatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly validationDigest: ActionParam.PrimitiveType<'string'>;
  }

  // Represents a fqn of the action
  export interface Signatures {
    /**
     * Flag a diagnostic as indicating a failure-taxonomy event or resource-boundary violation requiring rollback.
     */
    applyAction<OP extends ApplyActionOptions>(
      args: flagUncertaintyDiagnostic.Params,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;

    batchApplyAction<OP extends ApplyBatchActionOptions>(
      args: ReadonlyArray<flagUncertaintyDiagnostic.Params>,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;
  }
}

/**
 * Flag a diagnostic as indicating a failure-taxonomy event or resource-boundary violation requiring rollback.
 *
 * **Note on null values:** _For optional parameters, explicitly providing a null value instead of undefined
 * can change the behavior of the applied action. If prefills are configured, null prevents them
 * from being applied. If a parameter modifies an object's property, null will clear the data from
 * the object, whereas undefined would not modify that property._
 * @param {ActionParam.PrimitiveType<"string">} [canonicalTargetId]
 * @param {ActionParam.PrimitiveType<"timestamp">} createdAt
 * @param {ActionParam.PrimitiveType<"boolean">} deadlineExceeded
 * @param {ActionParam.PrimitiveType<"string">} diagnosticId
 * @param {ActionParam.PrimitiveType<"string">} diagnosticType
 * @param {ActionParam.PrimitiveType<"boolean">} egressPermitted
 * @param {ActionParam.PrimitiveType<"double">} entropyScore
 * @param {ActionParam.PrimitiveType<"string">} executionMode
 * @param {ActionParam.PrimitiveType<"timestamp">} [generatedAt]
 * @param {ActionParam.PrimitiveType<"string">} governanceStatus
 * @param {ActionParam.PrimitiveType<"string">} [ontologyVerificationState]
 * @param {ActionParam.PrimitiveType<"string">} [protocolId]
 * @param {ActionParam.PrimitiveType<"string">} [repositoryAnchorId]
 * @param {ActionParam.PrimitiveType<"timestamp">} [updatedAt]
 * @param {ActionParam.PrimitiveType<"string">} validationDigest
 */
export interface flagUncertaintyDiagnostic extends ActionDefinition<flagUncertaintyDiagnostic.Signatures> {
  __DefinitionMetadata?: {
    apiName: 'flagUncertaintyDiagnostic';
    description: 'Flag a diagnostic as indicating a failure-taxonomy event or resource-boundary violation requiring rollback.';
    displayName: 'Flag Uncertainty Diagnostic';
    modifiedEntities: {
      UncertaintyDiagnostic: {
        created: true;
        modified: false;
      };
    };
    parameters: flagUncertaintyDiagnostic.ParamsDefinition;
    rid: 'ri.action.flag-uncertainty-diagnostic';
    status: 'ACTIVE';
    type: 'action';
    unsanitizedApiName: 'flag-uncertainty-diagnostic';

    signatures: flagUncertaintyDiagnostic.Signatures;
  };
  apiName: 'flagUncertaintyDiagnostic';
  type: 'action';
  unsanitizedApiName: 'flag-uncertainty-diagnostic';
  osdkMetadata: typeof $osdkMetadata;
}

export const flagUncertaintyDiagnostic: flagUncertaintyDiagnostic = {
  apiName: 'flagUncertaintyDiagnostic',
  type: 'action',
  unsanitizedApiName: 'flag-uncertainty-diagnostic',
  osdkMetadata: $osdkMetadata,
};
