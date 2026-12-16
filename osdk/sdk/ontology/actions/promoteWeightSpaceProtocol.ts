import type {
  ActionDefinition,
  ActionMetadata,
  ActionParam,
  ActionReturnTypeForOptions,
  ApplyActionOptions,
  ApplyBatchActionOptions,
} from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';

export namespace promoteWeightSpaceProtocol {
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
    createdDate: {
      displayName: 'CreatedDate';
      multiplicity: false;
      nullable: true;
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
    isReproducible: {
      displayName: 'IsReproducible';
      multiplicity: false;
      nullable: true;
      type: 'boolean';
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
      nullable: false;
      type: 'string';
    };
    protocolName: {
      displayName: 'ProtocolName';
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
    surgeryType: {
      displayName: 'SurgeryType';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    targetModel: {
      displayName: 'TargetModel';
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
   * Mark a weight-space protocol as reproducible after verification across multiple runs, enabling downstream experiment reuse.
   */
  export interface Params {
    readonly canonicalTargetId?: ActionParam.PrimitiveType<'string'> | null;

    readonly createdAt: ActionParam.PrimitiveType<'timestamp'>;

    readonly createdDate?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly egressPermitted: ActionParam.PrimitiveType<'boolean'>;

    readonly executionMode: ActionParam.PrimitiveType<'string'>;

    readonly governanceStatus: ActionParam.PrimitiveType<'string'>;

    readonly isReproducible?: ActionParam.PrimitiveType<'boolean'> | null;

    readonly ontologyVerificationState?: ActionParam.PrimitiveType<'string'> | null;

    readonly protocolId: ActionParam.PrimitiveType<'string'>;

    readonly protocolName: ActionParam.PrimitiveType<'string'>;

    readonly repositoryAnchorId?: ActionParam.PrimitiveType<'string'> | null;

    readonly surgeryType: ActionParam.PrimitiveType<'string'>;

    readonly targetModel: ActionParam.PrimitiveType<'string'>;

    readonly updatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly validationDigest: ActionParam.PrimitiveType<'string'>;
  }

  // Represents a fqn of the action
  export interface Signatures {
    /**
     * Mark a weight-space protocol as reproducible after verification across multiple runs, enabling downstream experiment reuse.
     */
    applyAction<OP extends ApplyActionOptions>(
      args: promoteWeightSpaceProtocol.Params,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;

    batchApplyAction<OP extends ApplyBatchActionOptions>(
      args: ReadonlyArray<promoteWeightSpaceProtocol.Params>,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;
  }
}

/**
 * Mark a weight-space protocol as reproducible after verification across multiple runs, enabling downstream experiment reuse.
 *
 * **Note on null values:** _For optional parameters, explicitly providing a null value instead of undefined
 * can change the behavior of the applied action. If prefills are configured, null prevents them
 * from being applied. If a parameter modifies an object's property, null will clear the data from
 * the object, whereas undefined would not modify that property._
 * @param {ActionParam.PrimitiveType<"string">} [canonicalTargetId]
 * @param {ActionParam.PrimitiveType<"timestamp">} createdAt
 * @param {ActionParam.PrimitiveType<"timestamp">} [createdDate]
 * @param {ActionParam.PrimitiveType<"boolean">} egressPermitted
 * @param {ActionParam.PrimitiveType<"string">} executionMode
 * @param {ActionParam.PrimitiveType<"string">} governanceStatus
 * @param {ActionParam.PrimitiveType<"boolean">} [isReproducible]
 * @param {ActionParam.PrimitiveType<"string">} [ontologyVerificationState]
 * @param {ActionParam.PrimitiveType<"string">} protocolId
 * @param {ActionParam.PrimitiveType<"string">} protocolName
 * @param {ActionParam.PrimitiveType<"string">} [repositoryAnchorId]
 * @param {ActionParam.PrimitiveType<"string">} surgeryType
 * @param {ActionParam.PrimitiveType<"string">} targetModel
 * @param {ActionParam.PrimitiveType<"timestamp">} [updatedAt]
 * @param {ActionParam.PrimitiveType<"string">} validationDigest
 */
export interface promoteWeightSpaceProtocol extends ActionDefinition<promoteWeightSpaceProtocol.Signatures> {
  __DefinitionMetadata?: {
    apiName: 'promoteWeightSpaceProtocol';
    description: 'Mark a weight-space protocol as reproducible after verification across multiple runs, enabling downstream experiment reuse.';
    displayName: 'Promote Weight-Space Protocol';
    modifiedEntities: {
      WeightSpaceProtocol: {
        created: true;
        modified: false;
      };
    };
    parameters: promoteWeightSpaceProtocol.ParamsDefinition;
    rid: 'ri.action.promote-weight-space-protocol';
    status: 'ACTIVE';
    type: 'action';
    unsanitizedApiName: 'promote-weight-space-protocol';

    signatures: promoteWeightSpaceProtocol.Signatures;
  };
  apiName: 'promoteWeightSpaceProtocol';
  type: 'action';
  unsanitizedApiName: 'promote-weight-space-protocol';
  osdkMetadata: typeof $osdkMetadata;
}

export const promoteWeightSpaceProtocol: promoteWeightSpaceProtocol = {
  apiName: 'promoteWeightSpaceProtocol',
  type: 'action',
  unsanitizedApiName: 'promote-weight-space-protocol',
  osdkMetadata: $osdkMetadata,
};
