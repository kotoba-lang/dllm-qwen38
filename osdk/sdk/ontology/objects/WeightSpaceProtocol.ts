import type { PropertyDef as $PropertyDef } from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';
import type { $ExpectedClientVersion } from '../../OntologyMetadata.js';
import type { TrainingRun } from './TrainingRun.js';
import type { UncertaintyDiagnostic } from './UncertaintyDiagnostic.js';
import type {
  PropertyKeys as $PropertyKeys,
  ObjectTypeDefinition as $ObjectTypeDefinition,
  ObjectMetadata as $ObjectMetadata,
} from '@osdk/client';
import type {
  ObjectSet as $ObjectSet,
  Osdk as $Osdk,
  OsdkObject as $OsdkObject,
  PropertyValueWireToClient as $PropType,
  SingleLinkAccessor as $SingleLinkAccessor,
} from '@osdk/client';

export namespace WeightSpaceProtocol {
  export type PropertyKeys =
    | 'canonicalTargetId'
    | 'createdAt'
    | 'createdDate'
    | 'egressPermitted'
    | 'executionMode'
    | 'governanceStatus'
    | 'isReproducible'
    | 'ontologyVerificationState'
    | 'protocolId'
    | 'protocolName'
    | 'repositoryAnchorId'
    | 'surgeryType'
    | 'targetModel'
    | 'updatedAt'
    | 'validationDigest';

  export interface Links {
    readonly appliedRuns: TrainingRun.ObjectSet;
    readonly diagnostics: UncertaintyDiagnostic.ObjectSet;
  }

  export interface Props {
    /**
     *   property status: active
     *
     *   display name: 'CanonicalTargetId'
     */
    readonly canonicalTargetId: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'CreatedAt'
     */
    readonly createdAt: $PropType['timestamp'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'CreatedDate'
     */
    readonly createdDate: $PropType['timestamp'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'EgressPermitted'
     */
    readonly egressPermitted: $PropType['boolean'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'ExecutionMode'
     */
    readonly executionMode: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'GovernanceStatus'
     */
    readonly governanceStatus: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'IsReproducible'
     */
    readonly isReproducible: $PropType['boolean'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'OntologyVerificationState'
     */
    readonly ontologyVerificationState: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'ProtocolId'
     */
    readonly protocolId: $PropType['string'];
    /**
     *   property status: active
     *
     *   display name: 'ProtocolName'
     */
    readonly protocolName: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'RepositoryAnchorId'
     */
    readonly repositoryAnchorId: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'SurgeryType'
     */
    readonly surgeryType: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'TargetModel'
     */
    readonly targetModel: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'UpdatedAt'
     */
    readonly updatedAt: $PropType['timestamp'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'ValidationDigest'
     */
    readonly validationDigest: $PropType['string'] | undefined;
  }
  export type StrictProps = Props;

  export interface ObjectSet extends $ObjectSet<WeightSpaceProtocol, WeightSpaceProtocol.ObjectSet> {}

  export type OsdkInstance<
    OPTIONS extends never | '$rid' = never,
    K extends keyof WeightSpaceProtocol.Props = keyof WeightSpaceProtocol.Props,
  > = $Osdk.Instance<WeightSpaceProtocol, OPTIONS, K>;

  /** @deprecated use OsdkInstance */
  export type OsdkObject<
    OPTIONS extends never | '$rid' = never,
    K extends keyof WeightSpaceProtocol.Props = keyof WeightSpaceProtocol.Props,
  > = OsdkInstance<OPTIONS, K>;
}

export interface WeightSpaceProtocol extends $ObjectTypeDefinition {
  osdkMetadata: typeof $osdkMetadata;
  type: 'object';
  apiName: 'WeightSpaceProtocol';
  primaryKeyApiName: 'protocolId';
  primaryKeyType: 'string';
  __DefinitionMetadata?: {
    objectSet: WeightSpaceProtocol.ObjectSet;
    props: WeightSpaceProtocol.Props;
    linksType: WeightSpaceProtocol.Links;
    strictProps: WeightSpaceProtocol.StrictProps;
    requiredProps: 'protocolId';
    apiName: 'WeightSpaceProtocol';
    description: 'A defined protocol for weight-space surgery, direction derivation, or controller recovery used in experiments.';
    displayName: 'Weight-Space Protocol';
    icon: {
      type: 'blueprint';
      color: '#2D72D2';
      name: 'cube';
    };
    implements: [];
    interfaceMap: {
      'gov.DomainGovernedArtifact': {};
    };
    inverseInterfaceMap: {
      'gov.DomainGovernedArtifact': {};
    };
    links: {
      appliedRuns: $ObjectMetadata.Link<TrainingRun, true>;
      diagnostics: $ObjectMetadata.Link<UncertaintyDiagnostic, true>;
    };
    pluralDisplayName: '';
    primaryKeyApiName: 'protocolId';
    primaryKeyType: 'string';
    properties: {
      /**
       *   property status: active
       *
       *   display name: 'CanonicalTargetId'
       */
      canonicalTargetId: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'CreatedAt'
       */
      createdAt: $PropertyDef<'timestamp', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'CreatedDate'
       */
      createdDate: $PropertyDef<'timestamp', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'EgressPermitted'
       */
      egressPermitted: $PropertyDef<'boolean', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'ExecutionMode'
       */
      executionMode: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'GovernanceStatus'
       */
      governanceStatus: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'IsReproducible'
       */
      isReproducible: $PropertyDef<'boolean', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'OntologyVerificationState'
       */
      ontologyVerificationState: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'ProtocolId'
       */
      protocolId: $PropertyDef<'string', 'non-nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'ProtocolName'
       */
      protocolName: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'RepositoryAnchorId'
       */
      repositoryAnchorId: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'SurgeryType'
       */
      surgeryType: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'TargetModel'
       */
      targetModel: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'UpdatedAt'
       */
      updatedAt: $PropertyDef<'timestamp', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'ValidationDigest'
       */
      validationDigest: $PropertyDef<'string', 'nullable', 'single'>;
    };
    rid: 'ri.WeightSpaceProtocol';
    status: 'ACTIVE';
    titleProperty: 'protocolId';
    type: 'object';
    visibility: undefined;
  };
}

export const WeightSpaceProtocol = {
  type: 'object',
  apiName: 'WeightSpaceProtocol',
  osdkMetadata: $osdkMetadata,
  primaryKeyApiName: 'protocolId',
  primaryKeyType: 'string',
  internalDoNotUseMetadata: {
    rid: 'ri.WeightSpaceProtocol',
  },
} satisfies WeightSpaceProtocol & { internalDoNotUseMetadata: { rid: string } } as WeightSpaceProtocol;
