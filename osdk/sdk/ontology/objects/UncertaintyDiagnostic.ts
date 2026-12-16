import type { PropertyDef as $PropertyDef } from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';
import type { $ExpectedClientVersion } from '../../OntologyMetadata.js';
import type { WeightSpaceProtocol } from './WeightSpaceProtocol.js';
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

export namespace UncertaintyDiagnostic {
  export type PropertyKeys =
    | 'canonicalTargetId'
    | 'createdAt'
    | 'deadlineExceeded'
    | 'diagnosticId'
    | 'diagnosticType'
    | 'egressPermitted'
    | 'entropyScore'
    | 'executionMode'
    | 'generatedAt'
    | 'governanceStatus'
    | 'ontologyVerificationState'
    | 'protocolId'
    | 'repositoryAnchorId'
    | 'updatedAt'
    | 'validationDigest';

  export interface Links {
    readonly generatingProtocol: $SingleLinkAccessor<WeightSpaceProtocol>;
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
     *   display name: 'DeadlineExceeded'
     */
    readonly deadlineExceeded: $PropType['boolean'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'DiagnosticId'
     */
    readonly diagnosticId: $PropType['string'];
    /**
     *   property status: active
     *
     *   display name: 'DiagnosticType'
     */
    readonly diagnosticType: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'EgressPermitted'
     */
    readonly egressPermitted: $PropType['boolean'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'EntropyScore'
     */
    readonly entropyScore: $PropType['double'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'ExecutionMode'
     */
    readonly executionMode: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'GeneratedAt'
     */
    readonly generatedAt: $PropType['timestamp'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'GovernanceStatus'
     */
    readonly governanceStatus: $PropType['string'] | undefined;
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
    readonly protocolId: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'RepositoryAnchorId'
     */
    readonly repositoryAnchorId: $PropType['string'] | undefined;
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

  export interface ObjectSet extends $ObjectSet<UncertaintyDiagnostic, UncertaintyDiagnostic.ObjectSet> {}

  export type OsdkInstance<
    OPTIONS extends never | '$rid' = never,
    K extends keyof UncertaintyDiagnostic.Props = keyof UncertaintyDiagnostic.Props,
  > = $Osdk.Instance<UncertaintyDiagnostic, OPTIONS, K>;

  /** @deprecated use OsdkInstance */
  export type OsdkObject<
    OPTIONS extends never | '$rid' = never,
    K extends keyof UncertaintyDiagnostic.Props = keyof UncertaintyDiagnostic.Props,
  > = OsdkInstance<OPTIONS, K>;
}

export interface UncertaintyDiagnostic extends $ObjectTypeDefinition {
  osdkMetadata: typeof $osdkMetadata;
  type: 'object';
  apiName: 'UncertaintyDiagnostic';
  primaryKeyApiName: 'diagnosticId';
  primaryKeyType: 'string';
  __DefinitionMetadata?: {
    objectSet: UncertaintyDiagnostic.ObjectSet;
    props: UncertaintyDiagnostic.Props;
    linksType: UncertaintyDiagnostic.Links;
    strictProps: UncertaintyDiagnostic.StrictProps;
    requiredProps: 'diagnosticId';
    apiName: 'UncertaintyDiagnostic';
    description: 'A diagnostic artifact capturing uncertainty metrics from weight-space experiments, including symbolic grader outputs and process deadlines.';
    displayName: 'Uncertainty Diagnostic';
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
      generatingProtocol: $ObjectMetadata.Link<WeightSpaceProtocol, false>;
    };
    pluralDisplayName: '';
    primaryKeyApiName: 'diagnosticId';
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
       *   display name: 'DeadlineExceeded'
       */
      deadlineExceeded: $PropertyDef<'boolean', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'DiagnosticId'
       */
      diagnosticId: $PropertyDef<'string', 'non-nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'DiagnosticType'
       */
      diagnosticType: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'EgressPermitted'
       */
      egressPermitted: $PropertyDef<'boolean', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'EntropyScore'
       */
      entropyScore: $PropertyDef<'double', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'ExecutionMode'
       */
      executionMode: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'GeneratedAt'
       */
      generatedAt: $PropertyDef<'timestamp', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'GovernanceStatus'
       */
      governanceStatus: $PropertyDef<'string', 'nullable', 'single'>;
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
      protocolId: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'RepositoryAnchorId'
       */
      repositoryAnchorId: $PropertyDef<'string', 'nullable', 'single'>;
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
    rid: 'ri.UncertaintyDiagnostic';
    status: 'ACTIVE';
    titleProperty: 'diagnosticId';
    type: 'object';
    visibility: undefined;
  };
}

export const UncertaintyDiagnostic = {
  type: 'object',
  apiName: 'UncertaintyDiagnostic',
  osdkMetadata: $osdkMetadata,
  primaryKeyApiName: 'diagnosticId',
  primaryKeyType: 'string',
  internalDoNotUseMetadata: {
    rid: 'ri.UncertaintyDiagnostic',
  },
} satisfies UncertaintyDiagnostic & { internalDoNotUseMetadata: { rid: string } } as UncertaintyDiagnostic;
