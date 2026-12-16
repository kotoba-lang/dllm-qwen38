import type { PropertyDef as $PropertyDef } from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';
import type { $ExpectedClientVersion } from '../../OntologyMetadata.js';
import type { TrainingRun } from './TrainingRun.js';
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

export namespace EvaluationBenchmark {
  export type PropertyKeys =
    | 'accuracy'
    | 'benchmarkId'
    | 'canonicalTargetId'
    | 'completedAt'
    | 'createdAt'
    | 'egressPermitted'
    | 'executionMode'
    | 'governanceStatus'
    | 'ontologyVerificationState'
    | 'repositoryAnchorId'
    | 'runId'
    | 'sampleCount'
    | 'split'
    | 'taskSuite'
    | 'updatedAt'
    | 'validationDigest';

  export interface Links {
    readonly evaluatingRun: $SingleLinkAccessor<TrainingRun>;
  }

  export interface Props {
    /**
     *   property status: active
     *
     *   display name: 'Accuracy'
     */
    readonly accuracy: $PropType['double'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'BenchmarkId'
     */
    readonly benchmarkId: $PropType['string'];
    /**
     *   property status: active
     *
     *   display name: 'CanonicalTargetId'
     */
    readonly canonicalTargetId: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'CompletedAt'
     */
    readonly completedAt: $PropType['timestamp'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'CreatedAt'
     */
    readonly createdAt: $PropType['timestamp'] | undefined;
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
     *   display name: 'OntologyVerificationState'
     */
    readonly ontologyVerificationState: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'RepositoryAnchorId'
     */
    readonly repositoryAnchorId: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'RunId'
     */
    readonly runId: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'SampleCount'
     */
    readonly sampleCount: $PropType['integer'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'Split'
     */
    readonly split: $PropType['string'] | undefined;
    /**
     *   property status: active
     *
     *   display name: 'TaskSuite'
     */
    readonly taskSuite: $PropType['string'] | undefined;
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

  export interface ObjectSet extends $ObjectSet<EvaluationBenchmark, EvaluationBenchmark.ObjectSet> {}

  export type OsdkInstance<
    OPTIONS extends never | '$rid' = never,
    K extends keyof EvaluationBenchmark.Props = keyof EvaluationBenchmark.Props,
  > = $Osdk.Instance<EvaluationBenchmark, OPTIONS, K>;

  /** @deprecated use OsdkInstance */
  export type OsdkObject<
    OPTIONS extends never | '$rid' = never,
    K extends keyof EvaluationBenchmark.Props = keyof EvaluationBenchmark.Props,
  > = OsdkInstance<OPTIONS, K>;
}

export interface EvaluationBenchmark extends $ObjectTypeDefinition {
  osdkMetadata: typeof $osdkMetadata;
  type: 'object';
  apiName: 'EvaluationBenchmark';
  primaryKeyApiName: 'benchmarkId';
  primaryKeyType: 'string';
  __DefinitionMetadata?: {
    objectSet: EvaluationBenchmark.ObjectSet;
    props: EvaluationBenchmark.Props;
    linksType: EvaluationBenchmark.Links;
    strictProps: EvaluationBenchmark.StrictProps;
    requiredProps: 'benchmarkId';
    apiName: 'EvaluationBenchmark';
    description: 'An evaluation benchmark run against a model checkpoint on a specific task suite such as GSM8K or MATH.';
    displayName: 'Evaluation Benchmark';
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
      evaluatingRun: $ObjectMetadata.Link<TrainingRun, false>;
    };
    pluralDisplayName: '';
    primaryKeyApiName: 'benchmarkId';
    primaryKeyType: 'string';
    properties: {
      /**
       *   property status: active
       *
       *   display name: 'Accuracy'
       */
      accuracy: $PropertyDef<'double', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'BenchmarkId'
       */
      benchmarkId: $PropertyDef<'string', 'non-nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'CanonicalTargetId'
       */
      canonicalTargetId: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'CompletedAt'
       */
      completedAt: $PropertyDef<'timestamp', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'CreatedAt'
       */
      createdAt: $PropertyDef<'timestamp', 'nullable', 'single'>;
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
       *   display name: 'OntologyVerificationState'
       */
      ontologyVerificationState: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'RepositoryAnchorId'
       */
      repositoryAnchorId: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'RunId'
       */
      runId: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'SampleCount'
       */
      sampleCount: $PropertyDef<'integer', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'Split'
       */
      split: $PropertyDef<'string', 'nullable', 'single'>;
      /**
       *   property status: active
       *
       *   display name: 'TaskSuite'
       */
      taskSuite: $PropertyDef<'string', 'nullable', 'single'>;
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
    rid: 'ri.EvaluationBenchmark';
    status: 'ACTIVE';
    titleProperty: 'benchmarkId';
    type: 'object';
    visibility: undefined;
  };
}

export const EvaluationBenchmark = {
  type: 'object',
  apiName: 'EvaluationBenchmark',
  osdkMetadata: $osdkMetadata,
  primaryKeyApiName: 'benchmarkId',
  primaryKeyType: 'string',
  internalDoNotUseMetadata: {
    rid: 'ri.EvaluationBenchmark',
  },
} satisfies EvaluationBenchmark & { internalDoNotUseMetadata: { rid: string } } as EvaluationBenchmark;
