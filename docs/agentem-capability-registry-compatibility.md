# AgenTEM capability registry compatibility specification

Status: implementation reference for the `building_capability_manifest` branch; **documentation only**, not an implemented Crystal Resolver registry. Source of truth: `erotunno/AgenTEM` (`master`), particularly `agentem/capabilities/{contract.py,registry.py,README.md,catalogue/}`. Recheck against the AgenTEM source before implementing because the contract is evolving.

## Objective and boundaries

Crystal Resolver should expose independent crystallography functions as discoverable, typed, provenance-aware capabilities that can eventually be imported into AgenTEM. Reproduce **the AgenTEM contract semantics**, not necessarily its package layout or dependencies. Do not couple Crystal Resolver's numerical algorithms to AgenTEM agents, microscope control, session storage, or ontology implementations. A future adapter can translate Crystal Resolver objects to AgenTEM's provenance types.

Separate (1) a trusted internal contract and callable, (2) a filtered agent-facing native tool definition, and (3) scientific routing metadata. Registering a capability does not automatically make it visible or eligible for execution. Scientific metadata is a routing declaration, not experimental evidence.

## Canonical implementation map

| Concern | AgenTEM implementation |
| --- | --- |
| Contract, enums, validation, serializable agent view | `agentem/capabilities/contract.py` |
| Registry, execution, validation and provenance | `agentem/capabilities/registry.py` |
| Catalogue assembly | `agentem/capabilities/catalogue/__init__.py` |
| Operator exposure and conventions | `agentem/capabilities/README.md` and Operator gateway |
| Dynamic task/data filtering | `docs/architecture/dynamic-analysis-affordances.md` |
| Ontology vocabulary and execution records | `agentem/provenance/` |

## Contract schema

AgenTEM uses a frozen Python dataclass `CapabilityContract` with these fields (types shown in Python notation):

| Field | Type/default | Meaning |
| --- | --- | --- |
| `name` | `str` required | Stable, unique, verb-oriented registry key |
| `description` | `str` required | Short semantic description shown to model |
| `group` | `CapabilityGroup` required | Runtime grouping |
| `function` | `Callable[..., Any]` required | Trusted implementation, **never serialized to model** |
| `primitive` | provenance `Primitive` required | Definition of the operation, distinct from an execution |
| `uses_runtime_context` | `bool=False` | Trusted context injection; not a public argument |
| `required_inputs`, `optional_inputs` | `list[str]=[]` | Existing typed runtime objects |
| `input_types` | `dict[str, CapabilityObjectType]={}` | Exact types for all declared object inputs |
| `parameters` | `dict[str, Any]={}` | Literal parameter names and defaults |
| `required_parameters` | `list[str]=[]` | Explicitly required literal parameters |
| `parameter_schema` | `dict[str, dict]={}` | JSON Schema fragments for literals |
| `outputs` | `list[str]=[]` | Named result slots |
| `output_types` | `dict[str, CapabilityObjectType]={}` | Exact types for result slots |
| `hidden_outputs` | `list[str]=[]` | Validated/persisted outputs excluded from agent surfaces |
| `side_effect` | `SideEffect.NONE` | Execution effects and safety routing |
| `availability_conditions`, `safety_notes` | `list[str]=[]` | Human-readable guidance; not by themselves executable guards |
| `enabled` | `bool=True` | Disabled capabilities excluded from default manifest/execution |
| `tags` | `list[str]=[]` | Loose retrieval/filtering labels |
| `operator_priority` | `int=100` | Lower is preferred |
| `agent_visible` | `bool=False` | Explicit opt-in to Operator tools |
| `chat_presentation` | optional `CapabilityChatPresentation` | UI start/success/failure messages and optional result selector |
| `scientific_metadata` | optional `ScientificCapabilityMetadata` | Measurement/analysis compatibility |

Enums: `CapabilityGroup` = `ACQUISITION`, `OBSERVATION`, `CONTROL`, `ANALYSIS`, `CHECK`; `SideEffect` = `NONE`, `MICROSCOPE_STATE`, `FILESYSTEM`, `EXTERNAL_DEVICE`; `CapabilityObjectType` = `DATA_REFERENCE`, `ANALYSIS_RESULT`, `ANALYSIS_RESULT_COLLECTION`, `OBSERVATION`, `TARGET`, `SPECIMEN_ENTITY`, `METRIC`, `MICROSCOPE_STATE`, `MESSAGE`. These are operational categories, not crystallographic ontology terms.

Contract validation: `input_types` keys equal the union of required and optional input names; `output_types` keys equal output names; output names are unique and nonempty; hidden outputs are unique and declared; required parameters and schema keys belong to `parameters`; `operator_priority` is a nonnegative integer (not bool); collection type is output-only; chat result selector must refer to a declared output. Reproduce these checks before exposing contracts.

### ScientificCapabilityMetadata

| Field | Type/default | Semantics |
| --- | --- | --- |
| `measurement_id` | `str | None=None` | Stable measurement route ID |
| `analysis_id` | `str | None=None` | Stable analysis route ID |
| `supported_observation_kinds` | `tuple[ScientificObservationKind,...]=()` | Nonempty supported scientific outcomes |
| `compatible_measurement_ids` | `tuple[str,...]=()` | Analysis-side compatible measurement routes |
| `compatible_analysis_ids` | `tuple[str,...]=()` | Measurement-side downstream analyses |
| `accepted_source_data_kinds` | `tuple[DataKind,...]=()` | Analysis-side accepted source data types |
| `supported_modalities` | `tuple[Modality,...]=()` | Measurement-side modalities |

Exactly one of `measurement_id` or `analysis_id` must be non-null and nonblank. Observation kinds must be nonempty, unique, typed, and exclude `HUMAN_INFORMATION`. All tuple values must be unique and correctly typed. A measurement must not declare `compatible_measurement_ids` or `accepted_source_data_kinds`; an analysis must not declare `compatible_analysis_ids` or `supported_modalities`. Modality `UNKNOWN` is rejected. Do **not** invent vocabulary enum members: read `agentem/provenance/vocab.py` when implementing the adapter.

An image-producing measurement may support several observation kinds without asserting any of them. An analysis produces an `AnalysisResult`; the Operator later decides whether and how to record an `Observation`. In particular, indexing hypotheses must not automatically become claims of phase identity.

### Chat presentation

`CapabilityChatPresentation(start_message, success_message, failure_message, result_output=None, result_path=())`. Messages must be nonblank strings of at most 400 characters; `result_path` requires `result_output` and all path segments must be nonempty.

## Registry and execution contract

AgenTEM's `CapabilityRegistry` holds contracts and private callables; `catalogue/__init__.py` assembles `BUILTIN_CONTRACTS`, `register_builtin_contracts(registry, overwrite=False)`, and `builtin_registry()`. A separate Crystal Resolver catalogue should follow the same explicit registration pattern and support name uniqueness, lookup, listing, manifest generation, and trusted execution.

The execution path must: resolve registered/enabled capability; validate and bind typed object inputs and literal parameters; enforce runtime eligibility and safety in trusted code; invoke the hidden callable; bind and validate **all** named outputs; record a provenance execution attempt, including failures; return a `CapabilityRun`-equivalent containing the contract, raw output, named outputs, and execution record. An output-free callable returns `None`. One declared output accepts the object directly or an exact one-key mapping. Multiple outputs require an exact mapping with no missing/extra keys. Hidden outputs still participate in validation and provenance.

AgenTEM records a `PrimitiveExecution` referencing the `Primitive` definition, execution status, actors, inputs, outputs and session context. Crystal Resolver need not implement AgenTEM's session model yet, but should retain enough structured inputs, configuration, outputs, errors and algorithm/version identifiers to map into that provenance model without reconstructing history from logs. No model-authored provenance IDs.

## Agent-facing interface: deliberately smaller

`CapabilityContract.agent_view()` provides a richer serializable registry description (excluding function and Primitive); **do not confuse it with the Operator native-tool schema**. Operator tools expose only a short description and a strict flat JSON object of arguments. Existing durable objects are passed as opaque `*_id` strings, resolved by trusted code against the visible session objects and the contract's declared type. Literal parameters use semantic names. Required fields are ordinary JSON Schema required properties; `additionalProperties: false`. Do not expose an `inputs`/`parameters` envelope, `object_type`, routing graph, primitive, output metadata or side-effect classification in the native tool description.

Exposure requires `agent_visible=True`, `enabled=True`, and runtime admission for the current task and data. An analysis route should be offered only when a compatible source product is available and visible. No assumption that a registered tool is immediately callable. Avoid leaking filesystem paths, raw Python objects, or internal configuration to the model.

## Crystal Resolver proposed mapping (design guidance, not existing contracts)

| Current function/workflow | Suggested capability | Role and boundary |
| --- | --- | --- |
| `CrystalStructureResolver.resolve_formula` | `resolve_crystal_structures` | Analysis/reference-data retrieval; database/network provenance and candidate structural families; not an experimental observation |
| `detect_reciprocal_peaks` | `detect_reciprocal_peaks` | Analysis of calibrated TEM FFT or diffraction pattern; peak-list result |
| `index_zone_axes` | `index_zone_axes` | Analysis consuming peaks and candidate structures; phase/orientation **hypotheses** |
| `detect_powder_rings` | `detect_powder_rings` | Analysis producing calibrated ring measurements |
| `index_powder_pattern` | `index_powder_pattern` | Analysis consuming rings and structural families; ranked powder hypotheses |

These are **not** acquisition capabilities: they do not operate the microscope. For AgenTEM integration, map input images to `DataReference`, numerical results to `AnalysisResult` (or collections), and crystallographic candidate sets to durable typed artifacts/adapters rather than squeezing arbitrary Python objects into the model's JSON arguments. Crystal Resolver may retain its native result dataclasses internally. Database access may have network/cache effects; characterize them explicitly instead of claiming that every tool is pure. `SideEffect` currently lacks a NETWORK member; do not silently extend the shared enum without agreement.

Example **illustrative adapter sketch, not copy-paste runnable**:

```python
# The adapter resolves image_id to a trusted, calibrated DataReference.
# It calls crystal_resolver.tools.detect_reciprocal_peaks(...)
# It persists the native peak result as an AgenTEM AnalysisResult.
# The Operator sees only: {"image_id": "data_..."}.
# The scientific metadata uses an analysis_id, compatible measurement IDs,
# accepted DataKind values, and supported ScientificObservationKind values
# selected from AgenTEM's actual vocabulary.
```

## Implementation checklist for a coding agent

1. Inspect AgenTEM's current contract, registry, provenance vocabulary, Operator gateway and catalogue; pin the source commit used for compatibility.
2. Create Crystal Resolver's internal contract definitions and explicit catalogue without changing existing numerical APIs.
3. Implement schema validation and registry unit tests, including invalid roles, duplicates, missing outputs, hidden outputs, disabled tools and incorrect input types.
4. Wrap each tool independently. Define stable identifiers and machine-readable result adapters; preserve calibrations, units, masks, uncertainty/quality indicators, database sources and algorithm configuration.
5. Generate the rich internal manifest separately from the minimal flat native-tool JSON Schema.
6. Add a compatibility adapter and tests against AgenTEM's actual `DataKind`, `Modality`, `ScientificObservationKind`, `Primitive`, `DataReference` and `AnalysisResult` classes; do not duplicate or guess their enum values.
7. Test discovery filtering with and without compatible source data; test failure provenance and strict result validation.
8. Keep existing direct Python entry points operational; no implicit import of AgenTEM at Crystal Resolver package import time.

## Merge strategy

First align metadata and registry semantics; then supply optional AgenTEM adapters for native Crystal Resolver objects; finally register Crystal Resolver contracts in AgenTEM's catalogue or through a plugin loader. Resolve collisions through stable names/namespaces and explicit ownership; never silently overwrite contracts. Merge should not require moving the numerical code into AgenTEM. Do not introduce an MCP dependency: the registry is an internal trusted boundary and an MCP transport can be added later if needed.

**Unresolved integration decisions:** canonical stable IDs for each crystallography route; how structure families and calibrated peak/ring data are persisted as durable data products; database/network side-effect policy; exact vocabulary mappings; whether shared contracts should eventually live in a small standalone compatibility package. These require implementation-time review, not assumptions in this document.
