# NumericBridge workflow

## Stages and handoffs

Load only the active guide. Each guide owns its commands and evidence requirements.

- [Request](request.md) and [setup through comparison](stage-setup-compare.md)
- [Diagnosis, repair and operator optimization](stage-diagnose-repair.md)
- [Local delivery](stage-deliver-contribute.md) and [optional contribution](stage-contribute.md)

```xml
<workflow_rules>
  <scope>Keep standard A/B cases open until the original supported workload yields pass or gap under the frozen criterion. Reuse grants and verified evidence. Track every job to terminal status.</scope>
  <checkpoint file="case-state.json">Save on stage changes, job launch or exit, new evidence and before replying. Validate with case_state.py check --state case-state.json --request request.json.</checkpoint>
  <resume>Validate first, reconcile jobs and inspect the bound plan with workflow.py status --summary. Ask only for missing decisions or grants. Stop at validated done.</resume>
</workflow_rules>
```

## Request

```xml
<stage id="request">
  <action>Confirm missing scope or grants and bootstrap the case.</action>
  <route to="community_lookup"/>
</stage>
```

## Route community results

```xml
<stage id="community_lookup">
  <action tool="search_community">Save community-search.json and inspect known defects. Continue on outage or no match.</action>
  <route to="environment"/>
</stage>
```

## Prepare the environment

```xml
<stage id="environment">
  <action>Prepare authorized sides in parallel. Verify parity and bind the plan before capture.</action>
  <route to="comparison"/>
</stage>
```

## Run the comparison

```xml
<stage id="comparison">
  <action>Run independent captures concurrently. Judge coverage, exact checks and repeat noise with acceptance.py.</action>
  <route when="pass or gap on unchanged original workload with no named defect" to="delivery"/>
  <route when="pass or gap on candidate or named defect" to="repair"/>
  <route when="fail with explicit standalone measure_only and no completion_goal" to="delivery"/>
  <route when="fail otherwise" to="diagnosis"/>
  <route when="noise_limited">Stabilize nondeterminism and recompare.</route>
  <route when="incomplete">Recover missing coverage and recompare.</route>
</stage>
```

## Diagnose a difference

```xml
<stage id="diagnosis">
  <action>Follow diagnosis_state.py start or record --next. Use next for full detail. Localize from coarse boundaries before fine-grained capture.</action>
  <route when="recompare" to="comparison"/>
  <route when="repair" to="repair"/>
  <route when="localized operator eligible under operator_verdict.py" to="operator_optimization"/>
  <route when="stop" to="delivery"/>
</stage>
```

## Repair and verify

```xml
<stage id="repair">
  <action>Verify the smallest focused fix, then retest the frozen original workload.</action>
  <route when="candidate ready" to="comparison"/>
  <route when="completion gate passed for exact final change" to="delivery"/>
  <route when="retest fails with untried check" to="diagnosis"/>
  <route when="blocked" to="delivery"/>
</stage>
```

## Precision optimization

```xml
<stage id="operator_optimization">
  <action>Compare against FP64 with paired timing.</action>
  <route when="kept variant ready for original-workload verification" to="comparison"/>
  <route when="unexplained failure remains" to="diagnosis"/>
  <route when="round complete or optional" to="delivery"/>
</stage>
```

## Local delivery

```xml
<stage id="delivery">
  <action>Reconcile jobs, audit any diagnosis, write the local report and validate the checkpoint.</action>
  <route when="complete and (community review requested or sharing authorized)" to="community_contribution"/>
  <route when="complete and local only">Set done and next_action=null.</route>
</stage>
```

## Community contribution

Read the [contribution guide](stage-contribute.md) before preparing a draft.

```xml
<stage id="community_contribution">
  <action>Validate local completion, privacy and consent. Submit only to NumericBridge intake.</action>
  <route when="received or resolved locally">Set done and next_action=null.</route>
</stage>
```
