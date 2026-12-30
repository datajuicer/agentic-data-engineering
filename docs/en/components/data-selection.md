# Data Selection task

[Components](README.md)

## Inputs and modifiable surface

The task fixes the training source, tokenizer/model, prompt protocol, pool size and requested selection size. `fixed_pool.py` builds the candidate inventory and training records from the configured OpenThoughts JSONL; it verifies the declared source-row count and applies the native prompt/token-length contract. The Builder changes `selection.py` and explains it in `design.md`; changing the model, evaluation split or training recipe is outside this proposal surface.

Set optional `task.data.fixed_training_data_sha256` to the SHA-256 of the source
JSONL bytes (for example, from `sha256sum /path/to/pool.jsonl`) to use the same
pool across runs. The Builder input package, pool materializer, and final
training binding check the expected source version when a pin is set. The measured digest is recorded in
`candidate_pool.stats` in the realization report and is carried into the Engine
training binding. Existing configs can omit the pin. A changed source at the same
path then rebuilds the cache on the next materialization; pin the digest for
comparisons that require a stable pool across materializations.

Pool cache keys also include the tokenizer files and chat templates for the
supported local fast tokenizer layouts. Updating those files in place triggers
a rebuild. Configurations outside these local layouts compile the pool each
time so cached token counts do not depend on unresolved tokenizer files.
For the same local tokenizer layouts, the resolved SFT prompt contract and
candidate pool record the tokenizer file digest. Binding checks that the
pool used the resolved tokenizer. Training checks the source and, when model
staging is enabled, the copy on each scheduled worker. Existing resolved
contracts without this digest still follow the original prompt checks.
The process caches up to eight pool versions and 256 MiB of inventory and
training records, evicting the least recently used versions as needed. A
single pool above the byte limit is still compiled and returned on request.
Concurrent requests in the same process share an in-progress build for the
same cache key, including oversized pools. Failed builds do not enter the
cache and can be retried.

The deterministic random baseline scans the same physical JSONL records as
the pool materializer. Blank lines do not take up a selection slot. Candidate
IDs retain their source line positions, and the baseline verifies the row
count and configured source pin before emitting a selection script.

New Engine bindings include the byte digests of the objects used for training
handoff. The Engine verifies the compiled selector, inventory and training pool
before running bootstrap selection. Bootstrap publication records the exact
bytes accepted by the object store, including an existing equivalent JSON file
reused on retry. Both finalization paths verify the selected examples, dataset
descriptor and selection result before localizing the training inputs. At
launch, training uses a verified copy of the selected data and descriptor in
the shared runtime directory for the duration of the attempt.
The Engine also checks that `dataset_info.json` resolves the
single requested dataset name to the bound local data file, with the ADE
ShareGPT fields and the full training split in selection order. Dataset
`num_samples`, recipe `max_samples`, and nonzero `val_size` would change these
rows. A recipe `tokenized_path` can load an earlier pack. ADE checks the recipe
during compilation and before training. The canonical SFT loader uses one
unpacked sequence per selected example, with `streaming`, `packing`, and
`neat_packing` disabled. The training DataLoader keeps the final partial
batch. ADE rejects recipes that enable `dataloader_drop_last` during
compilation and launch validation. Previously persisted bindings can still omit
the digests.

Training uses the same 16,384-token cutoff as candidate preparation. The Engine
checks the persisted cutoff before staging. Leave `ignore_pad_token_for_loss`
enabled (the LlamaFactory default) so padding added by the training collator does
not become an additional supervised target.
Training uses the same fast tokenizer and `<think>`, `</think>` special tokens
as candidate preparation. Recipes cannot split special tokens, add regular
tokens, or replace the registered thinking tokens through a separate tokenizer
configuration. The Engine normalizes the thinking tokens to the comma-separated
form LlamaFactory expects. Older requests that omit the setting use the same
canonical pair.

For distributed SFT, the configured batch size applies to each worker.
ADE checks the worker count and selected row count at compilation and launch.
Use an inline `accelerator_config` mapping if overriding Accelerate defaults.
`split_batches` must be off so the save and update schedule matches the
loader. Choose a selection size and per-worker batch size that give each
rank the same number of batches. A partial batch is supported when every
rank still gets the same number of batches and the recipe sets
`even_batches: false` with batch dispatch disabled. This keeps every selected
row in the epoch exactly once.

The Engine also checks the persisted `max_steps` against the complete-epoch
boundary for the bound row count, launch worker count, and gradient
accumulation. It rejects stale budgets before staging the data. The same
per-epoch step count determines checkpoint intervals and the final checkpoint.

The launcher applies the Engine's runtime overrides to the parsed recipe that
passed validation, then writes a new YAML mapping. Quoted keys, comments and
layout do not affect those overrides. The contract still identifies the exact
original recipe bytes, and later edits to the source file cannot change the
launched configuration.

The selector's returned ID order is the order of the materialized training
records. New selection results record `ordered_rows_sha256` over each ID paired
with its training record in that order. Both the Controller's final binding
and the Engine's bootstrap publication check this receipt before publishing
the SFT inputs. `selected_groups` records canonical group membership, and its
positions may differ from `selected_ids`. Older realizations without an ordered
receipt remain readable. Retrying an identical bootstrap selection preserves
an already-published legacy selection file.
When an ordered receipt is part of a byte-verified binding, SFT uses its
validated row count for checkpoint scheduling. Legacy bindings can still
count the rows directly in the training file.

The required entry point is:

```text
async def select_trajectories(candidate_inventory, select_size, judge)
```

It returns the selected trajectory IDs. IDs must belong to the provided inventory and satisfy the requested selection contract. The source contract restricts executable structure and imports; use the inventory actually materialized in the Agent input rather than inventing IDs or loading a private dataset path.

## Implementation flow

The role contract checks the delivery; `compiler.py` creates the task artifact. `SelectionRealizer` executes the canonical selector against frozen inputs, with the configured Judge capability, and publishes selection evidence and final binding. Builder reflection reads realization feedback before finalization. The Engine binder creates the SFT dataset/input references; `SFTExecutor` and LlamaFactory train/evaluate them. Control admits evidence and sends it to the staged Analyzer.

Outputs include accepted selection code, realized selected IDs, selection/training summaries, prompt-contract evidence and evaluation results. The Trial Record retains the accepted artifact and `realization/final-realization.json`; packaged Engine evidence supplies the Analyzer view.

When the Trial publishes the full candidate audit, the Analyzer package
includes a compact index for verified lookup by candidate record ID. The
candidate JSONL stays in Engine storage and is referenced by the Analyzer.
Use `python -m ade.tasks.data_selection.candidate_lookup --experiment input/experiment --record-id <id>`
to read specific candidates in the Attempt. Pass `--manifest-sha256` when a
review queue already pins the Analyzer manifest. For several pages from the
same package, open `open_candidate_lookup(experiment_root, manifest_sha256=pin)`
once and call the yielded reader with each page's IDs. The reader checks the
index once and verifies the requested row bytes on every read. Historic
packages use a verified scan of the same declared file for each request.

## Configure and use

The formal task uses a 3,840-row mixed pool and selects 384 rows. Math/code variants share the pool and differ in evaluation. Prepare inputs via [data preparation](../data-preparation.md), then inspect the real baseline configuration in the full environment:

```bash
ade experiment inspect configs/experiments/openthoughts-math-sft-data-selection-baseline-formal.yaml --deployment configs/deployments/local.yaml --run-id selection-inspect
```

The command reads inputs but starts no training. Use [operations](../operations.md) to launch baseline and search. For a fully local executable example of selector delivery and realization, use [CPU demo](../cpu-demo.md); its single synthetic row is not the formal training pool.

## Diagnose

A pool-size mismatch requires correcting the prepared source/config binding. Unknown or duplicate IDs and wrong selection count require fixing the proposal. A disabled-Judge error means the proposal called a capability unavailable in its task. Check realization feedback before investigating training. Training/metric failures after artifact acceptance belong to [Engine](engine.md) and [evaluation](evaluation-analysis.md).

## Implementation entry points

| Source | Responsibility |
| --- | --- |
| [ade/tasks/data_selection/plugin.py](../../../ade/tasks/data_selection/plugin.py) | Task registration and hooks |
| [ade/tasks/data_selection/fixed_pool.py](../../../ade/tasks/data_selection/fixed_pool.py) | Candidate inventory and prompt-length binding |
| [ade/tasks/data_selection/role_contracts.py](../../../ade/tasks/data_selection/role_contracts.py) | Role delivery contract |
| [ade/tasks/data_selection/selection_contract.py](../../../ade/tasks/data_selection/selection_contract.py) | Restricted selector source |
| [ade/tasks/data_selection/selection_runtime.py](../../../ade/tasks/data_selection/selection_runtime.py) | Selector execution and result checks |
| [ade/tasks/data_selection/realizer.py](../../../ade/tasks/data_selection/realizer.py) | Realization and publication |
| [ade/tasks/data_selection/engine_binding.py](../../../ade/tasks/data_selection/engine_binding.py) | Artifact-to-SFT binding |
