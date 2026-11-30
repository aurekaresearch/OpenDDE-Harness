# Protea project memory

Protea runs inside the Harness process. It stores observations and extracted memories in a project archive and supports recall by text, protein sequence, and structure. The Harness adapter supplies separate user and agent identities within each project.

## Enable and check memory

Install the [Harness from source](../../../README.md#run-this-branch-from-source). On Apple Silicon macOS and x86-64 Linux, `uv sync --locked` downloads a prebuilt `protea-mv2` wheel from the public [`FarmerTao/protea`](https://github.com/FarmerTao/protea/releases) GitHub Release. Other platforms build from the pinned Rust source tag in that repository and require a compatible build toolchain.

The default memory backend is `protea`, displayed as **Portkey (Protea)**. The default project is `default`. To use a named project, merge these fields into your existing `~/.opendde_harness/config.json`:

```json
{
  "memory": { "backend": "protea" },
  "plugins": {
    "config": {
      "protea": { "project_id": "my-project" }
    }
  }
}
```

Run this from the checkout:

```bash
uv run ddeharness doctor
```

Look for `Runtime:    embedded Protea / MV2` and the archive directory. Doctor checks runtime availability without opening the archive. When the backend writes memory, the project file lives at `<workspace>/.protea/<project_id>/memory.mv2`. Existing EverOS data requires a separate migration to appear in Protea.

## Configure recall on the controller

The controller is the host running the Harness client and its design workers. Configure the resources for the kinds of recall you use.

| Recall input | Controller setup |
| --- | --- |
| Text | To use a provisioned BGE embedding model, set `plugins.config.protea.model_dir` to its local directory. |
| Protein sequence | Install MMseqs2 and make `mmseqs` available on the worker's `PATH`, or set `PROTEA_MMSEQS` to the executable path. |
| Protein structure | Install Foldseek and make `foldseek` available on the worker's `PATH`, or set `PROTEA_FOLDSEEK` to the executable path. |

For remote compute, copy or mount structure files onto the controller at paths accessible to the worker. The workspace is an allowed artifact root. Add other controller-readable directories to the `plugins.config.protea.artifact_roots` array when needed.

## Verify extraction after a run

An observation count tells you how much input was recorded. To check whether extraction produced reusable agent cases, inspect the agent case count and each extraction job's `needs_attention` flag. Native extraction uses zero transport retries by default and can request one schema correction.

The [Harness adapter](../../plugin/memory/protea/backend.py) opens the [native archive](archive.py). The [retrieval implementations](retrieval/) handle sequence and structure search.
