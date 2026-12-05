# Training Memory and Storage Policy

## Goal

Keep training-time working data in RAM and avoid using the SSD as an extension of memory. SSD activity is reserved for durable experience data, model checkpoints, and explicitly requested result artifacts.

Do not introduce temporary memory-mapped arrays, swap-like staging files, per-batch disk reads/writes, or intermediate files whose purpose is to reduce RAM usage. If the available RAM is insufficient, reduce the in-memory working set or batch size and report the requirement; do not silently spill training buffers to disk.

## Storage policy

### Allowed persistent I/O

- Append newly collected experience records to the durable JSONL experience log.
- Read the source experience log for conversion/training.
- Write a completed dataset archive when the pipeline requires a reusable dataset artifact.
- Save model checkpoints, episodic-memory banks, metrics, and explicitly requested CSV results.
- Read existing legacy NPZ or NPY-directory datasets. Legacy NPY directories are loaded into RAM eagerly.

### Disallowed memory-staging I/O

- Temporary `.npy` memmaps for sequence conversion.
- Temporary descriptor memmaps for episodic-memory training.
- Copy-on-write or read-only mapped replay arrays used as RAM substitutes.
- Repeated per-minibatch reads from mapped dataset files.
- Temporary dataset copies or snapshots made solely to give training a stable copy of the experience log, unless a concurrency-safe alternative has been ruled out and the user explicitly approves the extra I/O.

Every new training feature must document its expected persistent reads/writes. Disk traffic and bytes written are part of performance review, alongside RSS, peak RSS, GPU VRAM, and elapsed time.

## Current in-memory data path

### Sequence dataset conversion

`tools/dataset/prepare_sequence_dataset.py` performs two passes over the source JSONL:

1. Validate records and collect compact categorical vocabularies.
2. Parse one record at a time and populate fixed-width NumPy arrays allocated in resident RAM.

Recent-history semantics remain per-maid chronological, with records sharing a game time excluded from each other's history. Compact history summaries are retained in RAM.

The converter writes the completed arrays to the final compressed NPZ artifact once. It does not create a temporary staging directory or temporary NPY files. The optional memory-mappable NPY export was removed from the active converter.

### REINFORCE replay

`tools/training/reinforcement_trainer.py` keeps replay arrays and CPU tensors resident in RAM. Vocabulary remapping and dtype conversion happen for selected minibatches. Only the current minibatch is transferred to the accelerator.

`tools/training/sequence_dataset_io.py` continues to read old NPY-directory datasets for compatibility, but eagerly loads each array into RAM. It does not use `mmap_mode`.

### Episodic-memory descriptors

`tools/training/episodic_memory.py` builds descriptors in bounded CPU batches into one resident RAM array. It does not write a temporary descriptor file.

The trainer calculates normalization statistics in bounded batches over training indices, normalizes the descriptor matrix in place, and uses a dataset subset to select training rows. This avoids both a temporary descriptor file and a second full-size training-subset copy.

## Memory behavior

RAM is the working set, not a disk cache. Reduce peak RAM by:

- Keeping categorical/action arrays in compact integer dtypes until a minibatch is selected.
- Building feature concatenations and one-hot arrays only for the current CPU batch.
- Avoiding full-dataset advanced-indexing copies.
- Reusing arrays and normalizing in place where semantics permit.
- Keeping Python object graphs short-lived; parse JSONL records one at a time.
- Transferring only selected minibatches to GPU VRAM.
- Releasing references to obsolete arrays as soon as their last consumer finishes.

If a complete in-memory working set does not fit, fail clearly before beginning an expensive training pass. Do not fall back to temporary files or memory mapping.

## Native implementation boundary

Do not port PyTorch model training merely to reduce Python overhead. PyTorch already executes tensor kernels and automatic differentiation in native code.

After profiling, Rust or C++ may be considered for CPU-bound JSONL parsing, schema validation, compact feature encoding, and typed batch construction. The native layer must return batches in RAM through a bounded in-process interface. It must not reintroduce disk-backed staging as a memory optimization.

Keep Python/PyTorch responsible for model definitions, losses, optimizers, CUDA execution, checkpoint loading/saving, and orchestration unless measurements show a different bottleneck.

## Compatibility and safety

- Keep the unified movement-and-combat policy as one model.
- Preserve schema fingerprints, vocabulary mappings, rewards, terminal flags, action ordering, and recent-history semantics.
- Continue reading existing NPZ datasets and legacy NPY directories.
- Do not rewrite or delete existing experience logs or model checkpoints as part of this change.
- Do not modify live Minecraft world data or restart a running game during offline memory optimization.
- Test the in-memory implementation against existing fixtures and expected dataset values before applying it.
