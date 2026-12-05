# Training Memory Optimization and Native Boundary

## Goal

Reduce the host RAM and accelerator memory required by training as experience data grows. Keep the unified movement/combat policy and its checkpoint format compatible. Move data-heavy preprocessing into a native component only after profiling identifies the remaining dominant allocations.

## Findings from the current implementation

The following are code-level findings, not measured runtime allocation figures.

### Episodic-memory training

`tools/training/train_episodic_memory.py` previously held several large representations at once:

1. Full descriptor matrix returned by `build_episode_descriptors`.
2. A copied training subset created by NumPy advanced indexing.
3. A second full training matrix created by descriptor normalization.
4. A Torch tensor wrapping that normalized matrix.
5. A list of float32 latent batches followed by a concatenated float32 matrix and a final float16 matrix during export.

The training subset is now normalized in place after the full descriptor matrix is released. Latent export now writes each encoded batch directly into a preallocated float16 array. This avoids the additional full-size normalized copy and the float32 list-plus-concatenate export peak.

The NPZ source and descriptor construction still require substantial host memory. The current implementation also still materializes the complete descriptor matrix before selecting the training split. That is the next host-RAM bottleneck to address.

### REINFORCE training

`tools/training/reinforcement_trainer.py` loaded the dataset into CPU tensors and then copied every tensor to the selected device before slicing minibatches. It now keeps the dataset and advantages on the CPU, creates the epoch permutation on the CPU, and transfers only the current minibatch to the device.

This bounds accelerator memory by minibatch size. It does not yet reduce the full dataset's host-RAM footprint; the complete arrays remain resident for the duration of the run.

### Episodic-memory runtime

`tools/training/memory_conditioning.py` expands the saved latent bank to float32 and creates another array during normalization. Query-time retrieval also creates a full similarity vector per query. These are secondary targets after training input allocations are measured.

## Telemetry

Training logs now include best-effort process RSS and virtual-memory values when `psutil` is installed. If it is unavailable, the host-memory fields report `-1`. CUDA allocator and device metrics remain separate so host RAM, allocated VRAM, and reserved VRAM are not conflated.

## Native implementation boundary

Do not port the neural network training loop first. PyTorch already performs tensor operations and automatic differentiation in native code; replacing Python syntax around those operations would not automatically reduce tensor storage.

The proposed boundary is:

- **Native data layer (Rust candidate):** stream JSONL records, validate schema/version, decode numeric observations, construct compact fixed-width records, build sequence indexes, and provide bounded batch reads. Prefer contiguous typed buffers and memory-mapped or chunked binary storage over per-record object graphs.
- **Python/PyTorch training layer:** retain model definitions, losses, optimizers, CUDA execution, checkpoint loading/saving, and training orchestration.
- **Interop:** begin with a Rust library exposed through a narrow Python extension or C ABI. Keep the interface batch-oriented and typed; do not transfer one Python object per sample. C++/LibTorch remains an option only if later profiling demonstrates that model execution or tensor ownership is the bottleneck.

The native data layer must preserve sample ordering, schema fingerprints, vocabulary mappings, terminal flags, rewards, and recent-history features. Existing JSONL and NPZ data remain readable during migration. No destructive conversion or dataset deletion is part of this work.

## Next phases

1. **Measure:** collect process RSS, peak RSS where available, dataset row counts, array byte sizes, and CUDA allocated/reserved peaks for the same representative training run.
2. **Bound Python allocations:** stream descriptor construction and episodic-memory feature generation in chunks; avoid full-dataset intermediate arrays.
3. **Prototype native ingestion:** implement a Rust batch reader and compare decoded values byte-for-byte or numerically against the Python reference implementation.
4. **Integrate and validate:** run the same train/validation split, sample order, and model settings through both readers. Compare losses, rewards, action distributions, and checkpoint compatibility.
5. **Expand only with evidence:** consider moving feature encoding or search indexing into native code if profiling still identifies them as dominant.

## Safety and compatibility

- Keep the unified movement-and-combat policy as one model.
- Preserve the current checkpoint and feature-schema compatibility rules.
- Keep original JSONL experience data intact.
- Require equivalence tests before replacing the Python reference path.
- Do not change live Minecraft world data or restart a running game as part of offline training-memory optimization.


### Sequence dataset conversion

`tools/dataset/prepare_sequence_dataset.py` previously retained every parsed JSONL record, including decoded observation vectors, categorical terrain/entity identifiers, inventory tuples, and action lists. It then allocated the final dense NumPy arrays while the full parsed record graph was still resident.

The converter now uses two input passes:

1. Validate each record and collect only categorical vocabularies, counts, and the maximum inventory slot.
2. Reparse one record at a time and write it directly into the final typed arrays.

Recent-history features retain the existing per-maid chronological ordering and same-game-time grouping semantics. Only compact 16-value summaries are retained for this history pass, rather than full parsed observations and actions. The converter detects if the input file changes between passes.

This reduces the Python object-graph peak substantially for large JSONL inputs. Large fixed-width output arrays are now staged in temporary memory-mapped files, then compressed into the final NPZ. The converter still retains compact per-record history summaries and maid identifiers in host memory; these remain candidates for a later bounded-memory pass.


### Memory-mapped sequence dataset staging

The sequence converter now creates its large fixed-width output arrays as temporary NumPy memory-mapped files in the output directory. Records are written directly into mapped pages, then the arrays are streamed into the compressed NPZ output. Mappings are flushed and closed before the temporary staging directory is removed. This reduces pressure on the Python heap and allows the operating system to page dataset buffers; it does not reduce the final NPZ size or eliminate disk I/O. The temporary staging directory requires free disk space approximately equal to the uncompressed arrays, in addition to space for the final NPZ while export is in progress.


### Chunked episodic descriptor construction

Episodic descriptor generation now constructs action one-hot features and concatenated descriptors in bounded batches (defaulting to the training batch size) and writes the resulting matrix to a temporary NumPy memory-mapped file. The training split is copied into its existing contiguous training matrix, after which the temporary descriptor mapping is closed and removed. This avoids keeping the full descriptor matrix plus full-size action one-hot and concatenation intermediates resident at the same time. The compressed NPZ source members are still decompressed into host arrays once by NumPy; fully streaming compressed NPZ members would require a different dataset container format and is not claimed by this change.


### Memory-mappable sequence dataset format

The sequence converter now supports an optional directory format:

```powershell
py tools/dataset/prepare_sequence_dataset.py --input combat_action_sequences.jsonl --output-format npy-dir
```

The output is a directory containing one standalone `.npy` file per array. This format is intentionally uncompressed so NumPy can open large arrays with `mmap_mode="r"`; training code can read only the pages needed for each batch. The existing compressed `.npz` output remains the default and retains its existing paths and compatibility.

`tools/training/sequence_dataset_io.py` provides one reader for both formats. The episodic-memory trainer now accepts either an NPZ file or an NPY dataset directory. Directory mappings are closed when the dataset context exits. Small metadata arrays are copied as needed by the current chronological split; large state/action arrays remain mapped while descriptors are built in chunks.

This change does not yet migrate the REINFORCE replay loader. Its current NPZ loading and dtype conversion path remains a separate host-memory target. The NPY directory format also trades compression for lower peak RAM and faster random access, so it requires additional disk space. Existing NPZ datasets are not rewritten or deleted.


### Memory-mapped REINFORCE replay loading

The REINFORCE trainer now opens either legacy NPZ files or the standalone NPY directory format through the shared dataset reader. For NPY directories, arrays remain copy-on-write memory maps for the full training run. CPU tensors reference those mapped arrays; the loader no longer converts every categorical/action array into a full-dataset int64 copy.

Vocabulary remapping is retained as small lookup tables and applied to each selected minibatch. Integer tensors are converted to the policy's required long dtype per batch, and equipment counts are converted to float32 per batch. Only the filtered reward vector and sample-index vector are materialized. Hostile no-op filtering now records the retained row indices instead of copying every dataset array.

The NPY directory format is therefore the recommended input for large REINFORCE runs. Legacy NPZ remains supported, but NumPy must still decompress each accessed member into host memory. Episodic-memory conditioning may materialize selected state rows while building its memory features; that conditional path remains a separate optimization target.
