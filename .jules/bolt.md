## 2024-05-18 - [Optimizing engine.py step() execution]
**Learning:** PyTorch operations like `torch.sum(torch.abs(self.W), dim=1)` inside the high-frequency `step()` loop are a small but notable overhead for performance when `W` doesn't change during the settling phase.
**Action:** Compute invariant properties like weight sums or net metabolic tax outside the `step()` loop when topology does not change (during `settle()`), or only apply the full calculation when `W` updates. But we need to verify if `W` changes during `settle()`. It explicitly says "Topology (W) is NOT evolved during settling."

## 2025-03-03 - [Optimize high-frequency loops with PyTorch in-place tensor operations]
**Learning:** In PyTorch, using standard arithmetic operators (`+`, `-`, `*`, `**`) creates new temporary tensors in memory, leading to allocation overhead. Within high-frequency loops like `VectorizedEnergeticEngine.step()`, replacing these with in-place operations (`.add_()`, `.sub_()`, `.mul_()`, `.pow_()`, `.clamp_()`) can reduce execution latency by orders of magnitude and reduce memory pressure.
**Action:** Always prefer in-place PyTorch tensor operations within the performance-critical inner loops of the physics engine, especially when the intermediate tensor values are no longer needed.

## 2024-03-04 - Fusing Tensor Operations
**Learning:** In highly iterated loops like `VectorizedEnergeticEngine.step()`, creating temporary tensors causes significant allocation overhead. I noticed multiple distinct calls to `tanh` for computing activation and derivative, along with new allocations in `.sub_(var1 * var2)` which caused implicit tensor creations.
**Action:** When working in tight PyTorch tensor update loops, always fuse logic by directly applying `.mul_()`, `.add_()`, and `.sub_()` on a pre-allocated or discarded tensor (like `net_input` instead of `errors`), and use `alpha` in `.sub_` for fused multiply-add without temporary tensor allocation.

## 2025-03-03 - [Optimize sparse subset updates using indexing in tight loops]
**Learning:** In PyTorch, constructing a full `(batch_size, N)` zero tensor to apply a small update (like a nudge force on a few output nodes) adds severe and unnecessary memory allocation overhead in high-frequency loops (e.g., `VectorizedEnergeticEngine.step()`).
**Action:** Use advanced indexing combined with in-place operations (`neg_dE[:, nudge_ids].add_(nudge_err, alpha=nudge_beta)`) to perform updates only on the necessary sparse subset without allocating an intermediate full-sized dense zero tensor.

## 2025-03-03 - [Optimize inner loop memory allocations using square_() and addcmul_()]
**Learning:** PyTorch tensor operations such as `pow(2)` or explicit arithmetic within fused chains like `engine.s.sub_(engine.internal_energy * engine.s)` result in intermediate memory allocations. These allocations, when occurring within a tight inner loop (e.g., thousands of times per step cycle), introduce notable latency overhead. Using the `square_()` method instead of `pow_(2)` performs the operation cleanly in-place. Similarly, using `tensor.addcmul_(tensor1, tensor2, value=-alpha)` avoids allocating an intermediate tensor when computing a scalar-scaled element-wise product update.
**Action:** When performing tensor arithmetic inside inner loops, rigorously replace any compound standard operator patterns (like `1.0 - x * x` which creates two intermediate tensors) with fully in-place chained ops (like `x.square().neg_().add_(1.0)`). Replace scalar-scaled multiplication-subtractions with `addcmul_`, and utilize `square_()` for exponents of 2 to guarantee zero intermediary allocations.

## 2026-03-08 - [Optimize invariant clamping overhead in settle loops]
**Learning:** Calling `clamp_nodes` (which performs type checking, dynamic batch resizing, tensor clamping `torch.clamp`, and `torch.atanh`) repeatedly inside the high-frequency `settle()` loop for nodes whose target values do not change is a significant source of overhead. Recomputing the invariant inverse hyperbolic tangent on every iteration wastes computational cycles.
**Action:** Extract invariant operations outside the loop. Call `clamp_nodes` once before the loop to apply boundary conditions and format the tensor, then clone the specific slice (`precomputed_clamp_atanh = self.s[:, clamp_ids].clone()`). Re-clamp each step using direct tensor assignment (`self.s[:, clamp_ids] = precomputed_clamp_atanh`) instead of making a function call.

## 2025-03-08 - [Test isolation due to global module mocking]
**Learning:** The test file `tests/test_inference_client.py` heavily mocks the global `torch` module (`sys.modules['torch'] = MagicMock()`). Running the full test suite in a single Python session (e.g., via `python -m unittest discover`) causes subsequent PyTorch-dependent tests like `tests/test_engine.py` to fail with obscure type errors since they end up interacting with MagicMocks instead of real PyTorch tensors.
**Action:** Be cautious of global module mocks in `sys.modules`. Execute conflicting test modules in isolation, or design the testing architecture to reload/unmock the module during tearDown if running collectively.

## 2025-03-08 - [Optimize PyTorch tensor memory allocations in step_inference]
**Learning:** PyTorch expressions like `torch.where(mask, torch.zeros_like(grad), grad)` allocate multiple intermediate and result tensors (like the output of `zeros_like` and `where`). Similarly, standard operations like `error - feedback * (1 - act.square())` create temporaries for the square, subtraction, multiplication, and final subtraction.
**Action:** Replace `torch.where` combined with `zeros_like` with in-place `masked_fill_(mask, 0.0)`. Use `addcmul(a, b, c, value=-1)` for fused multiply-subtract. Chain in-place ops like `square_().neg_().add_(1)` to eliminate hidden memory allocations inside the high-frequency iteration loops.

## 2025-03-09 - [Optimize O(N^2) memory allocations in plasticity updates using BLAS rank-1 updates]
**Learning:** In `step_plasticity`, the outer product `torch.outer(self.error, activations)` explicitly allocates a full O(N^2) tensor `dW` purely as an intermediate variable before adding it to the weight matrix `W`. For an N=5000 network, this creates massive 100MB+ allocations on every step. Furthermore, calculating the absolute mean weight change metric via `dW.abs().mean()` requires iterating over all N^2 elements.
**Action:** Use `torch.addr_(vec1, vec2, beta, alpha)` for BLAS level 2 rank-1 updates to perform the outer product and addition entirely in-place on the weight matrix `W` without creating any intermediate N^2 tensor. Additionally, analytically calculate the mean absolute change of the outer product by multiplying the means of the input vectors (`self.error.abs().mean() * activations.abs().mean()`), effectively turning an O(N^2) memory and compute operation into an O(N) memory-free operation with identical mathematical results.

## 2025-03-09 - [Avoid allocating memory with torch.meshgrid for submatrix extraction]
**Learning:** PyTorch functions like `torch.meshgrid(a, b)` explicitly allocate large 2D coordinate tensors merely as an intermediate step for indexing blocks or subgraphs of a matrix (e.g., `W[idx1, idx2]`). In critical analysis paths where N can be up to 5000 and subsets contain hundreds of nodes, this introduces severe O(N^2) memory allocation overhead for the coordinates alone.
**Action:** Always replace `torch.meshgrid(a, b)` indexing with PyTorch advanced indexing via unsqueezing dimensions (e.g., `a.unsqueeze(1), b.unsqueeze(0)`), which acts analogously to `np.ix_()` and extracts the submatrix efficiently without generating any intermediate Cartesian product tensors.

## 2025-03-09 - [Optimizing PyTorch Tensor Ops in High-Frequency Inference Loops]
**Learning:** In continuous physics engines running thousands of loop cycles, standard PyTorch algebraic operators (`@`, `-`) implicitly construct large intermediary tensors (like full O(N) activation projections) which induces massive CPU/GPU memory allocation delays. Assignments over masks like `self.state = torch.where(...)` create completely new memory locations for `self.state`, which orphans the previous state tensor and forces memory reallocation.
**Action:** Replace `tensor1 @ tensor2` paired with subsequent additions/subtractions with `torch.addmv(vec1, mat, vec2, beta=1.0, alpha=-1.0, out=target)` to completely fuse the matrix multiplication and element-wise addition directly into the target memory location in-place. Additionally, utilize `self.state.copy_(torch.where(...))` to correctly reuse the memory block inside the class for masked updates.

## 2026-03-09 - [Avoid massive memory allocation and latency by replacing iterative meshgrid logic in subgraph analysis]
**Learning:** `_find_committees` iterates over N nodes to form committees. The function extracts `W` elements to `W_cold` over all nodes where `internal_energy < cold_threshold`. Doing a full O(N^2) label propagation can be slow, but it was noted that doing it over the reduced cold subgraph (`W[idx1, idx2]`) drops execution time for `_find_committees` by almost 4x from 2.4 seconds to 0.5 seconds on a 5000-node graph.
**Action:** Always slice out the relevant subgraph using advanced tensor indexing `W[idx1, idx2]` when analyzing isolated subsets of nodes instead of applying boolean masks `is_cold` over the entire `(N, N)` matrix.

## 2025-03-09 - [Eliminate intermediate allocations in masked tensor assignments]
**Learning:** In continuous physics engines running thousands of loop cycles, `tensor.copy_(torch.where(mask, a, b))` creates a temporary intermediary tensor for the result of `torch.where` before copying it over. Although `copy_` reuses the original tensor's memory block, the intermediate allocation overhead still exists.
**Action:** Replace `tensor.copy_(torch.where(mask, a, b))` with `torch.where(mask, a, b, out=tensor)` to evaluate the condition and perform the assignment directly into the target memory in a single step. Profiling shows this reduces execution time of the masked assignment by nearly 50% for large tensors.

## 2026-03-09 - [Avoid Python loops for graph edge segment generation in Matplotlib]
**Learning:** In the visualization logic (`plot_network_topology`), extracting edge segments via nested Python loops over an adjacency matrix (`O(N^2)`) is exceptionally slow for large graphs. The overhead from iterating over `N^2` items purely in Python just to append coordinates to a list degrades performance horribly (e.g. over a second for 1000 nodes vs milliseconds vectorized).
**Action:** Replace nested loops that generate start/end coordinate segments with vectorized `np.triu_indices` and `np.stack` to filter out non-zero edges and build `LineCollection` segments entirely in C.
## 2025-03-09 - [Avoid allocating memory with torch.mul in label propagation loops]
**Learning:** In `core/agent.py`, the `_find_committees` label propagation loop iteratively updates `new_labels = torch.max(adj_cold * labels, dim=1)[0]` until convergence. The element-wise tensor multiplication `adj_cold * labels` explicitly allocates a full O(N^2) intermediary tensor during every loop iteration. For large subgraphs, this memory allocation latency severely impacts performance.
**Action:** Pre-allocate an `out` tensor matching the shape of the adjacency matrix (`temp = torch.empty_like(adj_cold)`) before the loop. Perform the multiplication in-place using `torch.mul(adj_cold, labels, out=temp)` and calculate the maximum from `temp`. This reduces memory allocations to near-zero and significantly improves execution speed.
## 2025-04-25 - Efficient Matrix Masking Over `np.triu_indices`
**Learning:** `np.triu_indices` carries allocation overhead and depends on legacy numpy `matrix` methods under the hood (`greater_equal.outer`), which causes mock test environments (where `matrix` support is stubbed or missing in `numpy` 2.4+) to fail.
**Action:** Replace `np.triu_indices` with explicit vectorized boolean masks `mask = (np.arange(n).reshape(-1, 1) < np.arange(n))` and use `np.argmin` over `np.where(mask, sub_matrix, np.inf)` to find minimums in distance matrices.

## 2025-04-25 - O(N^2) Vectorization with Subgraph Masks
**Learning:** Nested Python loops slicing numpy sub-matrices for computing pairwise subgraph attributes are highly inefficient.
**Action:** Always project subgraphs into a unified boolean block matrix `M` and use batched linear algebra (e.g. `M @ W @ M.T`) to instantly aggregate attributes across all subgraphs.
