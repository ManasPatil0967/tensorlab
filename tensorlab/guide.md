# TensorLab
@subtitle Build your own differentiable tensor library in modern C++
@subtitle Project workbook | Student specification | CPU-first

## What you are building, and what you are not
Implement a small eager-mode tensor engine inspired by PyTorch's mathematical abstractions. The engine must own contiguous row-major float64 arrays, compute operators, record a directed acyclic computational graph, propagate gradients, and train a small network. Write your own operator kernels. The standard library is allowed; Eigen, BLAS, libtorch and other tensor libraries are not permitted inside the core exercise. Use actual PyTorch externally as an independent oracle. Later, compare against BLAS or PyTorch as a performance reference, not as a replacement for your implementation.

Scope is deliberately narrow: one CPU device, positive extents, rank-zero scalar, no zero-length arrays, rank-2 matrix multiplication, general right-aligned broadcasting for elementwise add/multiply, all-element sum/mean, copying reshape, ReLU, stable mean cross-entropy from logits, valid NCHW/OIHW conv2d, SGD and Adam. No implicit dtype conversion, Python bindings, arbitrary views, in-place operators, graph mutation, automatic batching, second-order gradients, distributed training, or production-quality memory allocator. CUDA is an optional extension. Your library's public API is a contract, not a claim of PyTorch compatibility.

### The study rule
Try a milestone before reading its reference code. For each operation, derive the indexing and the vector-Jacobian product (VJP), write a tiny example by hand, implement it, run tests, add at least two adversarial tests of your own, and explain complexity. When a test fails, diagnose rather than replacing the implementation with the solution. Keep a journal of bugs and benchmark surprises. Do not optimise prematurely.

### Directory map
`tensor.hpp` is the common public interface. `starter/tensor.cpp` compiles but contains TODOs; implement it. `tests/tests.cpp` contains five milestone test groups, not a complete correctness proof. `reference/tensor.cpp` is the complete educational solution: avoid opening until you have made your own attempt. `tools/train.cpp` trains a small nonlinear classifier; `tools/oracle.cpp` emits deterministic results for independent comparison; `tools/compare_torch.py` checks them with PyTorch. `tools/gemm.cpp` benchmarks three matrix-multiplication loop orders. The companion handbook and labs cover the systems concepts used here.

```
cmake -S tensorlab -B build/tensor -DCMAKE_BUILD_TYPE=Debug
cmake --build build/tensor -j
./build/tensor/test_starter 1
ctest --test-dir build/tensor -R starter_stage1 --output-on-failure
ctest --test-dir build/tensor -R reference --output-on-failure
# Reference tests run immediately; starter tests fail by design.
```

@page
# Milestone 1 / Storage, indexing and ownership
## Specification
Define a Node with shape, contiguous values, gradient vector, requires-grad flag, and (later) parent edges and backward function. A Tensor is a lightweight shared handle to a Node. Copies of Tensor handles share values and gradients; copying a handle does not copy its data. A new Tensor from shape and data owns independent storage. Scalar shape {} has one element. Shape extents must be positive; reject overflow before allocation. Reject mismatched data size. A non-grad tensor has an empty gradient vector; a grad leaf has zero-initialized gradient storage. `set_data` may update leaves only between complete forward/backward iterations; it is not a general in-place operator. No live graph may refer to a parameter being updated. This version does not enforce graph version counters, so violating the contract can yield wrong gradients.

## Derivation: row-major strides
For rank r and shape s, stride at dimension j is the product of extents after j. Stride at the last dimension is 1. An index vector i maps to offset sum_j i_j*stride_j. For shape [2,3,4], strides [12,4,1], index [1,0,2] maps to 14. To invert a flat offset k, coordinate j = floor(k/stride_j) mod s_j. Derive why this is the mixed-radix representation. Use size_t consistently, but check underflow and multiplication explicitly. Empty product equals 1. The constructor should validate size before allocating gradient buffers.

## Implementation tasks
1. Implement checked `numel`, `strides`, constructor and accessors. 2. Implement `zeros` and deterministic `randn(shape, seed)`; distribution details may differ across standard libraries. 3. Implement `zero_grad`, `set_data`, leaf status. 4. Verify that a copied handle shares the same storage, while a newly constructed tensor does not. 5. Write a private helper for flat indexing and coordinate conversion; validate coordinates if exposed publicly.

### Worked trace
```
Tensor a({2,3}, {1,2,3,4,5,6}, true);
Tensor b=a; // shared handle
b.set_data({10,20,30,40,50,60});
// a.data()[4] == 50; a.grad() initially six zeros
```
Do not keep `data()` or `grad()` references across a mutation; vector allocation may change. `requires_grad` says whether gradients should be tracked, not whether data is mutable. The eventual graph holds shared parents; never capture the output in its own backward closure.

## Acceptance gate and independent exercises
Run `test_starter 1`. Add tests for a scalar, rank-5 shape, large overflow and a constructor mismatch. Draw an ownership diagram for two handles sharing one node and for two independently allocated tensors. Explain the difference between vector reserve and resize, and why a view would need additional lifetime rules. Suggested time: 2–3 sessions.

@page
# Milestone 2 / Tensor operators and broadcasting
## Derive the broadcasting algorithm
Right-align shapes; at each dimension accept equal extents or an extent of 1 on either side. A missing leading extent behaves as 1. Output extent is the larger extent. With positive extents this rule is unambiguous. Reject mismatches. For output coordinate i, input coordinate at dimension j is 0 if that input extent is 1, otherwise the aligned output coordinate. Use input strides to compute offsets. Do not physically repeat input values to implement broadcasting.

Example: A shape [2,1] with values [10,20] plus B shape [3] with values [1,2,3] gives shape [2,3], flat values [11,12,13,21,22,23]. For output coordinate [1,2], A reads offset 1 and B reads offset 2. Scalar shape {} maps every output coordinate to offset 0. You may precompute per-output offset maps for clarity (O(output size) extra memory); later optimise by computing offsets incrementally.

## Operator contracts and costs
Addition and multiplication: arbitrary broadcastable positive shapes, O(output numel) element arithmetic plus indexing overhead. Reshape: equal element count, copying in v1, O(n) storage/time. Sum and mean: scalar result {}, O(n). Matmul: A[M,K], B[K,N], output [M,N], O(MKN) arithmetic, O(MN) output space. Do not implement rank promotion or batched matmul in this version. Check rank and inner dimensions before indexing. Start with i-j-k loop and compare with i-k-j only after testing.

```
Tensor a({2,3},{1,2,3,4,5,6});
Tensor w({3,2},{1,0,0,1,1,1});
// matmul(a,w) -> [4,5; 10,11]
// sum(a) = 21; mean(a) = 3.5
```

## Exercises and tests
Implement broadcasting once as a shared helper rather than duplicating shape logic across add/multiply. Test rank mismatch and three-way chained broadcasting. Test a 1x1 matrix, non-square multiplication, identity and all-zero matrices. Check the distributive law within floating tolerance and reshape round-trip. For random tiny shapes, compare the results to an explicit nested-loop Python reference. Never silently truncate a shape mismatch. Run `test_starter 2`. Suggested time: 3 sessions.

## Design review questions
Can you avoid allocating an offset map per operand? When would a contiguous fast path be useful? Why is `reshape` a copy here rather than a view? How would you extend the interface to support transposed matrices without breaking operator correctness?

@page
# Milestone 3 / Reverse-mode automatic differentiation
## Begin with scalar autodiff
Before modifying tensor operators, implement a miniature scalar Value on paper or in a separate file. Every Value stores a number, gradient, parent handles and local derivative rule. For z=x*y, incoming gradient g=dL/dz contributes g*y to x and g*x to y. For z=x+y, it contributes g to both. If x appears twice, both contributions are required. Let x=3 and y=x*x+x. Forward y=12. Reverse dL/dy=1; multiplication contributes 3+3 and addition contributes 1; total dx=7. A visited set prevents running a node's local VJP twice, not adding contributions from two edges.

## The graph algorithm
Edges point from an output node to its operands. Traverse reachable grad-requiring nodes in postorder with a visited set keyed by node identity. Postorder is a topological ordering from inputs to outputs; reverse it to process outputs before inputs. First reset gradients of non-leaf nodes, leaving leaf gradients intact to implement accumulation across backward calls. Seed the loss gradient with 1 (the API accepts one-element losses). For each node in reverse order, apply its local VJP once using the full accumulated incoming gradient. Leaves have no VJP. Repeated backward on the same unchanged graph should add to leaf gradients, not carry stale intermediate gradients. Explicit zero_grad clears leaves between iterations. Reject backward on non-grad or multi-element output. Use iterative DFS or document a recursion-depth limit.

### VJP reference table
- z=a+b: da += g, db += g, reduced along broadcast dimensions.
- z=a*b: da += g*b, db += g*a, using saved forward values.
- z=sum(a): da_i += g for every element.
- z=mean(a): da_i += g/n.
- z=reshape(a): da += flat g in original storage order.
- C=AB: dA=G B^T, dB=A^T G. Derive from dC_ij/dA_ik=B_kj.
- ReLU: da_i += g_i if a_i>0; choose 0 at a_i=0.

For broadcasting, each output index contributes to its mapped input offset. This scatter-add implements reduction automatically. In A[2,3]+b[3], dL/db is the sum of two rows of G. For a scalar multiplied across the matrix, its gradient sums over all output elements. Do not merely copy G into a smaller gradient buffer.

## Ownership and mutation
An output owns parent handles and a closure that captures parents or saved immutable values, not itself. A shared_ptr cycle prevents deallocation. A graph can share subgraphs: a tree-based backward traversal may double-count if it propagates partial gradients repeatedly. Test a diamond graph. This engine intentionally permits leaf updates only when no existing graph is reused; production engines track mutation versions and save necessary tensors. Do not use this implementation as a production autodiff engine.

## Acceptance gate
Run `test_starter 3`. Add diamond graph L=(x*x)+(x*x) with a shared intermediate u=x*x, L=u+u; expected gradient 4x. Test multiple leaves, non-grad inputs, repeated backward and zeroing. Run a finite-difference sweep for smooth functions. Explain why gradient accumulation happens at leaf parameters, and why an optimizer must not mutate a live graph before backward. Suggested time: 4 sessions.

@page
# Milestone 4 / Neural network primitives
## A linear layer and activation
For batch X[B,D], weight W[D,H], bias b[H], output H=XW+b[B,H]. Here bias is broadcast over B. ReLU preserves shape, suppresses negative values and has derivative 0 or 1 away from zero. Use derivative 0 at zero. Implement a small MLP by composing existing ops rather than adding hidden special cases. Weights initialized with small random values break symmetry; zero biases are fine. For deeper ReLU networks consider He initialization: variance approximately 2/fan_in (for independent assumptions). Too-large weights can cause unstable activations.

## Stable multiclass cross entropy
Input logits shape [B,C], labels vector of B class indices 0..C-1. Reject invalid labels, nonfinite logits and wrong rank. For each row m=max_j z_j; p_j=exp(z_j-m)/sum_k exp(z_k-m). Mean loss = sum_i[(m_i-z_i,y_i)+log(sum_j exp(z_ij-m_i))]/B. Backward gradient = incoming scalar * (p_ij - indicator(j=y_i))/B. Do not apply softmax first to logits passed to this fused loss. A uniform row has loss log(C). For a single class, loss and gradient are zero. For moderate extreme logits [1000,1001,999], output is finite. Float64 cannot represent arbitrarily large finite loss; document extreme-range limits rather than promising universal stability.

## Conv2D: valid cross-correlation
Input X[B,I,H,W], kernel K[O,I,KH,KW], output Y[B,O,OH,OW], with OH=H-KH+1 and OW=W-KW+1. No padding, stride 1, no dilation or groups. Require matching channel count and kernel no larger than input. Operation: Y[b,o,h,w] = sum_{c,r,t} X[b,c,h+r,w+t] K[o,c,r,t]. This is cross-correlation, the convention used by PyTorch conv2d. For each output element with upstream gradient G, scatter-add G*K into the corresponding input patch gradient and G*X into kernel gradient. Overlapping patches accumulate. Derive flat indexing from strides; avoid hand-written formulas until you can check them on a tiny input.

Example X=[1 2 3;4 5 6;7 8 9], K=[1 0;0 1], one batch/channel gives Y=[6 8;12 14]. Summed loss gives dK=[12 16;24 28], dX=[1 1 0;1 2 1;0 1 1]. Verify by hand. General complexity is O(B*O*OH*OW*I*KH*KW). A direct kernel is fine initially; im2col+GEMM, tiling and FFT convolution are optional alternatives with different memory and compute tradeoffs.

## Acceptance gate
Run `test_starter 4`. Add uniform logits, extreme logits, single-class batch, invalid labels, zero ReLU derivative, multiple input/output channels and non-square convolution. Gradient-check a small convolution in double precision. Compare the full output and gradients against PyTorch, not just a scalar checksum. Suggested time: 3–4 sessions.

@page
# Milestone 5 / Optimizers and end-to-end training
## SGD and Adam from first principles
SGD updates theta <- theta - lr*g. Despite its name, this implementation also works on full-batch gradients; stochasticity depends on batch selection. Adam tracks m_t=b1*m_(t-1)+(1-b1)*g and v_t=b2*v_(t-1)+(1-b2)*g^2. Bias-correct mhat=m_t/(1-b1^t), vhat=v_t/(1-b2^t). Update theta <- theta - lr*mhat/(sqrt(vhat)+eps). Increment t once per optimizer step, not per parameter. The optimizer owns shared parameter handles and state arrays; reject non-leaves, non-grad tensors and duplicate handles. Validate lr>0, 0<=betas<1 and eps>0. This is vanilla Adam, not AdamW; no weight decay, clipping, AMSGrad or parameter groups.

```
for (int epoch=0; epoch<epochs; ++epoch) {
  optimizer.zero_grad();
  {
    Tensor logits=matmul(relu(matmul(X,W1)+b1),W2)+b2;
    Tensor loss=cross_entropy(logits,labels);
    loss.backward();
  } // release old graph before changing leaf data
  optimizer.step();
}
```
Learning rate is a hypothesis, not a magic number. If loss becomes nonfinite, check logits, gradients, input scale, learning rate and mathematical derivatives before modifying random things. Overfit a tiny dataset first, then use held-out data. Accuracy and cross entropy are different: confident incorrect predictions can increase loss without changing accuracy.

## Included task: nonlinear quadrant classification
`train.cpp` generates (x,y) uniform on [-1,1]^2; target=1 when xy>0, else 0. Training and test inputs use independent seeds. A linear classifier cannot separate four quadrants well; a small nonlinear MLP can. Included architecture 2 -> 16 -> 2, ReLU, cross entropy, Adam. Measure train loss and held-out accuracy. The acceptance threshold in the demo is >85%; actual performance depends on implementation, standard library RNG and environment. Add a linear baseline, three seeds and a larger held-out sample. Plot a decision surface and examine errors near axes.

```
./build/tensor/test_starter 5
./build/tensor/train_starter
# Optional independent PyTorch comparison, in an environment with torch:
python tensorlab/tools/compare_torch.py build/tensor/oracle_starter
```

## Optional MNIST extension (after core completion)
Use the included `tools/mnist_export.py` to export a deterministic subset of standard MNIST train/test splits (requires torchvision and dataset download), then `train_mnist_starter` to train a 784->64->10 MLP. Use the provided same-split Python baseline to compare model quality, not exact final parameters, unless initialization and batch order are aligned. Dataset is not bundled; do not tune on the held-out test set. Use a validation subset if selecting hyperparameters. This extension is intentionally CPU-sized and not a promise of high MNIST accuracy.

## Acceptance gate
Run `test_starter 5`, all earlier tests and the PyTorch oracle. Add an Adam first-step manual calculation, an SGD linear regression test, an invalid parameter test and a test that confirms parameters change only after step. Train with fixed seeds; record learning curves and test accuracy. Inspect allocation and memory growth across epochs. Suggested time: 3 sessions.

@page
# Milestone 6 / Performance and experimental report
## The correct optimisation sequence
1. Establish all correctness gates in debug and optimized builds. 2. Run ASan/UBSan. 3. Choose a workload and benchmark baseline. 4. Profile to identify a bottleneck. 5. Predict effect from memory/computation model. 6. Change one variable. 7. Validate full output and gradients. 8. Remeasure and record raw data. A speedup is only interpretable if the workload and quality are comparable.

```
cmake -S tensorlab -B build/tl-release -DCMAKE_BUILD_TYPE=Release
cmake --build build/tl-release -j
./build/tl-release/gemm_bench 127 32
./build/tl-release/gemm_bench 512 64
cmake -S tensorlab -B build/tl-asan -DTL_SANITIZE=ON
cmake --build build/tl-asan -j
ctest --test-dir build/tl-asan -R starter --output-on-failure
```
The standalone GEMM harness includes output allocation and measures naive, reordered and blocked loops on non-square matrices, with seven interleaved samples. Use it as a model, then implement a new benchmark for YOUR matmul. Benchmark no-grad forward separately from grad-recording forward and backward. Offset maps can dominate small tensors; consider a contiguous fast path for equal shapes. Repeated graph allocations can dominate tiny operations; profile before attempting an arena allocator. For every optimisation, keep a scalar baseline.

## Required experiments
Experiment A: run sizes 64,127,256,512 and tiles 8,16,32,64. Report raw timings, median/IQR and estimated GFLOP/s = 2MKN / elapsed seconds / 1e9. Explain why non-square edge tiles matter. Experiment B: compare forward-only and backward-enabled MLP, measuring allocation and arithmetic costs separately where possible. Experiment C: compare strict float64 with a separately implemented float32 kernel, using documented tolerances. Experiment D: examine SIMD diagnostics or multithreaded rows; ensure each output row has one owner. Optional: move AXPY or GEMM to CUDA on NVIDIA hardware, timing device and transfer-inclusive paths separately. Do not change the core API just to chase a speedup.

## Deliverable and grading rubric (100 marks)
Storage & shape invariants 12; operators & numerical correctness 18; autodiff & gradient checks 25; training & reproducibility 15; debugging evidence 10; benchmark methodology 12; code clarity and design tradeoffs 8. A failing gradient test blocks a performance claim. Award yourself credit for explaining a failed optimisation. The final report should include a commit hash, environment, algorithm derivations, test results, profiling evidence, table of metrics, caveats, and next steps. Use the companion report template.

## Oral defence questions
How do you handle DAGs with shared subexpressions? What would change to support arbitrary views? Why does broadcast backward reduce? Why does stable CE use logits? What shape contract would batched matmul require? Why is a cached transpose sometimes worthwhile? What prevents running your code on a CUDA GPU? Where does your implementation differ from PyTorch? What is the strongest evidence that your gradient implementation is correct, and what is still untested?

@page
# Stretch roadmap / From teaching engine to ML systems
## Extensions in dependency order
1. General axis reductions, transpose, slicing and non-contiguous views: decide whether gradients scatter into storage or logical tensors; implement aliasing/version semantics. 2. Dtypes and mixed precision: specify accumulation dtype and numerical tolerances. 3. Operator fusion: avoid repeated allocations; preserve VJP correctness. 4. Better matmul: blocked kernels, SIMD, external BLAS comparison. 5. Graph lifetime: no-grad guard, optional release, saved-tensor version checks, gradient retention semantics. 6. Thread pool and parallel operators: disjoint output partitions and deterministic reduction. 7. GPU device abstraction and kernels: explicit allocation, copies, synchronization and launch error handling. 8. Tiny application: audio feature extraction and a learned enhancement or classification model, compared to DSP baselines. Each is a separate project; don't attempt all of them in December.

## Weekly review with your own examiner
At the end of each week, without notes, write one operator and its gradient from scratch; explain one real bug and its root cause; interpret one benchmark; and identify one test that could falsify your correctness claim. If you cannot do this, slow down and consolidate. A working library is the artifact; a defensible mental model is the qualification.
