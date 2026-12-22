# Engineering course / solution notes
@subtitle Read only after you have attempted the exercises

## 01. Build pipeline
An include supplies declarations and perhaps inline/template definitions, not a separate object's missing implementation. If the function's declaration differs in argument type from its definition, C++ name mangling generally produces two different symbols: compile succeeds, link fails. A duplicate ordinary definition often causes a multiple-definition linker error. Inlining or dead-code elimination can remove a standalone symbol. Debug symbols describe source mappings and types; optimization is independent. Comparing variants with different flags confounds algorithm and compiler.

## 02. Lifetime
`reserve` can relocate the owned array while vector identity stays the same. Reacquire `data()` after reallocation. A view should store a shared storage handle plus offset/shape/strides; check bounds and aliasing. If a closure captures its own node by shared_ptr, a self-cycle keeps the reference count positive. The checked multiplication guard is `if(d != 0 && n > max/d) throw ...;`. Treat scalar empty product as one. Positive extents in TensorLab avoid zero-extent semantics until explicitly implemented.

## 03. Debugging
The observed 5 omits a[0]=4; correct total 9. Fix loop start to 0. For empty input return 0. For a singleton return the value. A watchpoint detects writes to a selected storage location regardless of the source line; use it to find the unexpected mutation, not when a predictable call is easier to break on. A breakpoint changes scheduling and can serialize threads. The crashing line may be a later consumer of an earlier invalid pointer or index. A debugger can show the current stack, not the complete causal history.

## 04. UB
The `<= v.size()` condition writes v[4] for four elements. Use `<`. Signed int overflow is UB; a compiler can optimize away tests that assume it occurs. Widen the input before arithmetic and range-check the result, or use a checked arithmetic primitive. N-K underflows modulo the unsigned range if K>N, often producing a huge loop bound or allocation. Guard K==0 and K>N first. A test samples executions; UB can be input-dependent and compiler-dependent.

## 05. Sanitizers
The bad example dereferences a deleted int. The allocation, deallocation and access stack traces show the object lifetime violation. A unique_ptr fixes ownership, but a raw pointer borrowed from it still becomes invalid after destruction. ASan/UBSan add instrumentation and memory overhead; comparing against unsanitized timing confounds results. TSan uses different instrumentation and is not normally combined with ASan. No report means no detected violation along executed paths, not proof of correctness.

## 06. Numerical stability
The naive exp(1001) overflows double; stable log-sum-exp is approximately 1001.4076059644. The analytic sum in the lab is 10000000000010000; adding unit increments to 1e16 one by one loses them, whereas reverse accumulation preserves the total in this example. Kahan summation maintains a compensation `y=x-c; t=s+y; c=(t-s)-y; s=t;`. Tolerances reflect rounding and conditioning; exact equality is appropriate for some integer/structural comparisons, not generally for differently ordered floating arithmetic. Adding epsilon to softmax changes both normalization and the objective, and can hide severe underflow. Finite differences can fail at kinks or for a too-small step due to cancellation.

## 07. Benchmarking
Best sample can select noise; median and IQR summarize typical behavior and variation. If the answer is proven and unused, the compiler can eliminate the workload; consume results, use data-dependent inputs and inspect assembly. Latency matters for single requests and deadlines; throughput matters for serving many requests. Both depend on batch size. The harness reports seven samples and middle-order-statistic IQR (sorted sample 6 minus sample 2). It is educational, not a universal anti-optimisation barrier. Dot-product order changes rounding. Keep all raw times rather than cherry-picking.

## 08. Profiling
The double sum of a*sin(b) factorizes into sum(a)*sum(sin(b)); this changes O(n^2) to O(n), with rounding differences. If 60% inclusive and 2% exclusive, most time is in descendants. Removing a 2% phase gives at most 1/0.98=1.0204x. Allocation profiling is useful for suspected memory churn, fragmentation or peak memory even when CPU sampling does not expose the problem. Profile results are workload-specific; use slow and fast modes separately.

## 09. Architecture
A dependent chain must wait for the prior result; independent accumulators let multiple execution units work concurrently. Unrolling can increase register pressure, spills and instruction-cache pressure. If sorted and random branches compile to the same vectorized masked implementation, branch-miss rates may be similar. A low measured branch-miss rate, or lack of timing change under a controlled change in predictability, is evidence against a branch-limited hypothesis. It is not proof of a particular alternate bottleneck.

## 10. Locality
Row-first traversal of contiguous row-major storage consumes adjacent elements, allowing cache line reuse; column-first may touch many lines with little reuse. Power-of-two strides can cause cache-set conflicts and TLB pressure, depending on mapping. Transpose views avoid copies but may cause strided downstream reads. Tiling improves reuse but adds loops and boundary checks; measure different sizes. GEMM with i-k-j accesses B and C contiguously in the inner loop. A blocked version should clamp partial tile boundaries. No particular tile size is guaranteed fastest.

## 11. Compiler
Optimization changes instruction order and may remove variables, so a debugger cannot always map each source line to a distinct machine event. `-march=native` may enable instructions unsupported on another machine. If two pointers overlap, a store to y may change future loads from x; vectorization must preserve dependencies or emit runtime checks. Compiler reports are useful but not measurements. Fast-math changes allowed floating semantics; keep it off for reference correctness.

## 12. SIMD
Process full vectors while at least one lane group remains, then handle scalar tail. For n=7 on NEON with four lanes, vectorize 4 and scalar-process 3. Memory-bandwidth-bound AXPY might saturate bandwidth with scalar auto-vectorized code; further arithmetic throughput is not useful. Runtime dispatch or a portable build prevents unsupported ISA execution. The supplied test includes exact representable values; extend to random values with tolerance and verify tail sentinels remain unchanged.

## 13. Concurrency
Volatile does not make an increment atomic or synchronize threads. Atomic increment is correct but contends for ownership of the same cache line. Separate per-thread counters can false-share even without a race if they reside on the same line. Local accumulation followed by one write minimizes coherence traffic. Joining threads establishes visibility to main. Compare efficiency relative to serial, not just number of threads. Do not expect speedup for tiny workloads because thread creation and joins cost time.

## 14. CUDA
A launch returns before device work is necessarily complete; host launch duration measures enqueue overhead. CUDA event elapsed time measures work between events in a stream. All block threads must reach a block barrier in compatible control flow; early return before a barrier can break synchronization. Coalescing improves memory transaction utilization, not computation throughput or algorithmic complexity. For tiled GEMM, load out-of-bounds tile entries as zero, synchronize, multiply tile, synchronize before overwriting shared memory; only guard final stores, not barriers.

## 15. DSP capstone
The reset-at-each-chunk implementation discards past input samples, changing FIR output at boundaries. Persistent state must be invariant under repartitioning of the input. A ring buffer writes current sample at head, computes taps using wrapped backward indices, then advances head; compare impulse response and arbitrary partitions. For empty chunks, state does not change. The reset error in the lab is intentional and data-dependent. FFT linear convolution needs padding or valid overlap-add/save. Real-time quality includes worst-case or percentile latency and deadline misses, not only average throughput.

@page
# TensorLab hints and worked derivations
## Stage 1 / Storage
Use a private Node struct holding shape, values, grad, flag, parent vector and local propagation function. Value handles share a node. Verify scalar numel before reading element zero. For shape [2,3,4], strides are [12,4,1]. Store gradient buffers only when requires_grad. Do not make a Tensor's reference member bind to an external vector unless its lifetime is guaranteed. See `reference/tensor.cpp` for a complete implementation after attempting.

## Stage 2 / Indexing
Let output shape [2,3,4] and input shape [3,1]. Right alignment maps input axis 0 to output axis 1, input axis 1 to axis 2. Output index [1,2,3] maps to input [2,0], flat offset 2. Output shape is determined before allocating. For each output offset k derive coordinate `(k/out_stride[j])%out_extent[j]`. Skip input dimensions with extent 1. For matrix multiplication, [2,3] times [3,2] produces [2,2]; test each cell independently rather than assuming a flattened product.

## Stage 3 / VJPs
For L=sum(A*b+b) with A=[[1,2,3],[4,5,6]] and b=[2,3,4], dA=[[2,3,4],[2,3,4]] and db=[(1+4)+2,(2+5)+2,(3+6)+2]=[7,9,11]. Derive dA and dB for C=AB by expanding dL=sum_ij G_ij dC_ij. Collect coefficients of dA_ik and dB_kj. Reverse graph traversal must process a shared intermediate only after all downstream contributions are accumulated. Reset non-leaf grads every backward; seed loss. For u=x*x and L=u+u, upstream du=2 and dx=2*x+2*x=4x. Avoid retaining outputs inside their own VJP closures.

## Stage 4 / CE and convolution
For z=[1000,1001,999], y=1, shifted z=[-1,0,-2]. Loss log(exp(-1)+1+exp(-2)) is about 0.407606. Gradient is softmax minus one-hot; its row sum is zero because adding a constant to logits does not change probabilities in exact arithmetic. In valid convolution, dK at a location is sum of input patch values weighted by output gradients, and dX is accumulated over all patches that include it. The supplied [3,3] input and diagonal [2,2] kernel give Y=[6,8,12,14], dK=[12,16,24,28]. Test multiple channels before claiming correctness.

## Stage 5 / Optimization
For theta=5 and target 2, L=(theta-2)^2, grad=6; SGD lr=.1 gives theta=4.4. Adam first step with zero moments, g=6 and lr=.05 yields corrected m=6, v=36 and theta approximately 4.95. Adam increments t per step globally. It must update leaves only after backpropagation; storing references into old value buffers across update is unsafe. A linear baseline on the quadrant dataset is useful; the nonlinear MLP should learn curved or piecewise-linear boundaries near coordinate axes. Evaluate on independent inputs.

## Stage 6 / Performance
GEMM count is approximately 2MKN FLOPs (exact multiply plus sum differs by MN). If 512 cubed takes 0.05 s, estimated throughput is 5.37 GFLOP/s. A claimed 2x kernel speedup with 30% runtime fraction gives at most 1/(.7+.3/2)=1.176x end-to-end. Check whether output allocation dominates tiny matrices, whether cache locality helps larger matrices, and whether timing overhead is material. A valid report need not demonstrate a speedup; it must explain the evidence. The reference kernels are intentionally simple and do not implement production-grade dispatch, vectorized GEMM or graph mutation checks.
