# Debugging, Numerical Computing & Performance Engineering in C++
@subtitle A practical course for ML, DSP and systems engineers
@subtitle Winter study edition | C++17 | macOS and Linux

## How to use this book
This course is about developing explanations, not memorising commands. Each experiment begins with a prediction, runs under controlled conditions, and ends with a conclusion that can be falsified. Never optimise a program before establishing its correctness. Never use one timing measurement as evidence of an improvement.

Use the companion lab files, the TensorLab project guide and the offline interactive curriculum. Keep a research-style lab notebook: hypothesis, build command, input, expected result, actual result, diagnosis, change, regression test, and limitations. Run the deliberately faulty examples only locally on disposable inputs. Some intentionally invoke undefined behaviour; build them with sanitizers first.

### Four-week core path
Week 1: Chapters 1–5; TensorLab storage and operators. Week 2: Chapters 6–7; scalar and tensor reverse-mode differentiation. Week 3: Chapters 8–12; neural layers, training and CPU optimisation. Week 4: Chapter 13 and 15; reproducibility, benchmark report and capstone. Chapter 14 is an extension if time permits. Allow 90–120 minutes per lab and 2–3 hours per TensorLab session. More important than finishing every topic is being able to explain what you measured.

### Environment and conventions
Use C++17, CMake 3.16+, Python 3 and a recent Clang or GCC. On Apple Silicon, install Xcode command-line tools (`xcode-select --install`) and CMake separately if missing. On Debian/Ubuntu install `build-essential cmake gdb` and optionally clang, valgrind and Linux perf packages appropriate to your kernel. Do not assume every profiling tool is available in a container. Apple Silicon supports ARM NEON; it does not have an NVIDIA CUDA device. Use an NVIDIA-equipped Linux machine for CUDA.

```
# From engineering_course/
cmake -S labs -B build/labs -DCMAKE_BUILD_TYPE=Debug
cmake --build build/labs -j
./build/labs/lab01
cmake -S tensorlab -B build/tensor -DCMAKE_BUILD_TYPE=Debug
cmake --build build/tensor -j
ctest --test-dir build/tensor --output-on-failure
```
The starter tests are deliberately red until you implement the required functions. The reference tests should be green. See the root README for target names and how to run them separately. Use `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer` for debugging and `-O3 -DNDEBUG` for release measurement. Sanitized and unsanitized runtimes must not be compared as optimisation results.

@page
# 01 / From source to machine code
## Mental model
A translation unit is a preprocessed source file plus included declarations and definitions. The compiler translates it into object code; the linker resolves symbols across object files and libraries, applies relocations and builds an executable. At runtime the loader maps segments, resolves dynamic libraries and transfers control. A compiler error, link error, loader failure, runtime crash and logical error are different failure classes. Locating the class is the first debugging decision.

Headers generally declare interfaces; definitions of ordinary non-inline functions belong in one translation unit. Templates are typically defined in headers because their instantiation requires definitions. The one-definition rule is not merely style: duplicate conflicting definitions may fail linking or lead to undefined behaviour. A static library archives object files; a shared library is loaded dynamically. Neither automatically makes an algorithm fast.

## A worked build experiment
```
// scale.hpp
#pragma once
float scale(float x);
// scale.cpp
#include "scale.hpp"
float scale(float x) { return 2*x; }
// main.cpp
#include "scale.hpp"
#include <iostream>
int main() { std::cout << scale(3) << '\n'; }
```
Save as three separate files. Predict the outputs and which steps require the definition.
```
c++ -E main.cpp -o main.ii
c++ -std=c++17 -g -c main.cpp -o main.o
c++ -std=c++17 -g -c scale.cpp -o scale.o
nm -C main.o
c++ main.o scale.o -o scale_demo
./scale_demo
c++ -O3 -S scale.cpp -o scale.s
```
The undefined symbol in main.o is expected until linking. Remove scale.o from the link command: the linker cannot find the function. On Linux inspect dynamic dependencies using `ldd ./scale_demo` (only for trusted executables); on macOS use `otool -L ./scale_demo`. Inspect symbols with `nm -C` and disassembly via `objdump -d -C` or `otool -tvV`. Assembly syntax and symbol spelling vary.

## Build modes and reproducibility
Debug (`-g -O0`) preserves source-level stepping relatively well; optimized builds may inline functions, remove locals or reorder statements. Debugging release-only failures may require `-O2 -g`. `-DNDEBUG` removes assert expressions; do not place side effects inside assert. Warnings such as `-Wall -Wextra -Wconversion -Wshadow` are useful evidence, not proof of correctness. Separate builds prevent stale object files and mixed instrumentation. Record compiler version, architecture, flags and commit hash.

## Lab 01: diagnose the build
Run lab01, then reproduce the three-file experiment above. Introduce a declaration/definition mismatch (`double` versus `float` argument), duplicate a definition, and omit a library. Classify each failure before fixing. Explain why a function can disappear from an optimized binary and why debug symbols do not themselves disable optimisation.

## Checkpoint
1. Why does adding an include not generally fix a missing definition at link time? 2. Why should a benchmark use the same flags across variants? 3. What changes when a function is declared inline? See the separate solution notes after attempting.

@page
# 02 / Memory, ownership and lifetime
## The model you need for tensors
Objects have storage duration and lifetime; these are not identical. A pointer can still hold an address after the object there has been destroyed. Automatic variables commonly live on the stack, dynamic allocations commonly on the heap, but the C++ language specifies storage duration rather than requiring physical stack/heap placement. A `std::vector<float>` owns a contiguous array; the vector object and its data need not occupy the same region. A reference or `std::span` (C++20) is non-owning. A pointer does not carry array length or ownership.

RAII ties resource release to destruction. Prefer values and `std::vector`, use `std::unique_ptr` for exclusive ownership, `std::shared_ptr` only for actual shared lifetime, and `std::weak_ptr` to break ownership cycles. Copying a vector copies its elements; moving it generally transfers the allocation with compatible allocator semantics. Copy elision can avoid either. A vector reallocation invalidates pointers, references and iterators into its elements. `reserve` reserves capacity, not size; writing `v[0]` after reserve alone is invalid.

## Shape, strides and bounds
For a contiguous matrix of R rows and C columns, offset(i,j)=i*C+j in units of elements. For shape [2,3,4], contiguous strides are [12,4,1]. Offset(1,2,3)=23. For a transposed view of [2,3] the shape becomes [3,2] and the strides [1,3]; no data must move until a consumer demands contiguous storage. A view must share or otherwise guarantee the backing storage lifetime. In TensorLab v1, use owning tensors and copies first; introduce views as a separately tested extension. This avoids conflating autodiff with aliasing semantics.

```
std::vector<float> a(6, 0.f);
// Correct: offset 1*3+2 = 5
 a.at(1*3+2) = 7.f;
// Wrong: pointer may dangle after capacity grows
float* p = a.data();
a.reserve(a.capacity()+100);
// *p = 1.f; // use-after-free; do not execute uninstrumented
```

## Object layout and cost
`sizeof(struct)` may include padding for alignment. An array of structures (AoS) is convenient when all fields are used together; a structure of arrays (SoA) makes selected fields contiguous for cache lines and SIMD. Measure instead of assuming one wins. Use `alignof`, `sizeof`, and `offsetof` on standard-layout types. Multiplying extents in `size_t` can overflow; check before multiplication, not after. An unsigned wrap is defined but can produce dangerously undersized allocation.

## Lab 02: a moving allocation
Build `lab02` with ASan. Run `./lab02 stale` (expected diagnostic) and `./lab02 fixed`. Record the allocation and free stack traces. Then implement a checked element-count function: if dimension d is nonzero and n > max_size/d, reject it before `n *= d`. Test invalid extents, empty shape (scalar), and a large product. Decide whether zero extents are supported in your tensor library and make it an explicit contract.

## Checkpoint
Explain why storing a raw pointer to a vector's buffer is dangerous even if the vector itself outlives the pointer. What ownership scheme would support transposed views? What problem would arise if a backward closure stored a shared pointer to its own output node?

@page
# 03 / Debuggers: evidence, not intuition
## A crash investigation protocol
Reproduce with the smallest input that triggers the failure. Build with symbols and a suitable optimisation level. Read the first meaningful error, capture the stack, inspect arguments and locals, identify the first violated invariant rather than just the final crashing line. Form a concrete hypothesis and use a breakpoint or watchpoint to test it. Add a regression test that fails without the fix and passes with it. Avoid changing five things at once.

## LLDB on macOS / GDB on Linux
```
# LLDB
lldb -- ./build/labs/lab03
(lldb) breakpoint set --name first_bad
(lldb) run
(lldb) frame variable
(lldb) thread backtrace
(lldb) next
(lldb) step
(lldb) expression -- i
(lldb) watchpoint set variable total
(lldb) continue
# GDB
 gdb --args ./build/labs/lab03
(gdb) break first_bad
(gdb) run
(gdb) info locals
(gdb) bt
(gdb) next
(gdb) step
(gdb) print i
(gdb) watch total
(gdb) continue
```
Set watchpoints only while the watched local is in scope and its storage exists. Hardware watchpoints are limited; optimized variables may not have an inspectable location. Use conditional breakpoints to avoid stopping on every iteration (`break file.cpp:line if i==4` in GDB; LLDB `breakpoint set --file file.cpp --line LINE --condition 'i == 4'`). A debugger can alter timing and hide races. The expression evaluator may run code; prefer read-only inspection when diagnosing side effects.

## Worked logical bug
The lab computes a prefix sum but starts accumulation at index 1; no out-of-bounds access occurs. A sanitizer is unlikely to find it. Write the invariant `total = sum(a[0:i])` at the beginning of iteration i and compare against the actual value. A breakpoint at `first_bad` exposes the initial discrepancy. Fix the initial accumulator or loop bounds, not the expected result. For a crash, move up the stack to the first frame under your control and inspect caller inputs.

## Postmortem and threads
On Linux, core dumps depend on OS policy (`ulimit -c unlimited` and systemd coredump configuration); inspect a trusted core with `gdb ./program corefile` or `coredumpctl debug`. On macOS crash reports and LLDB can provide backtraces; core generation is policy-dependent. For multithreaded programs use `thread apply all bt` in GDB or `thread backtrace all` in LLDB. A signal or exception is an event, not automatically the root cause. Treat a backtrace as a chain of active calls, not a complete execution history.

## Lab 03: stop at the first failure
Run lab03. Predict its correct result. Step through first_bad; inspect the input, loop index and total. Write a fixed function and test empty, singleton, negative and repeated values. Then add a conditional breakpoint on the last iteration and verify the invariant. Record one backtrace and explain each frame. Bonus: build at -O2 -g and explain why stepping changes.

## Checkpoint
When is a watchpoint more informative than a breakpoint? Why might a breakpoint mask a race? Why does correcting the line that crashes sometimes leave the actual bug intact?

@page
# 04 / Undefined behaviour and defensive invariants
## What the abstract machine promises
Undefined behaviour (UB) means the language imposes no requirements on the execution. The compiler can assume valid programs do not overflow signed integers or dereference invalid pointers; optimisations based on that assumption can make a bug behave differently across builds. Do not reason that an out-of-bounds read is harmless because a particular machine returned a plausible value. Unspecified behaviour (e.g. some evaluation orders) and implementation-defined behaviour (documented choices) are distinct from UB.

Common ML/DSP failures: incorrect shape products; `<=` rather than `<` at buffer limits; accessing a vector after a resize; signed overflow in indexing; reading uninitialized data; division by integer zero; violating alignment; concurrent unsynchronized reads/writes. Floating division by zero on usual IEC 60559 hardware yields infinities or NaNs rather than integer UB; still check the mathematical domain.

## An off-by-one convolution
```
// length N signal, K taps; valid output has N-K+1 samples
for (size_t i=0; i<=N-K; ++i) {
    double s=0;
    for (size_t k=0; k<K; ++k) s += x[i+k]*h[k];
    y[i]=s;
}
```
This is a cross-correlation convention (not flipped convolution). It is only safe if K>0, N>=K, and y has size N-K+1. For N<K, unsigned subtraction wraps, so check first. If output and input alias, writing y may change future reads; specify alias rules. Prefer checked boundary interfaces and well-tested inner kernels. `assert` is for internal invariants; exceptions or explicit error values handle bad external inputs even in release builds.

## Lab 04: signed overflow and buffer bounds
Run the `lab04 bounds` and `lab04 overflow` cases with ASan/UBSan. The first fault may terminate the process; run separately. Diagnose the exact offending expression, write a corrected version, and add tests with N=0, K=0, K=N and K>N. For multiplication, use a checked product; for a signed sum, choose a wider type and check range before conversion. Not all overflows or logical errors are caught by a sanitizer.

## A review rubric
For every new operator write down: accepted shape/dtype, output shape, memory ownership, indexing formula, aliasing policy, invalid-input behavior, numerical domains, thread-safety, and gradient semantics. Review the boundary cases before profiling. Use fuzzing or property tests with small deterministic random shapes to catch indexing errors; preserve the seed of a failure.

## Checkpoint
Why may adding `if (i+1 < i)` be unreliable for detecting signed overflow? What happens if N-K underflows in size_t? Why is a passing unit test not proof of absence of UB?

@page
# 05 / Sanitizers and dynamic analysis
## What each tool observes
AddressSanitizer instruments memory accesses and detects many out-of-bounds accesses, use-after-free and stack errors. Its shadow-memory design and redzones cost time and memory. UndefinedBehaviorSanitizer instruments selected operations such as signed overflow, invalid shifts and alignment violations. ThreadSanitizer tracks synchronization and conflicting accesses to identify data races; use a separate build from ASan. MemorySanitizer (primarily supported on Linux with Clang and instrumented dependencies) detects uses of uninitialized data. Valgrind Memcheck uses dynamic instrumentation and can catch additional memory problems on supported platforms; do not assume native Apple Silicon support. Leak detection depends on platform/runtime support.

```
cmake -S labs -B build/asan -DCMAKE_BUILD_TYPE=Debug \
  -DLAB_SANITIZE=ON
cmake --build build/asan -j
./build/asan/lab05 bad
# Separate ThreadSanitizer build (if supported)
cmake -S labs -B build/tsan -DLAB_TSAN=ON
cmake --build build/tsan -j
./build/tsan/lab13 race
```
When building by hand include instrumentation flags at compilation AND linking. For a useful backtrace retain `-g` and `-fno-omit-frame-pointer`. A sanitizer report usually contains the access stack, allocation stack and (for use-after-free) deallocation stack. Fix the first error before interpreting downstream corruption. Some environments prevent TSan or perf from working; an unsupported runtime is not evidence that a program is race-free.

## Worked report interpretation
Imagine `heap-buffer-overflow WRITE of size 4` at an element store, followed by `0 bytes after a 16-byte region`. For floats of four bytes, this is consistent with writing the fifth element of a four-element vector. Read the allocation stack to find the size calculation. The actual fix may be a wrong output shape, not merely changing `<=` to `<`. Compare the expected mathematical shape with the allocation.

## Lab 05: leak / use-after-free
The lab contains a deliberately dangling access and a fixed RAII version. Run the bad variant with ASan, then the fixed version. Add one new failure of your own, such as storing a reference to an element across `push_back`, and write a test that would have prevented it. Optional Linux: run a non-sanitized debug executable using `valgrind --leak-check=full --track-origins=yes ./build/labs/lab05 fixed`. Do not run Valgrind on an ASan build.

## Continuous integration gate
A reasonable test matrix: debug assertions + unit tests, ASan/UBSan + tests, optimized tests, and separate TSan for concurrency. Tests should fail via explicit checks rather than `assert` alone so release tests still run. Preserve failing input and seed. Never claim that sanitizers prove memory safety; they exercise only the paths run and the checks enabled.

## Checkpoint
Why do sanitizers perturb benchmarks? Why use a separate TSan build? What does ASan tell you that a debugger alone may not?

@page
# 06 / Floating-point and numerical debugging
## Representation and error
Binary floating point rounds real results into a finite set of representable numbers. IEEE binary32 has 24 bits of significand precision (including the implicit leading bit for normal numbers), binary64 has 53. Machine epsilon is the gap from 1 to the next representable number; for round-to-nearest the usual unit roundoff is half that gap. Absolute error and relative error answer different questions: near zero relative error can be meaningless. A useful comparison is `abs(a-b) <= atol + rtol*abs(b)`, where b is the reference. Choose tolerance based on magnitude, operation count and expected conditioning. Handle NaNs and infinities explicitly.

Cancellation occurs when subtracting nearly equal rounded quantities. Summing small values after a huge one can lose them. Order matters: floating addition is not associative. Pairwise and compensated summation reduce accumulation error; wider accumulators help. Conditioning concerns sensitivity of the mathematical problem, whereas stability concerns the algorithm's amplification of rounding errors. No implementation can remove intrinsic ill-conditioning.

## Stable softmax and cross entropy
For logits z, subtract m=max(z) before exponentiation. Then probabilities p_i=exp(z_i-m)/sum_j exp(z_j-m). Cross entropy for class y is `(m-z_y)+log(sum_j exp(z_j-m))`. This avoids computing log of a tiny or rounded-to-zero softmax probability. For [1000,1001,999], naive exp overflows in double while shifted exponents [exp(-1),1,exp(-2)] are finite. Reject nonfinite inputs in the initial TensorLab implementation. Derivative with respect to each logit is p_i - 1{i=y}, divided by batch size for mean reduction.

## Gradient checking
For parameter theta_i, central finite differences `(L(theta+h e_i)-L(theta-h e_i))/(2h)` approximate the derivative. Truncation is O(h^2) for sufficiently smooth functions; rounding grows as h shrinks. Sweep h (1e-2 to 1e-7 in double) and look for a region of agreement. ReLU at zero is not differentiable; avoid kinks and max ties. Disable stochasticity and restore parameters between evaluations. Directional derivative checking compares `grad dot v` against the scalar difference along v and scales to larger models.

```
double m = *std::max_element(z.begin(), z.end());
double s = 0;
for (double t : z) s += std::exp(t-m);
double loss = (m-z[y]) + std::log(s);
```

## Lab 06: stable numerics
Run lab06. Compare naive and stable log-sum-exp, and forward vs reverse sum order. Implement compensated summation; compare against a long-double reference (on some platforms long double equals double, so use a known analytic sum too). Explain why softmax invariance under adding a constant holds algebraically but can fail numerically if the shift destroys differences. Create a finite-difference table for sin(x) and one TensorLab expression.

## Checkpoint
Why not compare floating values with exact equality? Why does adding 1e-12 to every softmax probability change the objective? When can finite differences be misleading?

@page
# 07 / Benchmarking as experimental science
## Design before measuring
Define the workload and metric: latency (seconds per item), throughput (items per second), peak memory, or quality at fixed compute. Separate setup, allocation, data transfer, and actual kernel execution. State whether the workload includes them. Fix input, seeds, thread count, compiler, build flags, precision and hardware. Warm up to reduce first-use effects; distinguish cold and warm performance if both matter. Interleave variants to limit thermal and clock drift. Use repeated samples and report median, spread (IQR or min/max), and units. Do not report a speedup when both runtimes are near timer resolution.

For a CPU kernel use `steady_clock`; it is monotonic. On GPU, host timing around an asynchronous launch does not measure kernel completion; use CUDA events or synchronize appropriately. A compiler can remove a calculation whose result is unused, constant-fold a predictable input, or hoist work out of the measured loop. Consume outputs, use data-dependent inputs and inspect assembly if results seem implausible. A volatile sink alone is not a universal anti-optimisation mechanism; separate compilation or a vetted framework such as Google Benchmark is stronger.

```
using clock = std::chrono::steady_clock;
auto t0 = clock::now();
double checksum = kernel(input);
auto t1 = clock::now();
std::cout << checksum << ' ' <<
  std::chrono::duration<double,std::milli>(t1-t0).count();
```
The benchmark harness must validate the checksum before comparing timings. Use sufficiently large data sizes, multiple repeats, and a known output tolerance. Measure the baseline first. Speedup = baseline time / candidate time. A 2x speedup halves elapsed time; it does not mean a 200% time reduction.

## Lab 07: a trustworthy timing harness
Build release labs. Run `lab07 1048576` and compare two equivalent dot products. Record seven repeats, median and IQR. Vary sizes 256, 4096, 65536, 1048576, 8388608. Keep input generation outside the timer and verify outputs. Explain why a changed summation order can change numerical results. Try -O0 versus -O3 as a separate experiment; do not attribute that difference to the algorithm. For bonus work, use separate compilation and compare with the single-TU build.

## Report template
Hardware and OS; compiler + flags; workload + sizes; validation tolerance; repetitions + warmup; medians and quartiles; speedup; hypothesis; alternative explanations; raw CSV; reproducible command. Report failures and regressions as results too. Do not extrapolate laptop results to an embedded DSP without measurement.

## Checkpoint
Why is a single best time often misleading? What happens if the compiler proves the answer? Why report both latency and throughput for inference?

@page
# 08 / Profiling and bottleneck identification
## From timings to explanations
A profiler answers where time or resources go. Sampling periodically captures program counters and stacks, estimating time distribution; instrumentation records selected events or spans, often with more perturbation. Inclusive time includes callees, exclusive time does not. A flame graph's width reflects aggregated sampled stacks, not wall-clock order. A hotspot may be necessary work; optimising a function with many samples is only useful if it reduces the end-to-end bottleneck.

Amdahl's law: if fraction f of original runtime improves by factor s, total speedup is 1/((1-f)+f/s). With f=0.3 and s=10, total speedup is about 1.37x, not 10x. Measure f, not just kernel throughput. If memory bandwidth or I/O dominates, improving compute instructions alone may have little effect.

## Commands by environment
```
# Linux: permissions and PMU support vary
perf stat -e cycles,instructions,cache-misses,branches,branch-misses \
  ./build/release/lab08 1500
perf record -g -- ./build/release/lab08 1500
perf report
# macOS: available templates differ by Xcode version
xctrace list templates
xctrace record --template 'Time Profiler' --output profile.trace \
  --launch -- ./build/release/lab08 1500
```
Build with `-O3 -g -fno-omit-frame-pointer` when collecting call stacks if appropriate. Instruments GUI Time Profiler can open the trace. On Linux check `perf list`, use events available on your CPU, and report multiplexing or permissions limitations. Cache-misses may refer to a particular level or aggregate event depending on PMU; avoid comparing raw counters across CPUs as if definitions were identical. If profiling is unavailable, instrument coarse phases using a monotonic clock, then explain its limitations.

## Lab 08: eliminate the unnecessary work
The lab repeatedly computes an identical expensive expression inside a loop. Profile both versions (`slow` and `fast` optional second argument; default runs both). Find the hotspot and derive a mathematically equivalent factorization. Compare checksums and end-to-end speedup. Inspect whether compiler optimisation already eliminated work. To avoid confusing profiling with benchmarking, run a separate release timing and record profile overhead separately.

## Checkpoint
How can a function with 60% inclusive time have 2% exclusive time? If a kernel is 2% of runtime, what is the maximum end-to-end speedup from removing it entirely? When should you use allocation profiling rather than CPU sampling?

@page
# 09 / CPU architecture for numerical code
## The execution model
Instruction set architecture (ISA) specifies programmer-visible instructions and registers; microarchitecture determines implementation details such as pipelines, out-of-order execution, execution units and cache structure. Latency is time until a dependent result is available; reciprocal throughput concerns rate of independent operations. A chain `s += x[i]` has a loop-carried dependence, while independent accumulators may expose instruction-level parallelism (ILP). The compiler can exploit ILP and SIMD only when semantics permit.

Branches may be predicted to keep the pipeline busy. Mispredictions can discard speculative work. A predictable branch can be faster than unconditional work; branchless code is not universally better. Compare distributions rather than just arrays of all zeros. Modern compilers can turn conditional operations into selects or vector masks. Do not assume source-level branches map to machine branches.

## Worked example: reduction
```
double s0=0, s1=0, s2=0, s3=0;
size_t i=0;
for (; i+3<n; i+=4) {
    s0+=x[i];   s1+=x[i+1];
    s2+=x[i+2]; s3+=x[i+3];
}
double s=(s0+s1)+(s2+s3);
for (; i<n; ++i) s+=x[i];
```
Four accumulators reduce dependence depth but change floating-point summation order; validate with a tolerance. Loop unrolling increases code size and can create register pressure. Performance depends on compute, memory and compiler. Instruction count per cycle (IPC) is a diagnostic, not a direct measure of work efficiency. More IPC with more instructions can still take longer.

## Lab 09: dependence and branch distributions
Run lab09 for predictable and mixed inputs. Compare branchy and conditional-sum versions. Inspect assembly (`c++ -O3 -S labs/lab09.cpp -o lab09.s`) and note if conditional branches were replaced. Test the multi-accumulator dot-product lab from Chapter 7 across cache-sized and larger data. Predict which regime is dependence-limited and which is memory-limited, then look for counterevidence.

## A small roofline model
Arithmetic intensity I = operations / bytes moved at the relevant memory level. Upper-bound throughput is min(peak arithmetic rate, bandwidth*I). A dot product with two float32 inputs has about two FLOPs per eight input bytes (0.25 FLOP/byte, ignoring output and cache reuse). Matrix multiplication can reuse tiles, increasing intensity. FMA counts as two FLOPs by convention. Peak theoretical hardware rates are not observed performance guarantees.

## Checkpoint
Explain latency vs throughput using a dependency chain. Why can unrolling harm performance? What observation would falsify your claim that a loop is branch-prediction limited?

@page
# 10 / Cache locality, layouts and tiling
## Memory hierarchy
Caches exploit temporal and spatial locality. A cache line contains adjacent bytes (often 64 on many CPUs, but query/measure actual architecture). Capacity, associativity and access pattern determine misses. TLBs cache address translations; large strided accesses can increase translation pressure. Hardware prefetchers favor some regular patterns. DRAM bandwidth and latency are different: independent misses can overlap; dependent pointer chasing exposes latency. A workload may fit in L1, L2, last-level cache or none; changing size can change the bottleneck abruptly.

For row-major matrix A, traverse row then column to access consecutive elements. Column-first traversal strides by C elements. At C=1024 floats this is 4096 bytes; each access may touch another cache line/page. Small matrices may fit entirely in cache, so the difference is not guaranteed. On Apple Silicon cache topology differs from x86; record the hardware rather than using a generic cache size.

## Matrix multiplication and blocking
C[i,j]=sum_k A[i,k]B[k,j]. The i-j-k order reads B with stride N. The i-k-j order streams B and C across j and reuses A[i,k]. Tiling divides the problem into submatrices to retain reused data in cache. Three BxB float tiles require roughly 12 B^2 bytes, excluding overhead and competing data. For B=32 this is 12 KiB. This is a heuristic, not proof of fit or optimality; associativity and vector kernels matter.

```
for (size_t i=0;i<M;++i)
  for (size_t k=0;k<K;++k) {
    double a=A[i*K+k];
    for (size_t j=0;j<N;++j)
      C[i*N+j]+=a*B[k*N+j];
  }
```
Initialize C once. For tiled code clamp upper bounds to dimensions to support odd sizes. For large dimensions check multiplication overflow. Validate with non-square and non-multiple tile shapes. Avoid comparing a zeroed baseline with an accumulating candidate across repeats.

## Lab 10: matrix traversal and multiply
Run lab10 at sizes 128, 512, 1024, 2048 (the lab is traversal only, not cubic GEMM). Plot median time versus size. Check equality, and compare row/column throughput in GB/s under an explicit byte-count assumption. Then use TensorLab's GEMM benchmark at sizes 64, 127, 256, 512; implement blocked GEMM and sweep tiles 8,16,32,64. Compare numerical output with the naive kernel. Explain why a tile size that wins on one CPU may lose on another.

## Checkpoint
Why does the same big-O complexity permit large timing differences? Why can power-of-two strides hurt? Why might a transposed view be cheaper to construct but more expensive to consume?

@page
# 11 / Compiler optimisation and assembly inspection
## What the compiler may do
The as-if rule permits transformations that preserve the observable behavior required by the language. Common passes include constant folding, dead-code elimination, inlining, common-subexpression elimination, loop transformations and auto-vectorisation. `-O0`, `-O2`, `-O3` are compiler policies, not portable semantic levels. `-march=native` (when supported) targets the build CPU and may produce binaries that fail on other CPUs; on Apple Clang available CPU flags differ. Use a portable baseline in distributed binaries. Link-time optimisation may expose cross-TU optimisation opportunities. Profile-guided optimisation uses representative run data; unrepresentative profiles can mislead.

Floating-point transformations have constraints. `-ffast-math` can permit reassociation, assume finite values and change signed-zero/NaN behavior. Do not enable it casually in numerical libraries. Fused multiply-add can round once instead of twice, altering results slightly. Decide whether reproducibility or throughput is more important, and test both. `volatile` is not a thread synchronization mechanism or a general substitute for benchmarking barriers.

```
# Clang vectorization diagnostics
clang++ -O3 -Rpass=loop-vectorize \
  -Rpass-missed=loop-vectorize -S labs/lab11.cpp -o lab11.s
# GCC equivalent diagnostic
g++ -O3 -fopt-info-vec-optimized -fopt-info-vec-missed \
  -S labs/lab11.cpp -o lab11-gcc.s
```
Inspect the loop assembly rather than counting lines. Look for vector loads/stores, multiply/add or FMA, scalar tail, branches and spills. A report of vectorisation is evidence of a transformation, not of speedup. Alias analysis is central: if pointers may overlap, a compiler may need checks or a conservative loop. C++ has no standard restrict keyword; use implementation-specific extensions only with a documented non-alias contract. Violating that contract risks UB.

## Lab 11: compare build configurations
Compile lab11 with -O0, -O2, -O3 and inspect emitted assembly. Record code size and timing under equivalent inputs, then check output. Read vectorisation diagnostics. Try a loop with a reduction versus an elementwise transform; explain why strict floating-point reduction can inhibit vectorisation. Optional: compare fast-math as an explicit numerical experiment including nonfinite inputs, not a default setting.

## Checkpoint
Why can an optimized debug session skip lines? What does `-march=native` change about portability? Under what conditions can aliasing prevent SIMD?

@page
# 12 / SIMD and vectorised kernels
## What SIMD means
Single instruction, multiple data executes one operation on multiple lanes. ARM NEON commonly uses 128-bit vector registers (four float32 lanes); AVX2 uses 256-bit registers (eight float32 lanes). ISA support must be checked before executing x86-specific instructions. ARM SVE and x86 AVX-512 are different extensions; do not assume availability. A portable scalar implementation is the correctness oracle and fallback. Auto-vectorisation is the first choice for simple loops; intrinsics are useful when diagnostics reveal an opportunity not captured by the compiler.

A SIMD loop requires vector-width chunks and a scalar or masked tail. Never read beyond the allocation just to fill a vector. Alignment and unaligned loads have ISA-specific rules; use correct load intrinsics. A vectorised reduction usually accumulates per lane and then horizontally reduces. That changes the summation order. For a fused multiply-add, compare with appropriate tolerance. For elementwise AXPY y=a*x+y, the arithmetic intensity is low, and memory bandwidth may dominate for large arrays.

```
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
// In a function, after validating pointers and n:
size_t i=0;
float32x4_t va=vdupq_n_f32(a);
for (; n-i>=4; i+=4) {
  float32x4_t vx=vld1q_f32(x+i), vy=vld1q_f32(y+i);
  vst1q_f32(y+i, vaddq_f32(vmulq_f32(va,vx),vy));
}
for (;i<n;++i) y[i]+=a*x[i];
#endif
```
AVX2 analogues include `_mm256_loadu_ps`, `_mm256_mul_ps`, `_mm256_add_ps` and `_mm256_storeu_ps`, guarded by feature checks/compilation targets. For x86, compiling with -mavx2 requires execution on a compatible CPU; runtime dispatch is an advanced extension. Do not assume alignment simply because a vector was allocated with std::vector.

## Lab 12: AXPY with portable fallback
Run lab12; it uses NEON on suitable ARM builds, AVX on builds with that ISA enabled, otherwise scalar. Validate lengths 0,1,3,4,7,8,17,100003 against scalar and check max error. Test overlapping pointers only if your contract supports them; this lab assumes disjoint x and y. Benchmark sizes in and out of cache. If auto-vectorised scalar is as fast as your intrinsics, that is a successful learning result. Inspect assembly to see why.

## Checkpoint
What happens to the tail when n is not divisible by lane count? Why may SIMD not improve bandwidth-limited AXPY? Why is an ISA-specific binary not automatically portable?

@page
# 13 / Concurrency, memory ordering and false sharing
## Correctness first
Threads share address space. A C++ data race occurs when conflicting memory accesses (at least one write) happen without a happens-before relationship, unless both accesses are atomic. Data races are UB. A mutex provides mutual exclusion and synchronization; a scoped lock prevents missing an unlock on exceptions. Atomics allow specified atomic operations, but do not make a compound invariant automatically safe. `memory_order_relaxed` gives atomicity and modification order for that object, not general publication of other data. Start with mutexes or sequentially consistent atomics until you can justify weaker ordering.

```
std::vector<double> partial(T,0.0);
std::vector<std::thread> workers;
for (size_t t=0;t<T;++t) {
  workers.emplace_back([&,t]{
    double s=0;
    size_t lo=n*t/T, hi=n*(t+1)/T; // small n in this example
    for (size_t i=lo;i<hi;++i) s+=x[i];
    partial[t]=s;
  });
}
for(auto& w:workers) w.join();
double total=std::accumulate(partial.begin(),partial.end(),0.0);
```
Use checked partition arithmetic for huge n. Each thread writes its own element, main reads after join. Avoid updating a shared atomic for every data item: contention can dominate. Thread creation has overhead; a persistent pool helps repeated short workloads. The code must handle exceptions during thread creation in production; use RAII joining or C++20 jthread. Avoid nested parallelism that oversubscribes the CPU. Deterministic reduction order can reduce run-to-run rounding variation.

## False sharing
Different threads modifying different variables on the same cache line can cause coherence traffic despite no data race. Pad or align per-thread frequently written counters to separate cache lines (check actual line size; alignment alone of an array is not enough). Better: accumulate locally and write once. Compare atomic shared, per-thread adjacent and padded counters. This is not a guarantee of speedup; measure with appropriate workloads.

## Lab 13: race and reduction
Run `lab13 race` only under TSan if available; conflicting increments are deliberately unsafe. Run `lab13 fixed` normally. Explain why the final count can be incorrect even if it happens to match once. Implement local sums with disjoint partitions, compare against serial, sweep threads 1,2,4,8 and sizes. Plot speedup and efficiency = speedup/T. Report the effect of physical cores, memory bandwidth and scheduling.

## Checkpoint
Why is a volatile counter not thread-safe? Why can an atomic counter be correct but slow? When does false sharing occur without a data race?

@page
# 14 / CUDA foundations and GPU measurement
## Execution and memory model
A CUDA kernel launches a grid of thread blocks. Threads within a block cooperate through shared memory and barriers; blocks can be scheduled in arbitrary order. NVIDIA warps commonly contain 32 threads. Divergent control flow within a warp can reduce utilization. Global-memory accesses by adjacent lanes should ideally be coalesced; shared memory can stage reusable data but introduces synchronization and bank-conflict considerations. Registers and shared memory per block affect occupancy; high occupancy does not itself guarantee performance. CPU-GPU transfers can dominate small workloads.

```
__global__ void axpy(float* y,const float* x,float a,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) y[i]+=a*x[i];
}
// n>0; device pointers allocated and initialized
axpy<<<(n+255)/256,256>>>(dy,dx,2.f,n);
cudaError_t err=cudaGetLastError(); // launch errors
// Check err, then check cudaDeviceSynchronize() for runtime errors.
```
The companion `cuda_axpy.cu` includes allocation, copies, validation and event timing. Use an NVIDIA CUDA environment: `nvcc -O3 labs/cuda_axpy.cu -o cuda_axpy && ./cuda_axpy`. No CUDA execution is expected on your M5. CUDA events time elapsed work in a stream; warm up, record start and stop in that stream, synchronize the stop, then query elapsed time. Report transfers separately and include them when comparing end-to-end workloads. Use `compute-sanitizer` for device memory errors on supported installations. Nsight Systems helps identify launch/copy/CPU bottlenecks; Nsight Compute examines kernel metrics. Availability varies by environment.

## Lab 14: from CPU to GPU
Validate AXPY first with an odd element count. Sweep sizes and block sizes (64,128,256,512) within device limits; measure kernel and end-to-end times separately. Explain why AXPY may be transfer- or bandwidth-limited. Next implement naive matrix multiplication with one output per thread, then a tiled version using shared memory and barriers. Ensure every thread in a block participates in each barrier, including boundary threads. Use bounds-checked loads and zero padding for incomplete tiles. Compare non-square shapes against CPU reference. Only attempt after core TensorLab is correct.

## Checkpoint
Why is timing a kernel launch on the host misleading? Why must `__syncthreads()` be reached uniformly by participating block threads? What does coalescing improve, and what does it not guarantee?

@page
# 15 / ML and DSP engineering case studies
## Case A: FIR filtering with a streaming contract
A causal FIR is y[n]=sum_{k=0}^{K-1} h[k]x[n-k]. In streaming mode, maintain K-1 samples of history across blocks. Resetting state at each block changes the algorithm at boundaries. A ring buffer can avoid shifting the whole history; modulo arithmetic can be a cost, so consider split contiguous loops or a mirrored buffer after correctness is established. For block length B at sample rate fs, B/fs is a block period, not total latency; include algorithmic buffering, scheduling and I/O. Report p50 and p99 processing times and deadline misses; mean alone cannot establish real-time performance.

## Case B: convolution and FFT
Direct convolution costs O(NK) for N outputs and K taps. FFT-based overlap-add/overlap-save can reduce cost for long filters, but FFT setup, padding, transform size and memory overhead matter. FFT multiplication corresponds to circular convolution; to obtain linear convolution of lengths N and K, pad to at least N+K-1 or use correct overlap-save/add. Test an impulse, all ones, a known sinusoid and random blocks. The lab implements direct causal FIR; FFT is a design extension, not an included FFT library. Compare against a trusted reference before any optimisation.

## Case C: neural inference
An inference pipeline includes input normalization, tensor allocation, operator dispatch, matrix multiplication, activations and output conversion. Batch size trades throughput for latency. Fusing operations can reduce intermediate allocations and memory traffic. Quantization introduces error: an affine mapping q=round(x/scale)+zero_point with clipping needs calibration, correct accumulator widths and dequantization. Evaluate task quality as well as latency; do not compare different accuracy targets as if equal. For TensorLab, first benchmark a correct float64 MLP, then consider float32 as a controlled experiment.

## Lab 15: streaming correctness
Run lab15. Compare whole-signal FIR against chunked FIR with persistent state and against deliberately reset state. Test arbitrary chunk boundaries, including length 1 and empty chunks. Measure performance only for matching outputs. Implement a ring buffer and verify impulse response. Bonus: connect a trained TensorLab model to a simple DSP feature extractor, but keep signal processing and inference tests separate.

## Capstone deliverable
Write a reproducible engineering report: problem and mathematical spec; reference tests; failure analysis; profiling evidence; optimisation hypothesis; baseline and variant code; raw benchmark results; numerical tolerances; speedup; limitations; rejected alternatives. Include one deliberately unsuccessful optimisation and explain why it did not help. This is more valuable in an interview than a collection of unexplained benchmark numbers.

@page
# Appendix / Interview and reference toolkit
## The debugging decision tree
Build failure: compiler or linker? Runtime failure: reproduce with symbols and minimal input; sanitize. Wrong output: inspect invariants, shapes, reference and numerical domain. Intermittent failure: preserve seed, inspect ownership and concurrency; TSan. Slow correct output: benchmark, profile, isolate bottleneck, change one thing, validate and remeasure. Release-only failure: examine UB, assertions with side effects, optimizer assumptions and timing.

## Interview questions to rehearse aloud
1. Explain a use-after-free involving a tensor view. 2. Derive strides for a rank-3 tensor. 3. Why is reverse-mode AD efficient for a scalar loss? 4. How do broadcasting gradients reduce? 5. Why use log-sum-exp for cross entropy? 6. How do cache tiles improve GEMM? 7. Why might SIMD not speed up a loop? 8. What is a data race? 9. Why is CUDA event timing different from wall-clock timing? 10. How would you design an experiment to decide if an optimisation is worthwhile? Answer with a concrete example from your own project, then discuss limitations.

## Further reading (official and canonical resources)
C++ reference: https://en.cppreference.com/ (language and standard library reference).
GDB manual: https://sourceware.org/gdb/current/onlinedocs/gdb.html
LLDB tutorial: https://lldb.llvm.org/use/tutorial.html
Clang sanitizers: https://clang.llvm.org/docs/AddressSanitizer.html ; https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html ; https://clang.llvm.org/docs/ThreadSanitizer.html
GCC optimization options: https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html
LLVM vectorizers: https://llvm.org/docs/Vectorizers.html
Linux perf: https://perf.wiki.kernel.org/
Apple Instruments: https://developer.apple.com/documentation/xcode/instruments
Google Benchmark: https://github.com/google/benchmark
Operating Systems: Three Easy Pieces: https://pages.cs.wisc.edu/~remzi/OSTEP/
NVIDIA CUDA programming guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
PyTorch autograd mechanics: https://docs.pytorch.org/docs/stable/notes/autograd.html
PyTorch broadcasting: https://docs.pytorch.org/docs/stable/notes/broadcasting.html

These are reference reading links; versions and available hardware events vary. The labs use intentionally small, self-contained implementations. Never substitute them for production libraries without further validation.
