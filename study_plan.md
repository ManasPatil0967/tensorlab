# Four-week core schedule (six sessions per week)
Each session: 25 minutes theory, 45–60 minutes lab, 60–90 minutes TensorLab implementation or review. Keep separate DSA and MTP blocks; extend this schedule if necessary rather than rush. The full textbook is a semester-sized resource, not a demand to finish all advanced labs in four weeks.

| Session | Reading + lab | TensorLab / outcome |
|---|---|---|
| 1 | Ch 1 build pipeline | CMake debug build, repo and notebook |
| 2 | Ch 2 memory | Shape validation, checked product |
| 3 | Ch 3 debugger | Node ownership and storage |
| 4 | Ch 4 UB | Strides, tests, scalar shape |
| 5 | Ch 5 sanitizers | Stage 1 pass, ASan |
| 6 | Review + oral defence | Stage 2 add / broadcast |
| 7 | Ch 6 numerical errors | multiply, reductions, reshape |
| 8 | Ch 7 benchmarks | matmul forward, Stage 2 pass |
| 9 | Scalar autodiff | Graph structure, scalar chain rule |
| 10 | Debug shared graph | topological traversal, leaf grad |
| 11 | Gradient checks | broadcast VJPs and matmul VJPs |
| 12 | Review | Stage 3 pass, finite differences |
| 13 | Ch 8 profiling | ReLU and linear layer |
| 14 | Ch 9 architecture | stable cross entropy |
| 15 | Ch 10 cache | Conv2D forward/backward |
| 16 | Ch 11 compiler | Stage 4 pass, PyTorch oracle |
| 17 | Ch 12 SIMD | SGD + Adam |
| 18 | Review | Stage 5 pass, train demo |
| 19 | Ch 13 concurrency | held-out evaluation, linear baseline |
| 20 | Ch 15 FIR | baseline benchmark of your own matmul |
| 21 | GEMM experiment | tiling sweep, correctness checks |
| 22 | Profiling review | one data-backed optimization |
| 23 | Reproducibility | all tests release + sanitizer, report |
| 24 | Oral defence | final report, retrospective and January plan |

CUDA (Ch 14), full MNIST, advanced SIMD and multithreaded kernels are extension work. If stage 3 or stage 4 is not solid by week 3, postpone optimisation. Do not trade correctness for a calendar milestone.
