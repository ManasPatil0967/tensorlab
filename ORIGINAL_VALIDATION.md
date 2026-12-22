# Validation record
Authoring environment: Linux x86-64, GCC and Clang, CMake, Python/PyTorch, headless Chromium. No Apple Silicon or NVIDIA CUDA hardware was used for these checks.

- All 15 CPU lab targets built in Release mode; their default/safe runs exited successfully (lab14 is a pointer to the CUDA example). Deliberate bug modes are exercises, not part of the safe-run smoke test.
- TensorLab reference: all five CTest milestone groups passed in Release and in a Clang ASan+UBSan Debug build. All five starter groups initially fail as intended because implementation tasks are TODOs.
- Independent PyTorch float64 oracle: logits, mean cross entropy, input/weight/bias gradients, convolution and input/kernel gradients all matched at atol 1e-10 / rtol 1e-9 for the included fixed examples. These are finite test cases, not proof of general correctness.
- Synthetic quadrant classifier: training loss fell from 0.706618 to 0.0202992 (epochs 0–200); held-out accuracy 0.960938 on 512 independently generated points, in the authoring environment. No claim of MNIST accuracy.
- GEMM benchmark ran with n=127, tile=32; naive, reordered and blocked outputs matched its numerical checks. Timings are local and not included as universal results.
- Optional MNIST C++ and PyTorch training programs exercised on a 12-row artificial CSV with 784 pixels per row; real MNIST export/download and training were not run.
- Interactive course: JavaScript syntax check and headless Chromium smoke test for lesson navigation, quiz feedback, cache traversal, stride calculation, progress completion and in-session notes; direct file navigation was blocked by the authoring browser policy, so cross-reload localStorage persistence was not verified. No C++ execution in browser, no backend deployment.
- PDF files rendered for visual layout review. The Markdown sources are included for editing.

Not verified on target hardware: macOS LLDB/Instruments, Linux perf hardware events, Valgrind, ThreadSanitizer, explicit AVX/NEON paths, or CUDA compilation/execution; use the documented commands on appropriate hosts. The reference engine deliberately omits PyTorch-level mutation/version tracking, dtype/device support and industrial kernel optimization. No production safety or performance guarantee is implied.
