# C++ Engineering Academy + TensorLab
A four-week core course and longer extension track, built for ML/DSP placement preparation. Start with the textbook, then the corresponding runnable lab, then the project. C++17, standard library, CMake; no third-party C++ dependencies for CPU labs.

## Start here
1. Open `interactive/index.html` in a modern browser. It works offline, includes lessons, quizzes, notes, calculators and progress saved to local browser storage (where available). It does not execute C++ code or sync accounts. Run C++ in your terminal.
2. Read `textbook/handbook.md` (or the PDF included with this package). Follow the matching numbered lab under `labs/`. Use the solution notes only after an attempt.
3. Read `tensorlab/guide.md` (or PDF). Implement `tensorlab/starter/tensor.cpp`, NOT the reference file. The public header is shared; keep its API stable while completing the exercises.
4. Fill in `report_template.md` with your own evidence. Use the `study_plan.md` for the daily sequence.

## Terminal quick start (macOS / Linux)
```sh
# in this directory
cmake -S labs -B build/labs -DCMAKE_BUILD_TYPE=Debug
cmake --build build/labs -j
./build/labs/lab01
./build/labs/lab03
cmake -S labs -B build/asan -DLAB_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/asan -j
./build/asan/lab02 stale  # intentionally faulty, run in isolation
./build/asan/lab02 fixed
cmake -S tensorlab -B build/tensor -DCMAKE_BUILD_TYPE=Debug
cmake --build build/tensor -j
ctest --test-dir build/tensor -R reference --output-on-failure
./build/tensor/test_starter 1 # initially fails; implement stage 1
./build/tensor/test_starter 2
./build/tensor/train_reference
```
Run `ctest --test-dir build/tensor -R starter --output-on-failure` after all stages. Tests report failures explicitly, even in release builds. All starter stages deliberately fail initially. The reference demonstrates the educational implementation, not production PyTorch compatibility.

## Performance
```sh
cmake -S labs -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j
./build/release/lab07 1048576
./build/release/lab10 1024
./build/release/lab13 fixed 4
cmake -S tensorlab -B build/tl-release -DCMAKE_BUILD_TYPE=Release
cmake --build build/tl-release -j
./build/tl-release/gemm_bench 127 32
```
Do not run the deliberately buggy `stale`, `bounds`, `overflow`, `bad` and `race` modes without the corresponding instrumentation. ASan/UBSan cover the first four; TSan is separate for the race example. Tool availability varies. The safe modes are the defaults. `lab14` is an instruction stub; CUDA example is `labs/cuda_axpy.cu`.

## External validation (optional Python environment)
```sh
python -m venv .venv
source .venv/bin/activate
pip install torch
python tensorlab/tools/compare_torch.py build/tensor/oracle_starter
# Optional MNIST extension; needs torchvision and network to download dataset
pip install torchvision
python tensorlab/tools/mnist_export.py --out mnist --train 2048 --test 512
./build/tl-release/train_mnist_starter mnist/train.csv mnist/test.csv 5
python tensorlab/tools/mnist_baseline.py mnist/train.csv mnist/test.csv 5
```
MNIST uses a small reproducible subset; no dataset bundled. Python and C++ baselines have the same splits and architecture, but differing random initializations and batch order. Do not tune on the test subset. The default included nonlinear quadrant training task requires no external data or Python.

## Integration into Placement Prep Lab
Copy `interactive/index.html` to a static route such as `/courses/cpp-engineering/index.html` and make the ZIP available for authenticated downloads within your own deployment. The page contains its own CSS and JS, no CDN or backend. Progress is per browser/origin, not tied to your existing user accounts. For account-wide progress, replace the localStorage adapter with authenticated API calls in your own application. For an online compiler, integrate a separate sandbox with process, time, memory, filesystem and network limits; never execute submitted code inside the web server process. This package does not alter or deploy your existing platform.

## What is validated
See `VALIDATION.md` for exact checks actually performed in the authoring environment. The course assumes recent compilers; macOS-specific debugger/profiler flows, CUDA kernels, TSan and real MNIST training require validation on the target environment. Benchmark times are machine-specific, not promised speedups. Official reference links appear in the textbook appendix.
