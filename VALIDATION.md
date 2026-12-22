# Checks on the guided edition

The new runner and workbook were tested on Linux x86-64 using GCC 14.2 and headless Chromium. Original course validation notes are preserved separately in ORIGINAL_VALIDATION.md.

- With the original unimplemented starter, the independent warm-up and language experiments ran. Check 01 reported the expected TODO. The first check only calls numel.
- In a separate testing copy with the supplied reference implementation in the starter position, checks 01 through 22, all five original stage groups and the training demo passed in debug, optimized and address/undefined-behavior sanitizer builds. The synthetic run reached 0.960938 held-out accuracy here. This is a check of the harness against the supplied implementation. You still need to write and check your own implementation.
- LeakSanitizer could not inspect processes in this environment. Leak detection was disabled for the reported ASan/UBSan run only. The distributed runner does not disable leak checking. The weak-pointer lifetime test covers one specific ownership problem and cannot rule out other leaks.
- The guided release timing tool compared full forward values and both gradient arrays and produced nine samples per mode. The original GEMM tool ran at n=127 and tile=32. No universal performance result is implied.
- Browser checks covered all 26 lessons, desktop and narrow layouts, right and wrong prediction feedback, local note persistence, exporting and importing a JSON notebook, opening the original Academy, and navigating between lessons. Local file persistence varies by browser. Export a backup.
- No macOS hardware, Safari, PyTorch comparison, MNIST or CUDA run was used to verify the new edition. The optional original resources are included for independent use.
