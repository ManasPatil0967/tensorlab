# TensorLab • Guided edition

Open **TensorLab_Guided.html** in this folder. It works offline in a modern browser. The original Academy is under the Academy button and in interactive/index.html. The guided text is also available in guided/Workbook.md.

## First session

Extract the whole ZIP. On macOS or Linux, open a terminal in the folder containing learn. A C++17 compiler and a POSIX shell are enough for this path. No CMake, Python, PyTorch or external data is needed for the core checks. On macOS, if c++ is missing, install the Command Line Tools with `xcode-select --install` and finish the installer before continuing. If the executable bit was lost, run `chmod +x learn` or use `sh learn 00`.

```sh
c++ --version
./learn 00
```

Read guided/warmup.cpp, change one line as directed and predict what changes. You may stop there. Next, run `./learn 01` and expect a TODO error. Edit **tensorlab/starter/tensor.cpp** in your own editor. Start with numel alone. Keep the declarations in tensorlab/tensor.hpp stable. Run the check again. No other function is needed for PASS 01.

## Learning loop

Predict one number, derive the rule on paper, write a small change unaided, run one check, then make a test of your own in guided/mine.cpp. Use `./learn mine` to run your tests. Record the first unexpected value and the regression test. Close the guide and try to explain the rule. Hints and the worked reasoning can be opened after an attempt. A completed checkbox is your own judgement. The page never reads terminal output. Export your notebook regularly, especially before moving the HTML file or changing browsers. The original Academy keeps separate progress. The Markdown workbook contains the prediction answers in plain text.

## A C++ bridge when you need it

Run `./learn bridge` and open guided/bridge.cpp. You can use this separate program without touching any TensorLab function. Read just the section that fits the current exercise.

- Lessons 01–04. Predict the sizes created by parentheses, braces and reserve. Change the first 3 to 5 in each case. Only one size changes. Explain why writing empty[0] after reserve would be invalid.
- Lesson 06. Track what happens to first.at(0) through both range loops. Change the first loop variable to a reference. Predict the final value before rerunning.
- Lessons 11–13. The calibration function returns an operation that runs later. Write a third calibration with a negative gain. Then keep one extra shared pointer outside the braces around row. Check whether the weak observer reports expiry. Release the extra owner and check again.

## Commands and scope

Run `./learn help` for the command list. Run `./learn through 10` for checks 01–10. `./learn stage 2` runs only original Stage 2. Use `./learn --san stage 2` to add ASan and UBSan on a supported compiler. `./learn --fast 24` measures your implementation. `./learn 25` runs guided checks 01–22, the original five groups and the training demo. Performance requires separate evidence. Build artifacts stay under build/guided-*. Switching compilers is possible with CXX=clang++ or CXX=g++. Only one run should build a given mode at a time.

The guided route is self-paced. Original scheduling suggestions in study_plan.md and the project guide are optional. ACADEMY.md has the original CMake instructions for the general labs, reference tests, Python oracle and MNIST. Use the original textbook for depth, tensorlab/guide.md for the concise specification and report_template.md for your experiments. The old solutions and tensorlab/reference directory are included for comparison after an independent attempt. The guided runner links only your starter for project work. If you already have your own implementation, keep your working copy safe and bring your edits to the new starter only after comparing headers. Never overwrite your work by extracting over an existing folder.
