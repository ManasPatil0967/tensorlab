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


# Warm-up

## 00 · Who owns the samples?

**guided/warmup.cpp**

If two variables start with the same three samples, will a write through one change the other? Settle that question with a short C++ experiment before opening the engine.

A C pointer tells you where a value lives. A C++ type can also tell you who keeps it alive. A vector owns its elements. A reference gives an existing object another name. A shared pointer is itself a small value you can copy, and those copies keep the same object alive.

```
using Row = std::vector<double>;
Row signal{3, 5, 8};
auto copy = signal;
auto& alias = signal;
auto owner = std::make_shared<Row>(signal);
auto second = owner;
copy[0] = 11;
alias[0] = 17;
second->at(0) = 23;
```

**Predict** — How many shared owners of the heap row exist immediately after the last write?

**Work it out** — Sketch three rows of boxes. The vector copy gets its own boxes, the reference stays with the original, and make_shared constructs a third vector from the original contents. After all writes the first samples are 17, 11 and 23. The second pointer still owns that third vector even if the first pointer goes away.

### At your editor

1. In the extracted folder run the warm-up once and read both lines of output.
2. Change only `auto& alias` to `auto alias` in the warm-up. Predict all three samples again, save and rerun.
3. Restore the ampersand. Draw two Tensor handles that should share a single Node. Leave the engine untouched today if this is enough.

```sh
./learn 00
```

**First hint** — Point at each name in the warm-up and say “object”, “reference” or “pointer”. Count owners of the heap row separately from the number of names in the program.

**C++ detail** — The arrow in `second->at(0)` follows a pointer and then calls the vector’s bounds-checked accessor. The dot in `owner.use_count()` calls a member of the pointer object itself.

**When it fails** — If the original still prints 17 after removing &, confirm you edited the extracted copy and saved it. A copied vector has no write path back to signal.

**Prediction check** — 2. Count owner and second. Neither signal nor alias points to the heap row created by make_shared.

**Try a different input** — Move the construction of owner below the write through alias. Remove the write through second. Predict the first sample in the heap row and explain when it was copied.

**Explain from memory** — Draw the three distinct vector objects and label each name. A successful first sitting ends here.


# Storage & ownership

## 01 · How many samples fit?

**numel**

Translate one familiar operation from C into the language of the project. Your entire edit is one function. Leave every other TODO in place.

Think of two channels, three frames per channel and four samples per frame. You would allocate 24 sample slots in C. A Shape describes that nesting without fixing the number of loops. Rank counts axes. Element count multiplies their lengths. A scalar already occupies one slot before any axes are introduced.

```
using Shape = std::vector<size_t>;
// Name the parameter here.
size_t numel(const Shape& shape) {
    // Your first implementation goes here.
}
```

**Predict** — How many values does shape [4,1,3] need?

**Work it out** — Start with one sample. Adding an axis of length 2 makes two copies. Adding length 3 makes six, then length 4 makes 24. With no axes there were no multiplications, so the starting value survives. This explains why shape {} represents a scalar and why [0] needs a separate policy.

### At your editor

1. Run the check before touching the stub. Locate `size_t numel(const Shape&){todo();}` inside namespace tl.
2. Name the argument in the definition. Write the count for positive, representable shapes. Do not change tensor.hpp or delete the shared todo helper.
3. Run again. In guided/mine.cpp add one different shape and a scalar case, then run `./learn mine`. Add overflow protection in the next lesson before experimenting with large inputs.

```sh
./learn 01
./learn mine
```

**First hint** — Write a trace with columns for the next extent and the count before and after reading it. For [3,4] your count column must have three entries including the initial state.

**C++ detail** — The alias Shape is shorthand for std::vector<size_t>. The variable name after & belongs to your function definition. A range loop such as `for (auto sample : row)` takes a copy of each element. For a small integer extent that is fine. The ampersand in `const Shape&` borrows the vector and prevents writes through that parameter.

**When it fails** — A result of zero for every input points to your starting value. Returning 3 for [2,3,4] suggests you counted axes. An undeclared shape usually means the parameter in the definition is still unnamed.

**Prediction check** — 12. Each of the four groups contains one row of three. A singleton axis changes rank while preserving count.

**Try a different input** — Compare {} and [1,1,1]. Which properties coincide? Name a later operation where rank will matter.

**Explain from memory** — Explain the initial value without mentioning a programming language. Stop after PASS 01 if you want a short session.


## 02 · Reject an impossible allocation

**numel**

An unsigned product can wrap into a plausible small count. Decide whether the next multiplication fits while you still have the unmodified factors.

Use an imaginary machine whose highest count is 31. With 7 elements and an incoming extent of 5 you would need 35 slots. Integer division tells you that at most six complete groups of five fit. Asking the question before the multiplication preserves the evidence you need.

```
limit = 31
before    extent    limit / extent    decision
     6         5                 6    fits
     7         5                 6    reject
    31         1                31    fits
```

**Predict** — On that machine, what is the largest safe running count before multiplying by 4?

**Work it out** — For positive d, n·d ≤ L exactly when n ≤ floor(L/d). The equality case is legal. Zero must be handled first because the division itself then has no meaning. A valid count can still exceed available RAM or a vector’s maximum capacity. Test huge numbers with numel alone.

### At your editor

1. Add the header for numeric limits. Identify the limit of the actual count type.
2. Reject zero with std::invalid_argument and an excessive product with std::overflow_error. Give each failure a useful message.
3. Exercise an exact boundary and its first failing neighbour in your own check. Rerun 01 as a regression.

```sh
./learn 02
```

**First hint** — Do the entire argument with a maximum of 15 first. Find all allowable first factors for a second factor of 3. Which comparison rejects exactly the others?

**C++ detail** — Use `std::numeric_limits<size_t>::max()` from <limits>. Throwing a standard exception exits the current function and lets a caller decide how to report the failure. An assert may disappear in a release build.

**When it fails** — If an exact maximum fails, inspect the equality case. If division faults, check the zero guard. Unsigned wrap is defined arithmetic in C++ and ordinary UBSan does not have to flag it.

**Prediction check** — 7. Integer division rounds down. Seven groups need 28 slots and eight need 32.

**Try a different input** — Show why testing whether the wrapped result is smaller than the first operand misses a case. Use five unsigned bits and try 12 × 4.

**Explain from memory** — Record one accepted boundary and one rejected boundary. Demonstrate neither case allocated an array.


## 03 · Turn coordinates into addresses

**strides**

A toy recording has two channels, three frames per channel and four samples per frame. How far through memory does one move along each axis take you?

Use shape [2,3,4] with four samples per frame. The final coordinate moves by one sample. Advancing a frame skips four samples. Advancing a channel skips three complete frames. A stride is measured in elements here. Multiplying by sizeof(double) would convert that distance into bytes.

```
shape         [2, 3, 4]
strides       [12,4, 1]
coordinate    [1, 0, 2]  →  1×12 + 0×4 + 2 = 14
decode 14     [14/12 % 2, 14/4 % 3, 14/1 % 4]
```

**Predict** — For [2,3,4], what is the flat offset of [1,1,2]?

**Work it out** — For an axis j, all trailing axes cycle completely before j changes once. Their product is its stride. Integer division drops faster axes, then taking the remainder removes slower axes. This is the same carry rule as decimal notation, with a different base at each position.

### At your editor

1. Validate the shape with the count routine. Decide the length of your stride vector for rank zero before writing any index.
2. Fill strides from the fastest axis toward the slowest. Use a loop that cannot wrap below zero. Check [2,1,3,4].
3. In mine.cpp decode each offset from 0 to 23 and re-encode it. Verify the same offset returns. Keep this experiment for broadcasting.

```sh
./learn 03
```

**First hint** — For a scalar, how many strides should be written? For a vector, what is the first value you can write without reading an extent? Build a longer shape by prepending one axis at a time.

**C++ detail** — `Shape s(3,1)` creates three ones. `Shape s{3,1}` lists two values. Also, a size_t loop condition such as `i >= 0` is always true. A countdown can track how many positions remain.

**When it fails** — If the first stride equals the full count, you included the current extent too early. If only the scalar crashes, look for a last-element access on an empty vector.

**Prediction check** — 18. One block of 12, one row of 4 and two more samples.

**Try a different input** — Give two distinct valid shapes with identical row-major strides. Explain what information a stride vector alone loses.

**Explain from memory** — Decode 19 without a calculator and draw the next coordinate after it. Explain why the last axis wraps first.


## 04 · Build one valid leaf

**Node · Tensor constructor · accessors**

A Tensor variable is a handle. Decide what must already be true about its Node before anyone is allowed to read a sample.

The header forward-declares Node so a caller can hold a pointer without knowing the storage layout. Its definition belongs in the starter source. Each valid leaf needs a shape, a flat value buffer, a tracking flag and gradient storage. A fresh leaf has no parents. A constant needs no gradient slots.

```
Tensor x({1,2}, {2,5}, true);
Tensor c({}, {7});
// x.size() is 2, x.shape().size() is 2 by coincidence.
// Compare a [2,3] tensor before generalising.
```

**Predict** — A trainable [2,3] tensor and a constant [2,3] tensor are created. How many gradient slots exist altogether?

**Work it out** — Construct a hypothetical [2,3] with five supplied values. If that object escaped, offset 5 would be legal by shape and invalid by storage. Reject the mismatch before creating gradient storage. After validation you may transfer ownership of the supplied vectors. Check what you still need from them first.

### At your editor

1. Replace the empty Node definition with your chosen fields inside namespace tl. Decide how a leaf will be recognised until graph edges arrive.
2. Name the by-value constructor arguments. Allocate a Node with std::make_shared, validate count and initialise every field. Reject null in the pointer constructor too.
3. Implement shape, data, grad, size, requires_grad and is_leaf. Return references to storage held by the Node. Try a constant scalar, a tracked vector and a bad constructor.

```sh
./learn 04
```

**First hint** — Write the public return types beside the Node fields they refer to. Before writing the constructor, say how each field will be initialized in both branches of the tracking flag.

**C++ detail** — `Data a(4,0.0)` creates four values. `a.reserve(8)` changes capacity and leaves size at four. `std::move` lets a destination take resources. A moved-from vector remains valid with unspecified contents.

**When it fails** — An empty gradient on a trainable tensor can mean reserve was used in place of creating elements, or the length came from an already moved vector. A reference to a local vector dangles on return.

**Prediction check** — 6. The trainable leaf has one slot per value. The constant has an empty gradient vector.

**Try a different input** — Why is returning const Data& from data() safe while the node lives, but binding it through a temporary Tensor and keeping it can be unsafe?

**Explain from memory** — Write your leaf invariant as three statements. Reconstruct the constructor’s order from those statements alone.


## 05 · Make a copy mean something

**set_data · zero_grad**

An optimizer will receive copies of parameter handles. A step through one copy must affect the network that supplied it.

Copying a Tensor copies its shared pointer. Constructing a fresh Tensor from shape and values makes a new Node. The distinction is visible even when all numbers match. An update should replace the values in the shared Node after validation. Rebinding one handle breaks the agreement with the other owners.

```
Tensor a({2}, {3,5}, true);
auto b = a;
Tensor c(a.shape(), a.data(), true);
b.set_data({8,9});
```

**Predict** — After the snippet, what does c.data()[0] return?

**Work it out** — Before the write there are two Nodes and three handles. Afterwards a and b both read [8,9], while c reads [3,5]. If a rejected replacement of length one changes either value, the failure path has corrupted the original state. Validate the request first.

### At your editor

1. Implement set_data with a leaf check and a size check. Preserve the existing Node identity, shape and gradient state.
2. Implement zero_grad so an allocated gradient stays the same length and a constant stays empty. A later test will exercise nonzero gradients.
3. Compare node identities and values before and after a rejected write. Use a scope so all graphs are gone before changing any parameter.

```sh
./learn 05
```

**First hint** — Which object should be identical for a and b after the update? Print identities and sizes separately from values. Try clearing a vector and compare its size with filling it with zeros.

**C++ detail** — `auto v = a.data()` makes a value copy. `const auto& v = a.data()` borrows the vector. Iterators and pointers to its elements can become invalid on replacement. Use <algorithm> for std::fill.

**When it fails** — If b changes while a stays fixed, print a.node().get() and b.node().get() before and after. Different addresses after a write often mean a new Node was allocated.

**Prediction check** — 3. The fresh constructor took its own values before b changed the shared Node.

**Try a different input** — Describe the wrong derivative you could get from x² if x changed from 3 to 5 between forward and backward. This engine has no version counter.

**Explain from memory** — Explain why an optimizer can store vector<Tensor> by value. Identify the separate rule that prevents stale gradients.


## 06 · Create reproducible inputs

**zeros · randn · stage 1**

Build two tiny factories. Their job is to produce valid leaves under exactly the same rules as the public constructor.

A factory knows how to generate data. The constructor knows which data is acceptable. Keep those responsibilities separate so adding a validation rule later does not create three subtly different kinds of leaves.

```
Experiment A   randn([8], 91)
Interruption   randn([8], 17)
Experiment B   randn([8], 91)
Compare A and B element by element in one build.
```

**Predict** — If you create a trainable scalar with zeros({}, true), how many gradient entries should it have?

**Work it out** — A pseudo-random engine has state. Its seed defines a starting point, and each draw advances that state. A normal distribution can keep its own spare draw. Local engine and distribution objects give each call a fresh start. Different standard libraries can implement normal sampling differently.

### At your editor

1. Generate a zero buffer of the validated count and pass through the tracking flag.
2. Use <random>, a local std::mt19937 and std::normal_distribution<double>. Fill an existing buffer, then create the Tensor. Try the interruption experiment.
3. Run the original Stage 1 tests under sanitizers. Write your own rank-five and overflow checks in mine.cpp. Stop and review before operators.

```sh
./learn 06
./learn through 06
./learn --san stage 1
```

**First hint** — Try a plain vector with four slots and replace each slot by the integer 7 in a range loop. Once you see four sevens, substitute a draw from the distribution.

**C++ detail** — A loop variable declared as `auto x` receives a copy. A loop variable declared as `auto& x` writes the actual slot. Ask where a generated sample goes after each iteration.

**When it fails** — If all samples are zero, inspect one slot immediately after the loop. If equal seeds disagree, look for state shared across calls. A repeated identical value suggests a generator reset inside the loop.

**Prediction check** — 1. Rank zero still stores one value. The flag asks for a matching gradient.

**Try a different input** — Call randn twice with different shapes holding the same number of elements and the same seed. What should agree for your chosen implementation? What should differ?

**Explain from memory** — Close your editor and explain how a [2,3] tensor can have two handles, six values and no gradient entries. Reopen only to verify.


# Forward operators

## 07 · Reshape without rearranging

**reshape · sum · mean**

Keep one flat sequence fixed and change the questions you ask about it. First reinterpret rows, then reduce all samples to a scalar.

Reshape in this engine copies values in their existing order. The new row boundaries can change what a coordinate means. A reduction instead consumes every value to produce one. Return shape {} for both reductions. Empty shapes are valid, and empty buffers are excluded by the positive-extent contract.

```
old rows     [1 2 3] [4 5 6]
new rows     [1 2] [3 4] [5 6]
flat order   1 2 3 4 5 6
sum          21     mean 3.5
```

**Predict** — Reshape the values 1 through 6 from [2,3] to [3,2]. What is the new value at [1,0]?

**Work it out** — Consider [0.5,1,−3,4]. Starting with an integer accumulator can truncate the fraction during every assignment. A floating accumulator retains 2.5 and a mean of 0.625. Fractional cases reveal mistakes that all-integer examples can hide.

### At your editor

1. Check element counts and create independent output storage for reshape. Reject changing six values to five.
2. Use a double accumulator to implement sum. Implement mean directly or reuse the sum value and divide by a floating count. Multiplication is still a TODO here.
3. Check both scalar shape and scalar value. Try round-tripping through a different shape. You will add graph edges in M3.

```sh
./learn 07
```

**First hint** — Manually accumulate [0.5,0.5]. First draw a box that can hold only integers, then repeat with a box that can hold a double. Compare each partial result.

**C++ detail** — With std::accumulate in <numeric>, the initial value determines the accumulator type. Compare `0` and `0.0`. Also save an intermediate Tensor in a named variable if you plan to keep a reference to its values.

**When it fails** — If the sum succeeds but mean is zero, look for integer division in a reciprocal. If the test hits TODO, check whether mean calls a future operator.

**Prediction check** — 3. The new row stride is two, so the offset is two. Zero-based offset two contains the third sample.

**Try a different input** — Compare reshape([2,3] → [3,2]) with an actual transpose. Give the flat sequence for each and identify the first differing offset.

**Explain from memory** — Explain what work copying reshape performs and how much additional data storage it consumes. Which lifetime question would a view introduce?


## 08 · Follow one pair of values

**operator+ · operator***

Implement elementwise arithmetic for equal shapes. You can finish a real operator before solving the general indexing problem.

For equal contiguous shapes, output position k reads position k in each input. That observation lets you isolate arithmetic and allocation from address translation. A new output must leave both input buffers intact, even if the two arguments are the same handle.

```
k    left   right    add    multiply
0      1       5      6        5
1     -2       6      4      -12
2      4      -1      3       -4
```

**Predict** — Keep the left vector and change the middle entry of the right vector to −3. What is the new product at offset 1?

**Work it out** — The input and output offsets coincide only because the shapes and layouts coincide. Two buffers of length six could represent [2,3] and [3,2]. Pairing those blindly would hide an invalid shape combination.

### At your editor

1. Name the const Tensor& arguments in both definitions. For this experiment reject unequal shapes. Check rank-zero inputs too.
2. Allocate the result once. Write a single pass that takes a pair of input samples and stores one output sample. Keep the choice of operation separate from the address calculation.
3. Test x+x, x*x and the original values of x. Keep a helper private to the source file if it improves clarity. M3 will give this helper a second job.

```sh
./learn 08
```

**First hint** — Start with one pair of scalars. Move the same operation inside an offset loop. Which quantities depend on the offset and which remain constant?

**C++ detail** — An overloaded free function makes `a+b` call `operator+(a,b)` here. The return value is a Tensor with its own Node. A const reference parameter gives read access to the handle without copying the whole buffer.

**When it fails** — A crash on the first write after reserve suggests the output vector still has length zero. A changed input indicates an alias where you wanted fresh storage.

**Prediction check** — 6. The left value is −2. Multiplying two negative numbers gives 6.

**Try a different input** — Use [2,3] and [3,2] as a counterexample to checking only size. Find a pair of unequal shapes that should become legal in the next lesson.

**Explain from memory** — Count reads, writes and arithmetic operations per sample. Name the only part of this loop that has to change for broadcasting.


## 09 · Broadcast by reusing addresses

**binary operations · offset maps**

Add one gain or bias per feature across a batch. Build the read addresses on paper before touching the arithmetic.

Line up axes from the right. A missing axis behaves like length one. Equal extents are compatible, and an extent of one can be reused. Every other pair is an error. An input with length one along an axis always reads coordinate zero along that axis.

```
out offset     0  1  2  3  4  5
A offset       0  0  0  1  1  1
B offset       0  1  2  0  1  2
A = [10,20]    B = [1,2,3]
out values    11 12 13 21 22 23
```

**Predict** — For A shaped [2,1] and B shaped [3], which flat offset of A supplies output [1,2]?

**Work it out** — For [2,1,2] and [3,1], pad the latter to [1,3,1]. The result is [2,3,2]. Output [1,2,1] reads A[1,0,1] at flat offset 3 and B[2,0] at offset 2. A scalar has no axes to sum, so its offset always stays zero.

### At your editor

1. Write one shape combiner. Reject incompatible axes before allocating. Test [2,3]+[2] and the reverse order.
2. For each output offset, decode its coordinates with lesson 03. Ignore missing axes, force singleton coordinates to zero and re-encode with input strides. Print the two maps for the trace.
3. Use the same maps for both arithmetic operations. Remove the temporary equal-shape restriction. Check a scalar on the left and a singleton in the middle.

```sh
./learn 09
```

**First hint** — Write three rows for each axis, with the two input lengths above the output length. Then temporarily replace each input value by its offset so that the output reveals where reads came from.

**C++ detail** — When a size_t difference could go negative, compare ranks before subtracting. You can also iterate over actual input axes and add the nonnegative rank difference to find the matching output axis.

**When it fails** — If only the first row works, inspect the left map at offset 3. If a trailing feature bias behaves like a column, inspect which side you padded. Compare addresses before values.

**Prediction check** — 1. The column in A is always zero. Moving down one row of length one gives offset one.

**Try a different input** — For [2,1,4] and [3,1], write all input coordinates used at output [1,2,3]. Estimate the memory for two size_t maps at a million outputs on a 64-bit machine.

**Explain from memory** — Explain why two input reads can use the same address while two output writes must still reach different addresses.


## 10 · Build a matrix product

**matmul · stage 2**

A linear layer needs a separate dot product for each output position. Write one dot product by hand and generalise it to a rectangle.

For A[M,K] and B[K,N], choose an output row i and column j. The shared axis k disappears because you sum over it. Row-major A advances one element as k changes. B steps by its row width N. The output row width is N too.

```
A = [1 2 3]    B = [1 0]
    [4 5 6]        [0 1]
                   [1 1]
C[0,0] = 1×1 + 2×0 + 3×1 = 4
C[0,1] = 1×0 + 2×1 + 3×1 = 5
```

**Predict** — For these matrices, what is C[1,1]?

**Work it out** — For C[1,0], read A offsets 3,4,5 and B offsets 0,2,4. Store 10 at C offset 2. Keeping row widths written beside each buffer prevents a square example from accidentally validating the wrong width.

### At your editor

1. Validate rank two on both inputs before looking up the inner dimensions. Reject a mismatch. Use checked output count for [M,N].
2. Choose one output at a time. Reset a double accumulator for that output, contract over k, then store once. Keep the simple version for the performance comparison.
3. Test a 2×3 times 3×1 and a 1×3 times 3×2. Then rerun all earlier guided checks and the original Stage 2 under sanitizers.

```sh
./learn 10
./learn through 10
./learn --san stage 2
```

**First hint** — Write the first dot product with explicit indices. Circle the index that changes in both operands. That index is the only one that disappears from the output.

**C++ detail** — Write names for M, K and N. The row offset for any matrix is row index times that matrix’s own width. A vector of K values is rank one here even when you think of it as a column.

**When it fails** — If row zero passes and row one fails, compare the widths used for A and C. If later columns keep growing, check where the accumulator is reset.

**Prediction check** — 11. The second row [4,5,6] meets column [0,1,1], giving 0+5+6.

**Try a different input** — Treat one row as a three-tap signal window and a column as filter coefficients. How would you arrange overlapping windows to turn an FIR calculation into one matrix product?

**Explain from memory** — Reproduce the three offset expressions unaided. Distinguish elementwise multiplication, a dot product and a matrix product by their output shapes.


# Reverse mode

## 11 · Remember how a value was made

**Node · result construction**

Your forward operators already produce numbers. Give a result enough memory of its inputs to answer a derivative question after the function that created it has returned.

An output has edges to its parents. It also needs a local operation that will accept incoming derivatives later. That delayed operation can be a C++ lambda stored in std::function. If neither parent tracks gradients, discard the graph bookkeeping. A constant can still supply a value needed by a tracked neighbour.

```
auto make_scale(double gain) {
    return [gain](double v) { return gain * v; };
}
// A tiny example outside TensorLab
auto twice = make_scale(2.0);
// twice(5) still works after make_scale returns.
```

**Predict** — For y = c*x + x with c constant and x trainable, how many distinct trainable leaves are there?

**Work it out** — Think of a stored callback for multiplication by c. When it eventually runs it needs the original multiplier. A reference to a local variable would already be dangling. Capturing the result’s own shared pointer creates a different problem. The result owns the callback which then owns the result, so neither goes away.

### At your editor

1. Try the scale example in a scratch file. Add parent storage and a callable accepting const Data& to Node. Decide how the empty callable marks a leaf.
2. Design a private way to build results with gradients when any parent needs them. Apply it to + and * first. Update is_leaf and enforce leaf-only set_data.
3. Run the scope test. It keeps a weak pointer to the output, drops all owning handles and asks if the object expired. No backward arithmetic is required yet.

```sh
./learn 11
```

**First hint** — Separate two questions. Which parents must remain alive? Which of them receive gradient writes? Test a product of a constant and a trainable scalar in both orders.

**C++ detail** — Use `[gain]` to save a value and `[&gain]` to borrow an object. A captured shared_ptr extends its pointee’s lifetime. `std::weak_ptr` observes that lifetime without extending it. Do not save a reference to a function argument in a delayed callback.

**When it fails** — If the output survives, trace each owning pointer back from the output. If tracking disappears with a constant on the left, inspect whether both flags participate in the decision.

**Prediction check** — 1. Both uses refer to the same x. The constant matters to the derivative even though it receives no gradient.

**Try a different input** — Explain why c is needed in the backward rule for c*x even when c.grad() stays empty. Could storing just its value be enough?

**Explain from memory** — Draw arrows for ownership and annotate which direction derivatives will travel. Identify one possible dangling reference and one possible cycle.


## 12 · Send a derivative backwards

**backward · scalar + and ***

Start with one number. The derivative at a node tells you how sensitive the final loss is to a small change in that node.

Write g = ∂L/∂z. For z = a·b a small change da induces dz = b·da when b is fixed. The chain rule sends g·b to a. The other edge sends g·a to b. For addition both multipliers are one. This local calculation is a vector–Jacobian product, or VJP, in its smallest form.

```
forward       u = 3×3 = 9       L = 9+3 = 12
seed          dL/dL = 1
through +     du += 1            dx += 1
through ×     dx += 3            dx += 3
```

**Predict** — Keep L = x² + x and change x to −2. What total derivative reaches x?

**Work it out** — Node identity and operand position answer different questions. Visiting x once is sufficient to process its own rule. In x*x it still occupies two operand positions. A set of unique parents alone cannot tell the derivative rule how many times each input was used.

### At your editor

1. Attach scalar addition and multiplication callbacks. Give both argument positions a contribution even when they identify the same Node. Skip writes into constant gradients.
2. For a one-element tracked loss, collect reachable tracked nodes in postorder by identity. Visit parents before appending a node. Seed the loss with a unit contribution and run callbacks in reverse order.
3. Reject a constant or multi-element root. Run the test. Confirm that a second, separate expression containing x adds to its existing gradient.

```sh
./learn 12
```

**First hint** — Draw a box for each distinct node and a line per operand position. Number the boxes in parent-first order. Use a second pass over that list to distribute derivatives.

**C++ detail** — `std::unordered_set<Node*>` can record identities while owning handles keep the Nodes alive. A recursive traversal is fine for a small experiment. For deep graphs use an explicit stack with an enter and exit state.

**When it fails** — Getting 4 often means the two multiplication edges became one. Getting 6 can mean assignment erased the direct contribution. Print each increment separately before reading the total.

**Prediction check** — -3. The two multiplication edges each contribute −2. The direct addition edge contributes 1.

**Try a different input** — For L = (x+2)·(x+2), calculate the derivative at x = −1 twice, once with two separate additions and once with a shared addition. What should change in the graph?

**Explain from memory** — Explain why the loss seed is one. Show a three-term derivative produced by exactly two local rules.


## 13 · Visit once, accumulate twice

**shared subgraphs · repeated backward**

Your first correctness test can still pass if every expression you tried looked like a tree. Reuse an intermediate and then reuse the whole graph.

Let u=x² and L=u+u. The two edges contribute to the same u. Its callback must see the complete incoming derivative before it runs. A postorder traversal followed in reverse has that property in a directed acyclic graph. A naïve recursive propagation can use a partial sum and later reuse it.

```
                            dL     du     dx
start of pass 1              0      0      0
after seed and addition      1      2      0
after multiplication         1      2     12
start of pass 2              0      0     12
end of pass 2                1      2     24
```

**Predict** — Repeat the same two backward calls at x=2 without zeroing. What is the final x.grad?

**Work it out** — Try L=u·x+u as a stronger test. At x=3 the direct path from u·x contributes u=9 to dx. The shared u receives x+1=4 and contributes 4·6=24 more. The final 33 distinguishes paths that meet at different depths.

### At your editor

1. Separate collecting nodes from applying local rules. Clear intermediate gradients on each backward call and preserve the leaves.
2. Seed by adding one so that a scalar leaf used directly as the loss also accumulates. Clear a leaf only when zero_grad is explicitly called.
3. Trace both graphs by identity in mine.cpp. Record the incoming gradient immediately before each callback runs.

```sh
./learn 13
```

**First hint** — Write the node list for u+u. How many times does u appear in the list? How many edges point to it? Record each incoming increment before processing u.

**C++ detail** — A vector holding parents preserves operand order and repeated positions. A visited set belongs to the traversal. For an iterative implementation, schedule the append action after processing a node’s parents.

**When it fails** — If pass one succeeds but pass two gives 36 or larger, inspect the initial gradients of both u and L. If only the unequal-depth case fails, verify the execution order.

**Prediction check** — 16. Each pass contributes 2×2×2 = 8. Only the leaf accumulates across passes.

**Try a different input** — Create two independent leaves with identical values. Propose a test that fails when the visited set uses numerical equality instead of object identity.

**Explain from memory** — Explain three separate meanings of accumulation across input positions, across graph paths and across backward calls.


## 14 · Undo a reduction

**sum · mean · reshape VJPs**

Averaging many samples produces one number. How does the incoming derivative know how much to send back to each sample?

A sum is a dot product with a row of ones. Its transpose sends a scalar to a column of ones. A mean scales that row by 1/n. Copying reshape preserves the order of samples, so its backward operation preserves the flat order of derivatives.

```
x          [4, 3, 2, 1]
reshape    [4, 3, 2, 1]
mean       2.5
loss       15
backward   1 → 6 → [1.5, 1.5, 1.5, 1.5]
```

**Predict** — Replace the outer factor of 6 by −2 in this four-element example. What gradient reaches each sample?

**Work it out** — Change just x[2] by δ. Reshaping leaves that perturbation at flat position 2. It changes the mean by δ/4 and the final loss by 6δ/4. This perturbation argument derives a column of the derivative without allocating any Jacobian matrix.

### At your editor

1. Attach a callback to sum that distributes the incoming value to all tracked input entries.
2. For mean, either scale the incoming value once or compose already tracked scalar operations. Ensure reshape keeps its own result Node and sends gradients in flat order.
3. Test an incoming scale other than one. Add a second branch through sum and predict the combined gradient before you run it.

```sh
./learn 14
```

**First hint** — For each output, list the inputs that could change it. A reduction reads every input. Reshape reads one input for each output. Now attach an incoming weight of six.

**C++ detail** — A local Data copy returned as a new Tensor can silently break the graph. Reuse the result construction from lesson 11 for every tracked operation. Check both metadata and numerical values.

**When it fails** — If all entries equal 0.25, the callback probably ignored its incoming derivative. If mean is right and reshape breaks the chain, inspect parent registration.

**Prediction check** — -0.5. Each sample receives one quarter of the incoming value, including its sign.

**Try a different input** — Describe how the derivative would differ for a true transpose followed by a weighted sum. Why does an unweighted sum hide a wrong permutation?

**Explain from memory** — Show the shape of the derivative before and after each operation. Explain how you avoided a dense Jacobian.


## 15 · Reverse the broadcast map

**binary VJPs · scatter-add**

The offset table from lesson 09 already contains the answer to broadcast backward. Read it in the opposite direction.

Copying one bias into two rows in the forward computation makes both rows sensitive to that same bias. In matrix language the map is a repeated selection matrix P. Applying its transpose Pᵀ adds each outgoing contribution back into the slot originally selected.

```
output index       0  1  2  3  4  5
bias read index    0  1  2  0  1  2
incoming g         1  2  3  4  5  6
bias gradient      5  7  9
```

**Predict** — If you double the second incoming row only, how much now reaches entry 1 of the broadcast bias?

**Work it out** — For L = sum((a*b+b)*s), use column a=[2,3], row b=[1,4,5] and scalar s=2. Each a entry receives 2·sum(b)=20. Each b entry receives 2·((2+1)+(3+1))=14. The scalar receives (3+4)·10=70. The three input shapes require three different reductions.

### At your editor

1. Generalise your scalar callbacks. Walk output positions and recover both input offsets using the saved maps or by recomputing them.
2. For multiplication, scale each incoming contribution by the opposite input value at its own mapped address. For addition, pass it unchanged. Add into the selected gradient slot.
3. Exercise left and right scalars, shared operands and a constant. Run the previous scalar checks too.

```sh
./learn 15
```

**First hint** — Take just one bias slot. Cover the other columns. Which incoming values survive, and where do both writes land?

**C++ detail** — Capture maps by value or move them into the callback when finished with them. Saving two full maps costs two index values per output. Recomputing trades memory for extra division and remainder operations.

**When it fails** — If the bias receives [4,5,6], the second row overwrote the first. If only multiplication fails, log the opposite operand’s offset. Check that constants never index an empty gradient.

**Prediction check** — 12. Offsets 1 and 4 select that bias entry. Their new gradients are 2 and 10.

**Try a different input** — Prove the adjoint identity ⟨Pb,g⟩ = ⟨b,Pᵀg⟩ using b=[2,3,4] and the six incoming entries. Then try a random bias.

**Explain from memory** — Explain broadcast backward to someone who knows the transpose of a signal-processing operator. Give a counterexample to averaging the repeated contributions.


## 16 · Differentiate a matrix product

**matmul VJP · stage 3**

The same triple of indices that creates one product tells you where both derivatives must go. Derive one entry before using matrix notation.

For Cᵢⱼ=Σₖ AᵢₖBₖⱼ, a change in Aᵢₖ influences every column j of row i. Weight each change by Gᵢⱼ=∂L/∂Cᵢⱼ. Summing those effects gives dA=GBᵀ. Fixing Bₖⱼ instead sums over rows i and gives dB=AᵀG.

```
A = [1 2]    B = [1 0 -1]    G = [ 1 2 0]
    [3 4]        [2 1  3]        [-1 0 3]
L = sum((A B) * G)
dA = [ 1 4]         dB = [-2 2  9]
     [-4 7]              [-2 4 12]
```

**Predict** — Replace the last row of G by [1,0,2]. What is the new dA[1,0]?

**Work it out** — For dB[1,2], the second column of A is [2,4] and the last column of G is [0,3]. Their dot product is 12. An all-ones upstream gradient would give identical columns in dB and could hide a swapped index.

### At your editor

1. Write dimensions beside each factor. Check dA matches A and dB matches B before implementing either.
2. Reuse the forward i,k,j addresses. Send Gᵢⱼ times the opposite value into each tracked operand’s matching slot. Avoid building a new differentiable graph inside backward.
3. Run the nonuniform test and Stage 3. Compare one entry with a central difference on a fresh pair of inputs.

```sh
./learn 16
./learn through 16
./learn --san stage 3
```

**First hint** — Hold i and k fixed. Circle every element of C that depends on that A entry. Write its coefficient next to it. Repeat with one fixed entry of B.

**C++ detail** — Capture dimensions and parent handles needed after matmul returns. Raw references to local dimensions will expire. You can apply a transpose by changing index access without physically moving any values.

**When it fails** — If dA is correct and dB is wrong, fix a single k,j pair and list all rows that write to it. If the second row alone fails, label each row width again.

**Prediction check** — -1. The changed row dotted with the first row of B gives 1 + 0 − 2.

**Try a different input** — Consider A used twice in A·A for square A. Derive the two contributions to a single gradient buffer and test a non-symmetric matrix.

**Explain from memory** — Derive both VJPs without notes. State what your nonuniform test catches that sum(matmul(A,B)) could miss.


# Neural networks

## 17 · Build a nonlinear layer

**relu · affine composition**

Use the operations you already own to build a layer. Add one genuinely new rule for the activation.

For X[B,D], W[D,H] and b[H], the affine output XW+b has shape [B,H]. ReLU keeps its positive samples and sets the rest to zero. On either side of zero the derivative is the slope of a line. At zero the slopes disagree and TensorLab chooses zero.

```
input        -2    0    3
output        0    0    3
incoming      1    7   -2
slope         0    0    1
outgoing      0    0   -2
```

**Predict** — Change the middle input from 0 to 0.01, keeping the incoming derivatives fixed. What gradient now reaches the middle input?

**Work it out** — Take L = sum(relu(x)*g) with g fixed. Increasing x[2] by 0.01 lowers L by 0.02. Clipping the gradient itself would lose that signal. At the kink, a symmetric finite difference returns 0.5 for the activation, independent of the convention the engine adopts.

### At your editor

1. Implement a shape-preserving forward operation. Save either the inputs or a mask that records which ones were strictly positive.
2. Apply that gate to incoming derivatives. Test the zero convention separately from finite differences.
3. Compose matmul, bias addition and ReLU in mine.cpp. With X=[1,−1], W the 2×2 identity and b=[0,2], predict the bias gradient for a sum.

```sh
./learn 17
```

**First hint** — Write a two-column table with input sign and incoming derivative sign. Which column determines whether the gate is open?

**C++ detail** — A vector copied from data() can be changed to create the forward output. Preserve the parent’s data. If a callback captures a mask, make sure its storage survives the forward function.

**When it fails** — If only zero fails, inspect strict versus non-strict comparison. If the last entry of the trace becomes zero, check which quantity you used for the gate.

**Prediction check** — 7. The input is now strictly positive. The incoming derivative passes through unchanged.

**Try a different input** — Collapse two affine layers into one on paper. Select three scalar inputs where inserting ReLU makes that collapse impossible.

**Explain from memory** — Explain why a negative gradient can pass through a positive activation. Distinguish a derivative convention from a numerical gradient check.


## 18 · Calculate loss from logits

**cross_entropy**

A correct symbolic formula can still give infinity on ordinary machine numbers. Compute the loss of a very unlikely target without ever taking log(0).

For one target y, the loss is log(Σ exp zⱼ) − zᵧ. Subtract the row maximum m inside every exponential and compensate outside. This gives (m−zᵧ)+log(Σ exp(zⱼ−m)). At least one shifted exponential equals one. The loss uses the logits directly even if a target probability rounds down to zero.

```
two rows      [1000,1000]   [-1000,-1000]
labels              0              1
probabilities    [½,½]          [½,½]
mean loss       log(2)
dL/dz         [-¼, ¼]          [¼,-¼]
```

**Predict** — For logits [1000,−1000] with the second class correct, what loss do you expect to the nearest integer?

**Work it out** — Differentiate log of the exponential sum. Its derivative at class j is the normalized exponential pⱼ. The target term subtracts one at y. Averaging over B rows divides by B once. The row sum of the gradient is zero because shifting all logits by a common constant cannot change the loss.

### At your editor

1. Validate rank, label count, class indices and finite logits. Find one maximum per row. Accumulate shifted exponentials in double precision.
2. Compute loss directly from the shifted expression. Save normalized probabilities or residuals. Apply the incoming scalar and batch scaling once in backward.
3. Run the test with the outer scale of three. Add a single-class case and a common-shift invariance test. Record the limits of finite precision.

```sh
./learn 18
```

**First hint** — Test the case of one class first. Next test two equal classes. Finally make the target extremely unlikely and check which expression ever evaluates a logarithm of zero.

**C++ detail** — Use <cmath> for std::exp, std::log and std::isfinite. Initialising a row maximum to zero is wrong for all-negative rows. Extreme finite inputs can still produce an unrepresentable difference.

**When it fails** — If two uniform rows yield twice log(2), inspect averaging. If the loss is finite but gradients double, inspect the separate backward division. A second softmax changes the objective.

**Prediction check** — 2000. The shifted sum is effectively one. The difference between the maximum and target is 2000.

**Try a different input** — Replace one logit by 100 in a correct prediction and an incorrect one. Compare how loss changes even when both class decisions stay fixed.

**Explain from memory** — Derive p minus the one-hot vector from the unshifted formula. Explain why shifting the numerical evaluation leaves this derivative intact.


## 19 · Slide a filter over a signal

**conv2d · valid cross-correlation**

Start with one two-tap filter. The same overlap that makes two windows share a sample also makes their derivatives meet at that sample.

TensorLab uses cross-correlation. The kernel stays in its stored order as the window moves. An asymmetric filter exposes an accidental reversal that a symmetric filter could hide. Valid windows fit wholly inside the signal. With unit stride a width of three and filter width two give two positions.

```
patch         x[0:2]     x[1:3]
output        2−2 = 0    4−3 = 1
dX from 0     [ 2,-1, 0]
dX from 1     [ 0, 2,-1]
total dX      [ 2, 1,-1]       dK = [1+2, 2+3]
```

**Predict** — Change the kernel to [3,−1] and sum both outputs. What derivative now reaches the middle input?

**Work it out** — Use input [B,I,H,W] and weights [O,I,KH,KW]. One output [b,o,h,w] sums X[b,c,h+r,w+t] times K[o,c,r,t] over input channel c and taps r,t. Output sizes are H−KH+1 and W−KW+1. Each product sends the incoming gradient times the opposite value to both matching addresses.

### At your editor

1. Validate ranks, matching input channels and kernel fit before unsigned subtraction. Start with one row and one channel in mine.cpp.
2. Extend to two spatial dimensions and then to all batches and channels. Write down one output address, input address and weight address before flattening.
3. Reuse the same address triples in backward. Accumulate across overlapping patches and all uses of the same filter. Try the original diagonal kernel and an asymmetric one.

```sh
./learn 19
```

**First hint** — Draw two windows in one dimension. Label an input slot seen by both and a kernel tap reused twice. Only then give the windows a second spatial axis.

**C++ detail** — Use the stride helper to audit a flattened offset. The four output coordinates select a destination. Three more loop indices select terms in its sum. A helper that visits triples of offsets can keep both passes consistent.

**When it fails** — An unexpectedly huge output size often follows unsigned subtraction before validation. If the centre gradient is too small, look for assignment in place of addition. A flipped filter can pass the diagonal example.

**Prediction check** — 2. The first patch contributes −1 and the second contributes 3 to the same sample.

**Try a different input** — Take two channels containing the same image. Give them opposite weights in one output channel. Predict the forward output and both input gradients for a summed loss.

**Explain from memory** — Compare this operation to an FIR convolution with reversed coefficients. State the boundary convention and explain the missing edge samples.


## 20 · Check derivatives independently

**finite differences · stage 4**

Ask the forward computation a question the backward code cannot answer for it. Perturb one input while every other value stays fixed.

For a smooth scalar function f, expand f(x+h) and f(x−h). Subtraction removes the constant and quadratic terms. Dividing by 2h yields f′(x) with a leading error of order h² when the third derivative is bounded. Very small h amplifies floating-point error in the subtraction.

```
f(2.1) = 9.261     f(1.9) = 6.859
(9.261 − 6.859) / 0.2 = 12.01
h = 0.01 gives 12.0001 in exact arithmetic
```

**Predict** — For f(x)=x³ at x=2 with h=0.2, what central difference do you get?

**Work it out** — The guided check uses two input and two output channels, two-tap filters and a weighted sum of outputs. It compares 12 input and 8 weight derivatives to fresh forward evaluations. A consistent wrong forward rule can still agree with its own derivative, so keep the hand-computed asymmetric filter test too.

### At your editor

1. Read twenty() in guided/checks.cpp after predicting the result. Verify that the plus and minus calls own independent values and the perturbed coordinate is restored.
2. Write a central-difference experiment of your own for one weight in a smooth matmul → bias → cross-entropy chain. Sweep h from 1e−2 to 1e−8. Record absolute errors.
3. Run Stage 4. With an existing Python environment containing torch, optionally compare the complete arrays with the supplied external oracle. Keep the mandatory work self-contained.

```sh
./learn 20
./learn --san stage 4
```

**First hint** — Keep the original data in a plain vector. Print the actual plus and minus values and their forward losses before forming the quotient. Test the checker against a polynomial.

**C++ detail** — A lambda returning an auto-deduced scalar by value copies it before a temporary Tensor dies. A retained reference to the same element could dangle. Use a mixed tolerance such as absolute error ≤ 1e−7·(1+abs(expected)).

**When it fails** — If every estimate is zero, check whether perturbing a copied handle mutated both evaluations. Avoid ReLU kinks. Print the first failing coordinate, h and both values before changing any tolerance.

**Prediction check** — 12.04. Expanding (x+h)³ and (x−h)³ gives 3x²+h² after subtraction and division. The analytic derivative is 12.

**Try a different input** — A wrong forward and its exact backward pass can agree. Construct a flipped-filter example and show the independent hand calculation that catches it.

**Explain from memory** — Report one derivative, its best observed h and an independent check of the underlying forward semantics. Explain the limits of each result.


# Training

## 21 · Change one parameter deliberately

**SGD · lifetime of a training step**

Separate computing a gradient from using it. The first update is small enough to audit by hand.

For L=(x−2)², the slope is 2(x−2). A step of size η subtracts η times that slope. If e=x−2, the new error is (1−2η)e. That recurrence predicts convergence, sign oscillation and divergence for this particular quadratic.

```
phase                x        grad
clear                5          0
forward              5          0
backward             5          6
release graph        5          6
step                 4.4        6
clear                4.4        0
```

**Predict** — Keep x=5 but halve the learning rate to 0.05. What is x after one step?

**Work it out** — After the first update the fresh gradient would be 4.8. Forgetting to clear instead produces 10.8 and sends x to 3.32 instead of 3.92. This is a state-transition bug. Computing the right number is only half of the work when the next operation depends on stored state.

### At your editor

1. Accept unique tracked leaves and a finite positive learning rate. Detect duplicate Node identities even through different handles.
2. Implement zero_grad and step. Read each gradient, update a local parameter buffer, then commit it through the shared leaf. Leave clearing to the explicit call.
3. Scope the entire forward expression and loss inside braces. Call step after the scope ends. Try two steps and deliberately skip the second clear once in a private experiment.

```sh
./learn 21
```

**First hint** — Place a print immediately before backward, immediately after it, and immediately after step. Watch the value and gradient separately through all three points.

**C++ detail** — The destructor of a local Tensor releases its shared handle at scope exit. A handle saved outside the braces can still keep a graph alive. The first version relies on the caller to follow this lifetime rule.

**When it fails** — If the local buffer changes but the network stays fixed, find the actual write back to the leaf. If identical parameters move twice, check whether duplicates were detected by value or identity.

**Prediction check** — 4.7. The gradient is 6. Subtracting 0.3 changes 5 to 4.7.

**Try a different input** — Solve |1−2η|<1. Try η=0.75 and η=1.1 on this scalar example. Explain why the first setting oscillates but converges.

**Explain from memory** — Reconstruct the six rows of the table and name which method is responsible for each change. Include one failing regression test in your journal.


## 22 · Give Adam a memory

**Adam · stage 5**

A single good update can hide an optimizer that forgets its state. Design two gradients so that the second update has an unmistakable result.

Adam smooths the gradient and its square separately. For g at time t, m becomes β₁m+(1−β₁)g and v becomes β₂v+(1−β₂)g². Starting at zero reduces early estimates, so divide each by 1−βᵗ using its own decay. The step uses η·m̂/(√v̂+ε).

```
t    g     m      v      m̂      v̂
1    2     1      2      2       4
2   -1     0     1.5     0       2
```

**Predict** — Keep both betas at 0.5. For gradients 2 then −2, what is the raw m after step two?

**Work it out** — With η=0.1, step one subtracts 0.1·2/(2+ε). Step two changes neither parameter because the numerator vanishes despite a nonzero current gradient. Two different starting parameters receiving the same gradients should undergo equal displacements. This catches a step counter incremented inside the parameter loop.

### At your editor

1. Reuse parameter validation. Reject invalid betas outside [0,1), nonpositive or nonfinite learning rate and epsilon. Allocate two zero buffers shaped like each parameter.
2. Advance one shared step count per call. Update raw moments, then compute corrected estimates separately. Do not store the corrected estimates as the next raw moments.
3. Run the cancellation check and Stage 5. Compare a third update against your own table. Try an independent vector parameter with two different gradients.

```sh
./learn 22
./learn --san stage 5
```

**First hint** — Make a paper table for two parameters with identical gradients. Circle the variables that advance once per step and underline those that advance once per element.

**C++ detail** — `std::vector<Data>` can hold state buffers of different lengths. Index the outer vector by parameter and the inner by element. `std::pow` and `std::sqrt` live in <cmath>.

**When it fails** — If parameters with equal gradients move different distances on the first call, print t for each. If the second step moves, inspect whether moments were reset, corrected in place or indexed by the wrong parameter.

**Prediction check** — -0.5. The first moment becomes 1, then half of 1 plus half of −2 gives −0.5.

**Try a different input** — Use gradients 2 then 2 with unequal betas. Verify both corrected moments stay constant. Explain what this checks beyond the cancellation experiment.

**Explain from memory** — Explain why omitting bias correction changes early steps. Name the state needed to resume training from a checkpoint.


## 23 · Train on four quadrants

**tensorlab/tools/train.cpp**

Trace a complete training run from a pair of input samples to a held-out prediction. Now every number passes through code you wrote.

The target is one when the coordinates have the same sign and zero otherwise. A single line cannot separate opposite corners from the other two. A hidden layer can combine several boundaries. The supplied model maps two features to 16 ReLU activations and then to two logits.

```
training input     [256,2]      seed 2
first affine       [256,16]     W₁ [2,16] + b₁ [16]
activation         [256,16]
second affine      [256,2]      W₂ [16,2] + b₂ [2]
mean loss          {}           256 labels
held-out input     [512,2]      seed 3
```

**Predict** — How many trainable scalars are in the two weight matrices and two bias vectors combined?

**Work it out** — At equal logits each example contributes log(2)≈0.693. A random model need not start exactly there. The tool prints training loss before the update at epochs 0,50,…,200. That loop performs 201 updates. Its final accuracy uses fresh inputs after the last update. The program requires strictly above 85%, or at least 436 of 512 correct.

### At your editor

1. Before the full run, make a toy four-corner batch in mine.cpp. Check the label rule and shapes. Try fitting those points using the same layer operations.
2. Read tools/train.cpp and run the demo. Record the first and final reported losses, the exit status and the accuracy. Hold learning rate fixed while investigating shape or gradient bugs.
3. In a separate experiment compare with one affine layer using the same data. Use a separate validation seed for tuning and reserve fresh examples for a final evaluation. Repeat with three initialization seeds.

```sh
./learn 23
```

**First hint** — If the whole training loop feels opaque, follow just one row through the five intermediate shapes. Only after those make sense, follow a single bias derivative back.

**C++ detail** — The loop `for (auto p : {w1,w2})` copies handles. Scaling a copied data vector only matters after set_data writes back. The shared-ownership experiment from lesson 00 is now part of training.

**When it fails** — A flat curve calls for checking the first gradient norm, the first change in a weight and the fraction of active ReLUs. Nonfinite losses call for inspecting the first invalid intermediate. Change one cause at a time.

**Prediction check** — 82. 2×16 + 16 + 16×2 + 2 = 82.

**Try a different input** — Compare points near an axis with points far from both axes. Define the distance before viewing results. Report counts as well as error rates.

**Explain from memory** — Explain a falling loss with unchanged accuracy. Identify what the single supplied split cannot establish about generalisation.


# Performance & review

## 24 · Measure your own matmul

**guided/timing.cpp · GEMM**

Separate three costs that are easy to conflate. Measure plain forward evaluation, forward evaluation that records a graph, and a backward call on an already built graph.

A row-major matrix product with i,j,k nesting accesses B down a column as k changes. With i,k,j nesting, consecutive j values access adjacent B and output samples. This predicts a locality difference. Whether it matters depends on matrix shape, compiler decisions and memory hierarchy.

```
Illustrative milliseconds, sorted
0.42  0.43  0.44  0.44  0.45  0.46  0.48  0.50  0.75
median = 0.45      IQR = 0.48 − 0.44 = 0.04
effective forward GFLOP/s = 2MKN / (10⁶ × median_ms)
```

**Predict** — With M=100, K=200, N=50 and a median of 0.5 milliseconds, how many effective GFLOP/s does 2MKN imply?

**Work it out** — The new harness uses [128,129] times [129,127]. It rotates the order, warms up once and retains nine samples per mode. Plain and recorded forwards include result creation. Backward includes the sum VJP and graph traversal, with graph creation and leaf clearing outside the timer. Complete values and gradients are checked outside timing. Do not use the forward operation count for backward.

### At your editor

1. Establish a clean audit and record compiler, flags, CPU and power conditions. Capture the raw lines from the new harness before editing a kernel.
2. Use the original standalone gemm tool to compare loop orders. Its rows 0, 1 and 2 correspond to naïve, reordered and blocked. Run n in 64,127,256,512 and tiles 8,16,32,64. Its shape is [n+1,n+2] by [n+2,n].
3. Profile first. Change one loop order in your own matmul, rerun correctness checks and remeasure. Compare median and spread across repeated runs. Retain an honest null result if noise dominates.

```sh
./learn --fast 24
./learn --fast gemm 127 32
```

**First hint** — Write down what must be outside the timer to answer your question. Then compare the two clock reads in guided/timing.cpp with the quantity you want to report.

**C++ detail** — Use std::chrono::steady_clock for intervals. Keep checking results so an optimizer cannot silently discard work. Sanitizer instrumentation changes timings. Report release measurements only.

**When it fails** — If times disagree, confirm the units, timing scope and build mode. A spectacular win with a failed output check is a debugging lead. Similar medians alone cannot isolate memory allocation costs.

**Prediction check** — 4. Two million operations divided by 0.0005 seconds gives four billion operations per second.

**Try a different input** — Explain why tile 32 leaves an edge at n=127. Extend the report with the original guide’s MLP, float32 and compiler-vectorization experiments, one hypothesis at a time.

**Explain from memory** — Report one comparison with dimensions, timing boundaries, raw samples, median, IQR and a condition under which your conclusion might change.


## 25 · Defend a result

**report_template.md · final audit**

Turn a working repository into a claim you can explain at a whiteboard. Your final review is an investigation into what the tests actually establish.

A test suite supplies evidence for a defined set of inputs. A failure can disprove a universal claim. Passing examples leave untested cases. Organise your report around the most consequential remaining uncertainty, then choose the cheapest experiment that could resolve it.

```
Illustrative claim
A bias gradient lost the first row on a two-row batch.
Evidence   expected [5,7,9], observed [4,5,6]
Cause      a repeated destination was overwritten
Test       supply distinct nonuniform incoming rows
Limit      this case says little about three broadcast axes
```

**Predict** — A change reduces a median from 2.4 ms to 1.6 ms at fixed work. What is the speedup factor?

**Work it out** — Your earlier Increasing Array bug offers a useful comparison. Charging the increment without propagating the updated state left the next comparison wrong. A gradient scatter can compute each contribution correctly and still leave the wrong state by replacing the accumulated value. In both cases, the next read is where the missing update becomes visible.

### At your editor

1. Run the audit in both modes and your private tests. Save the environment, source revision, seed choices and raw benchmark output. Include any sanitizer or tool limitations.
2. Complete the report template. For one real bug give the smallest failing input, an incorrect state, the exact transition that fixed it and a permanent regression test.
3. Close the guide. Derive broadcast backward and one matrix gradient, explain a lifetime decision and defend one measurement. Reopen only to check gaps.

```sh
./learn --san 25
./learn --fast 25
./learn --san mine
```

**First hint** — Start with the smallest actual failure in your notebook. Explain why a test failed before the fix and passed afterwards. Only then discuss larger runs.

**C++ detail** — The audit runs checks 01–22, all five original stage groups and training. It does not grade the report, run personal tests, compare with torch or time the kernels. Keep these records distinct.

**When it fails** — If debug and release disagree, reduce the case, look for lifetime errors or unchecked indexing and run sanitizers. If both agree with each other and fail a hand example, revisit the mathematical contract.

**Prediction check** — 1.5. Divide baseline time by candidate time. The time saved is one third of baseline time.

**Try a different input** — Choose a single extension. For a DSP route, compare valid cross-correlation on audio windows against a direct FIR baseline. Specify coefficient order, padding and tolerance before measuring.

**Explain from memory** — Give a two-minute account of what you built, one design tradeoff, one falsifiable result and one remaining limitation. Keep your actual code and evidence together.

