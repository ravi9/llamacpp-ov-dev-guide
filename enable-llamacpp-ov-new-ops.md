# Enabling New Op Support in the llama.cpp OpenVINO Backend

This guide covers how you develop an op in the OpenVINO backend: find which ops a model needs, write the translation, reject the cases that do not work, debug the translation, and test the op. It starts with a 1-to-1 mapping, then covers ops with parameters, variant dispatch and device-specific gating.

**Where this guide fits:**

```
Set up                      Develop the op                  Validate and submit
contributing guide     -->  this guide                 -->  contributing guide
Steps 1-3: fork,            find, translate, gate,          Steps 5-8: model tests against dev,
branch, build               debug, op tests                 commit, PR, CI, review
```

Set up your branch and build with [Steps 1-3 of the contributing guide](./contributing-llamacpp-ov.md#step-1--fork-and-clone) first.

**Files you will touch** (under `ggml/src/ggml-openvino/`):

| File | Purpose |
|---|---|
| `openvino/op_table.cpp` | Registers op name -> translation function |
| `openvino/op_table.h` | Declares custom translation functions |
| `openvino/op/<op>.cpp` | Your custom translation logic |
| `ggml-openvino.cpp` | `is_op_supported_case()` — accepts or rejects configurations, with a reason |
| `ggml-decoder.cpp` | `compute_op_case()`, `compute_node_dynamic_dims()` |

> **Note:** Do not change `tests/test-backend-ops.cpp` or any other file outside the OpenVINO paths: the upstream PR cannot carry it ([Step 4 of the contributing guide](./contributing-llamacpp-ov.md#step-4--make-your-changes)). If `test-backend-ops` has no case for your configuration, test it through a model and say so in the PR.

---

## Finding Unsupported Ops

The usual workflow: **run a real model with `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1`**, note which ops it logs, then add support for each one, starting at [Know Your Op's Registry Key](#know-your-ops-registry-key). [Worked Example: Adding `GGML_OP_SCALE`](#worked-example-adding-ggml_op_scale) shows the whole process on one op.

An op that the backend rejects runs on another backend. The graph splits, which is slower, and the op does not run on the NPU or GPU.

### Method 1 (typical): Run a Model with `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1`

Every rejection in `is_op_supported_case()` (and in the type and view checks around it) carries a `reason` string. With this variable set, the backend logs one `WARN` line for each rejected tensor, with that reason.

```bash
# Download a model first: see "Download Sample Model" in docs/backend/OPENVINO.md
M=~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf

# One unsupported op logs many lines (one per node). grep -o and sed drop the timestamp and the
# tensor name, so sort | uniq -c counts the lines per op, type and reason.
GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv -n 4 -p "Hello" 2>&1 \
  | grep -o "op unsupported: .*" | sed "s/op '[^']*' //" | sort | uniq -c

# Summary at exit: each op kind that supports_op accepted or rejected (2 = also each call)
GGML_OPENVINO_LOG_SUPPORTS_OP=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv -n 4 -p "Hello" 2>&1 | grep ov-supports-op
```

- Each line holds the tensor name, the GGML op, the tensor type and the reason:

  ```
  OpenVINO op unsupported: op 'node_name' (POOL_2D), type f32: POOL_2D with padding and kernel size < 3 is not supported on GPU
  ```

- Unary and GLU ops show as `UNARY` or `GLU`. The tensor name, or `test-backend-ops` (Method 2), tells you which one.
- Run on each device you target. Many rejections apply to one device only.
- No output means that every op of that model runs on the OpenVINO backend on that device. Try another model or quantization, or use Method 2 for an op you suspect.
- The lines have the `WARN` level, which llama.cpp tools show by default. `-lv 0` and `-lv 1` hide them.

### Method 2: Check a Specific Op with `test-backend-ops`

If you already know (or suspect) which op is missing, for example from an upstream model's op list or from Method 1, check it with the support matrix:

```bash
# Support matrix of each test case. Read the block whose description says "(selected)":
# the other OpenVINO devices list every case as NOT SUPPORTED.
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops support -o POOL_2D

# Rejection reasons. grep -v drops the lines of the devices that are not selected.
GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/test-backend-ops support -o SOLVE_TRI 2>&1 | grep -v "not the selected" \
  | grep -o "op unsupported: .*" | sed "s/op '[^']*' //" | sort | uniq -c
#     26 op unsupported: (SOLVE_TRI), type f32: op SOLVE_TRI has no op translator
```

This follows the general approach of [docs/ops.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) for finding unsupported ops in any backend.

### Know Your Op's Registry Key

Before searching `op_table.cpp`, work out which of the **three** key prefixes your op uses. This trips up almost every new contributor: `test-backend-ops` prints the *short* name (`RELU`, `GEGLU_QUICK`), but the registry key is prefixed, and the prefix depends on the op kind.

| Kind | How GGML stores it | Registry key format | Example |
|---|---|---|---|
| Regular op | `ggml_tensor.op` | `GGML_OP_<NAME>` | `GGML_OP_POOL_2D` |
| Unary op | `op == GGML_OP_UNARY`, kind in `op_params[0]` | `GGML_UNARY_OP_<NAME>` | `GGML_UNARY_OP_RELU` |
| GLU op | `op == GGML_OP_GLU`, kind in `op_params[0]` | `GGML_GLU_OP_<NAME>` | `GGML_GLU_OP_GEGLU_QUICK` |

If `test-backend-ops` reports `RELU` as unsupported, the key you add is `GGML_UNARY_OP_RELU`. A search for `GGML_OP_RELU` finds nothing, although the op exists.

The enum lists are in `ggml/include/ggml.h` (`ggml_op`, `ggml_unary_op`, `ggml_glu_op`). Check there if you are not sure which kind your op is.

### Triage: What Kind of Work Is Needed?

Once you know the correct key, search for it in `op_table.cpp`:

1. **The key is absent.** The op has no translation yet. Start at the Beginner section below.

2. **You searched for the wrong prefix.** Check the table above again before you conclude that the op is missing. This is the most common false alarm.

3. **The key is present, but the support matrix shows partial or no support.** The translation exists, but some configurations (data types, layouts, devices or op modes) are rejected or translated wrongly. Three places decide this:
   - `is_op_supported_case()` in `ggml-openvino.cpp` returns a struct with `is_supported` (bool) and a `reason` string. If your case is refused outright, the gate is probably here. `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1` prints the `reason`.
   - `GgmlOvDecoder::compute_op_case()` in `ggml-decoder.cpp` classifies op variants. An `op_case` of `0` means "unrecognised variant".
   - The translation function in `openvino/op/<op>.cpp` may handle only some parameter combinations.

---

## Read This First: GGML Dimension Order Is Reversed

GGML stores dimensions **fastest-varying first**: `ne[0]` is the innermost (contiguous) dimension. OpenVINO uses conventional slowest-first, NCHW-style ordering. **Whenever you copy shapes, strides, kernel sizes, padding, axes, or per-axis parameters from GGML into an OpenVINO op, you must reverse them.**

```cpp
// GGML op_params for POOL_2D: [mode, k0, k1, s0, s1, p0, p1]
// k0/s0/p0 apply to ne[0] (innermost) -> becomes the LAST OpenVINO dim
ov::Shape   kernel    {(size_t) k1, (size_t) k0};   // k1 first
ov::Strides strides   {(size_t) s1, (size_t) s0};
ov::Shape   pads_begin{(size_t) p1, (size_t) p0};
ov::Shape   pads_end  {(size_t) p1, (size_t) p0};
```

```cpp
// GGML ROLL shifts s0..s3 map onto OpenVINO axes 0..3 in reverse
auto shift = ov::op::v0::Constant::create(
    ov::element::i64, ov::Shape{4}, std::vector<int64_t>{s3, s2, s1, s0});
auto axes  = ov::op::v0::Constant::create(
    ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 1, 2, 3});
```

A wrong order compiles and gives plausible but wrong numbers. **Always verify on a non-square, non-symmetric shape**: a test with equal kernel dimensions passes even when the order is inverted.

---

## Beginner Level: Enabling 1-to-1 Op Support

This is the simplest way to enable an op. The number of inputs and outputs, their layouts and their data types must match the OpenVINO operator exactly, with no parameter translation.

You only change `ggml/src/ggml-openvino/openvino/op_table.cpp`: one include and one entry in the `std::unordered_map` that `get_supported_ops()` returns. Two helper templates exist, by input count:

- `op::translate_1to1_match_1_input<OpenVINO_OP>`: for operators with 1 input
- `op::translate_1to1_match_2_inputs<OpenVINO_OP>`: for operators with 2 inputs

`GGML_OP_MUL` (2 inputs) maps to OpenVINO's `Multiply`, and `GGML_UNARY_OP_RELU` (1 input) to `Relu`:

```cpp
#include <openvino/op/multiply.hpp>
#include <openvino/op/relu.hpp>
// ...
{"GGML_OP_MUL",        op::translate_1to1_match_2_inputs<v1::Multiply>},
{"GGML_UNARY_OP_RELU", op::translate_1to1_match_1_input<v0::Relu>},
```

To add an op this way, add its include and its entry. `GGML_UNARY_OP_ABS` was added like this:

```cpp
#include <openvino/op/abs.hpp>
// ...
{"GGML_UNARY_OP_ABS", op::translate_1to1_match_1_input<v0::Abs>},
```

> **Note the prefix.** `abs` is a *unary* op in GGML: it arrives as `GGML_OP_UNARY` with `GGML_UNARY_OP_ABS` in `op_params[0]`. The backend never looks up a key of `"GGML_OP_ABS"`, so the op would stay unsupported without an error.

### When 1-to-1 Is *Not* Enough

Move to the Intermediate section if any of these are true:

- The op carries configuration in `op_params` (kernel size, axes, shifts, flags).
- The OpenVINO op needs extra inputs that GGML does not provide (permutation vectors, axis constants).
- One GGML op maps to several OpenVINO ops, depending on a mode flag.
- Inputs can be views (non-contiguous or offset tensors).
- The number of inputs varies between calls.

---

## Intermediate Level: Custom Op Translation

Every custom translation follows the same skeleton:

```cpp
#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

// ... OpenVINO op headers ...

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_<name>(const NodeContext & context) {
    num_inputs_check(context, <min>, <max>);
    // ... build OpenVINO nodes ...
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
```

The three examples below build up in difficulty. Read them in order.

### Example A (Warm-up): `GGML_OP_TRANSPOSE` — Synthesising a Constant Input

OpenVINO's `Transpose` needs a permutation vector as a second input, but GGML provides no such input. A simplified `ggml/src/ggml-openvino/openvino/op/transpose.cpp`:

```cpp
#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <openvino/op/transpose.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_transpose(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto input = process_view_input_new(context, 0);   // the input can be a view
    auto res = std::make_shared<ov::op::v1::Transpose>(
        input, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2}));
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
```

The permutation `{0, 1, 3, 2}` is built as a constant, not read from a GGML input: that is the difference from the 1-to-1 case. The real translator computes the permutation from the input and output strides.

### Example B: `GGML_OP_ROLL` — Reading `op_params`

Most non-trivial ops carry configuration in `ggml_tensor.op_params`, which `context.get_output_op_params()` returns:

```cpp
OutputVector translate_roll(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    const int32_t * params = context.get_output_op_params();

    int64_t s0 = params[0];
    int64_t s1 = params[1];
    int64_t s2 = params[2];
    int64_t s3 = params[3];

    auto input = context.get_input(0);

    // NOTE the reversal: s3 first (see "Dimension Order Is Reversed")
    auto shift = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{4}, std::vector<int64_t>{s3, s2, s1, s0});
    auto axes  = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 1, 2, 3});

    auto roll = std::make_shared<ov::op::v7::Roll>(input, shift, axes);
    return rename_outputs_with_suffix({roll}, context.get_name());
}
```

**Finding the `op_params` layout:** the indices are op-specific and not documented. The ground truth is how the CPU backend unpacks them: read the matching `ggml_compute_forward_<op>` in `ggml/src/ggml-cpu/ops.cpp`.

### Example C: `GGML_OP_POOL_2D` — Variant Dispatch with `op_case`

When one GGML op maps to several OpenVINO ops, classify the variant in `GgmlOvDecoder::compute_op_case()` in `ggml-decoder.cpp`:

```cpp
case GGML_OP_POOL_2D: {
    const ggml_op_pool pool_mode = static_cast<ggml_op_pool>(node->op_params[0]);
    switch (pool_mode) {
    case GGML_OP_POOL_MAX: op_case = 1; break;
    case GGML_OP_POOL_AVG: op_case = 2; break;
    default:               op_case = 0; break;   // 0 == unrecognised
    }
    break;
}
```

Then dispatch on it in the translation with `context.get_op_case()`:

```cpp
OutputVector translate_pool_2d(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    const int32_t * params = context.get_output_op_params();

    const int k0 = params[1], k1 = params[2];
    const int s0 = params[3], s1 = params[4];
    const int p0 = params[5], p1 = params[6];

    ov::Output<Node> input = context.get_input(0);
    ov::Strides strides{(size_t) s1, (size_t) s0};
    ov::Shape pads_begin{(size_t) p1, (size_t) p0};
    ov::Shape pads_end  {(size_t) p1, (size_t) p0};
    ov::Shape kernel    {(size_t) k1, (size_t) k0};
    ov::Output<Node> res;

    switch (context.get_op_case()) {
    case 1:  // GGML_OP_POOL_MAX
        res = std::make_shared<ov::op::v1::MaxPool>(
            input, strides, pads_begin, pads_end, kernel);
        break;
    case 2:  // GGML_OP_POOL_AVG
        res = std::make_shared<ov::op::v1::AvgPool>(
            input, strides, pads_begin, pads_end, kernel, false);
        break;
    default:
        break;
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}
```

### Two Traps: Views and Data Types

**Views.** When the input can be a view (a non-contiguous or offset tensor), do not call `context.get_input(i)`. Use:

```cpp
auto src0 = process_view_input_new(context, 0);
```

This inserts the slicing and reshaping, so the OpenVINO node sees the same data as the CPU backend. `get_input` on a view compiles and runs, but reads the wrong memory: on the dynamic path the op then runs on the whole source tensor, and the write-back can overrun the output.

**Data types.** OpenVINO is strict: an f16 tensor multiplied by an f32 constant throws when the graph is built. Always take the constant's type from the input:

```cpp
auto input_type = src0.get_element_type();
auto coef = ov::op::v0::Constant::create(input_type, ov::Shape{}, {1.702f});
```

**Variable number of inputs.** Some ops (for example the GLU family) accept either one packed tensor or two separate ones. Declare the range and branch:

```cpp
num_inputs_check(context, 1, 2);
if (context.get_input_size() == 2) { /* two tensors */ }
else                               { /* split one tensor along last axis */ }
```

### Registering the Custom Translation

Declare the function in `ggml/src/ggml-openvino/openvino/op_table.h`:

```cpp
GGML_OP_CONVERTER(translate_pool_2d);
```

Then add the entry in `get_supported_ops()` in `op_table.cpp`:

```cpp
{"GGML_OP_POOL_2D", op::translate_pool_2d},
```

### Gating Unsupported Configurations

If only some configurations work, add a case in `is_op_supported_case()` in `ggml-openvino.cpp`. It returns a rejection with a **human-readable reason** for each case that the backend cannot compute correctly. `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1` prints that reason (see [Finding Unsupported Ops](#finding-unsupported-ops)). Limitations are often **device-specific**: gate narrowly, do not disable the op everywhere.

```cpp
case GGML_OP_POOL_2D: {
    if (ggml_openvino_is_gpu()) {
        const int32_t * params = op->op_params;
        const int k0 = params[1], k1 = params[2];
        const int p0 = params[5], p1 = params[6];
        if ((p0 > 0 || p1 > 0) && (k0 < 3 || k1 < 3)) {
            return {false, "POOL_2D with padding and kernel size < 3 is not supported on " + ggml_openvino_get_device_name()};
        }
    }
    break;
}
```

- Keep each condition as tight as the real limitation. A broad gate moves work back to the CPU backend and costs speed.
- `supports_op` is also called before buffers exist and with a dummy buffer when the model loads. See the `supports_op` rule in [Step 4 of the contributing guide](./contributing-llamacpp-ov.md#step-4--make-your-changes).

### Adding Dynamic Dim Propagation Logic

`GgmlOvDecoder::compute_node_dynamic_dims()` fills a map of the dynamic dimensions that each node passes on. Add a `case` in its `switch (node->op)`.

For ops whose output shape mirrors the input (for example `GGML_OP_RMS_NORM`, `GGML_OP_ADD`), take the dynamic dimension index from `src[0]`. For ops that permute, reshape or re-index, map the input's dynamic axis to its new position in the output. The reversal caveat applies here too.

---

## Worked Example: Adding `GGML_OP_SCALE`

This example pretends that `GGML_OP_SCALE` has no translation, then adds it back step by step. `SCALE` computes `x * scale + bias`, and granite-4.0-350m runs it in 58 graph nodes. The outputs below come from a real run with OpenVINO 2026.5.

To follow along, remove the op's entry and its gate, then rebuild:

```bash
sed -i '/"GGML_OP_SCALE",/d' ggml/src/ggml-openvino/openvino/op_table.cpp
sed -i '/    case GGML_OP_SCALE: {/,/^    }$/d' ggml/src/ggml-openvino/ggml-openvino.cpp
cmake --build build/ReleaseOV --parallel --target llama-completion test-backend-ops
# When you are done: git checkout -- ggml/src/ggml-openvino
```

### Step 1: Find the op

```bash
# Model: https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF (Q4_K_M)
M=~/models/granite-4.0-350m-Q4_K_M.gguf
GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv -n 4 -p "Hello" 2>&1 \
  | grep -o "op unsupported: .*" | sed "s/op '[^']*' //" | sort | uniq -c
#   2592 op unsupported: (SCALE), type f32: op SCALE has no op translator

GGML_OPENVINO_LOG_SUPPORTS_OP=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv -n 4 -p "Hello" 2>&1 | grep ov-supports-op | grep -v ACCEPT
# (timestamps removed)
# ov-supports-op:   REJECT   SCALE                    4896 call(s)
# ov-supports-op: 13 op kind(s) accepted, 1 REJECTED -- each rejected kind forces a graph split
```

"no op translator" means that `op_table.cpp` has no entry. `SCALE` is a regular op, so the key is `GGML_OP_SCALE`.

### Step 2: Find the op's parameters

`ggml_scale_impl()` in `ggml/src/ggml.c` stores two floats in `op_params`. `ggml_compute_forward_scale_f32()` in `ggml/src/ggml-cpu/ops.cpp` reads them back:

```cpp
float params[2] = { s, b };    // scale, bias
ggml_set_op_params(result, &params, sizeof(params));
```

### Step 3: Write a first translation

`openvino/op/scale.cpp`, with the skeleton of the Intermediate section:

```cpp
OutputVector translate_scale(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    float scale;
    float bias;
    memcpy(&scale, (float *) context.get_output_op_params() + 0, sizeof(float));
    memcpy(&bias, (float *) context.get_output_op_params() + 1, sizeof(float));

    auto input = context.get_input(0);
    auto scale_node = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {scale});
    ov::Output<ov::Node> res = std::make_shared<ov::op::v1::Multiply>(input, scale_node);
    if (bias != 0.0f) {
        auto bias_node = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {bias});
        res = std::make_shared<ov::op::v1::Add>(res, bias_node);
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}
```

Register it: `GGML_OP_CONVERTER(translate_scale);` in `op_table.h`, and `{"GGML_OP_SCALE", op::translate_scale},` in `op_table.cpp`. Rebuild and run the op tests:

```bash
GGML_OPENVINO_DEVICE=CPU ./build/ReleaseOV/bin/test-backend-ops -o SCALE
#   SCALE(type=f32,ne=[10,10,10,10],scale=2.000000,bias=0.000000,inplace=0,v=0): OK
#   ...
# GGML OpenVINO backend ov::Exception: ... Arguments do not have the same element type (arg0 element type: f16, arg1 element type: f32).
# [SCALE] ERR = 1.249295566 > 0.000000100   SCALE(type=f16,ne=[100,10,10,10],scale=0.500000,bias=0.000000,inplace=0,v=0): FAIL
# ... then test-backend-ops crashes (exit code 139)
```

The f32 cases pass. The f16 and bf16 cases fail: an f16 input times an f32 constant (the data-type trap in [Two Traps](#two-traps-views-and-data-types)).

### Step 4: Handle views and data types

Read the input with `process_view_input_new()`, and compute in f32, as the CPU backend does:

```cpp
    // The input can be a view. Compute an f16 input in f32 and round once, as the CPU backend does.
    auto input = process_view_input_new(context, 0);
    const auto input_type = input.get_element_type();
    if (input_type != ov::element::f32) {
        input = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    }
    // ... Multiply and Add as in Step 3 ...
    if (input_type != ov::element::f32) {
        res = std::make_shared<ov::op::v0::Convert>(res, input_type);
    }
```

```bash
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops -o SCALE
#   13/15 tests passed
# Failing tests:
#   SCALE(type=f32,ne=[10,10,10,10],scale=2.000000,bias=1.000000,inplace=1,v=1)
#   SCALE(type=bf16,ne=[10,10,10,10],scale=2.000000,bias=1.000000,inplace=1,v=1)
```

Both failures are in place on a strided view (`inplace=1,v=1`). The backend copies the result back densely, so it writes the wrong elements. The CPU device fails the same two cases.

### Step 5: Gate what still fails

Add a case in `is_op_supported_case()`:

```cpp
case GGML_OP_SCALE: {
    if (op->type == GGML_TYPE_BF16) {
        return {false, "SCALE with BF16 type is not supported"};
    }
    // The result is copied back densely, so an in-place SCALE on a strided view would be written wrongly.
    if (op->view_src != nullptr && !ggml_is_contiguous(op)) {
        return {false, "SCALE in place on a non-contiguous view is not supported"};
    }
    break;
}
```

The view condition comes from Step 4. dev also rejects BF16.

```bash
GGML_OPENVINO_DEVICE=CPU ./build/ReleaseOV/bin/test-backend-ops -o SCALE    #   10/10 tests passed
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops -o SCALE    #   10/10 tests passed
GGML_OPENVINO_DEVICE=NPU ./build/ReleaseOV/bin/test-backend-ops -o SCALE    #   6/10 tests passed: the f16 cases fail, as on dev

GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/test-backend-ops support -o SCALE 2>&1 | grep -v "not the selected" \
  | grep -o "op unsupported: .*" | sed "s/op '[^']*' //" | sort | uniq -c
#      4 op unsupported: (SCALE), type bf16: SCALE with BF16 type is not supported
#      1 op unsupported: (SCALE), type f32: SCALE in place on a non-contiguous view is not supported
```

The gated cases no longer count as tests: 15 became 10.

### Step 6: Test with the model

```bash
# No output: every op of the model runs on OpenVINO
GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv -n 4 -p "Hello" 2>&1 \
  | grep -o "op unsupported: .*" | sed "s/op '[^']*' //" | sort | uniq -c

# Greedy output: compare with a dev build (contributing guide, Step 5)
for d in CPU GPU NPU; do
  GGML_OPENVINO_DEVICE=$d ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv --temp 0 -n 32 -p "The capital of France is" 2>/dev/null | md5sum
done
GGML_OPENVINO_FORCE_STATIC=1 GGML_OPENVINO_DEVICE=CPU \
  ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv --temp 0 -n 32 -p "The capital of France is" 2>/dev/null | md5sum
```

The text matched dev's on CPU, GPU and NPU, and the static path on the CPU gave the same text as the CPU: "The capital of France is Paris. Paris is located in the north of France. ..."

### What dev's translator also handles

The translator in dev also handles an in-place `SCALE` that clears the recurrent cache (`op_case` 1, `is_recurrent_cache_reset_case()`). Dense models like granite-4.0-350m do not use it; recurrent and hybrid models do. That is why a change to an op needs a model of each architecture it can reach (contributing guide, Step 5).

---

## Debugging Your Translation

[`dev_doc/OpenVINO-ENV-VARS.md`](https://github.com/ravi9/llama.cpp/blob/dev_backend_openvino/ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md) lists every `GGML_OPENVINO_*` variable for development: debug output, switches that turn off a default optimization, experimental options, memory options and plugin properties. These are the ones you need most while you develop an op:

```bash
M=~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
RUN="./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv -n 1 -p Hello"

# The GGML graph (cgraph_ov.txt) and the OpenVINO IR (model_<timestamp>.xml/.bin), in the current directory
GGML_OPENVINO_DUMP_CGRAPH=1 GGML_OPENVINO_DUMP_IR=1 GGML_OPENVINO_DEVICE=GPU $RUN

# The IR of the small graphs of op tests: IR_naive.xml
GGML_OPENVINO_DUMP_IR=1 GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops -o POOL_2D

# Print the output of named graph nodes (names from cgraph_ov.txt)
GGML_OPENVINO_DEBUG_NODE=ffn_out-0,l_out-0 GGML_OPENVINO_DEBUG_OUTPUT=1 GGML_OPENVINO_DEVICE=CPU $RUN

# The shape of each node, with * at the dynamic (token) dimension
GGML_OPENVINO_DEBUG_DYNAMIC_DIMS=1 GGML_OPENVINO_DEVICE=CPU $RUN > dims.txt

# The NPU's static-shape path, on the CPU or GPU
GGML_OPENVINO_FORCE_STATIC=1 GGML_OPENVINO_DEVICE=CPU $RUN

# Rule out the in-process cache of compiled models and decoders
GGML_OPENVINO_DISABLE_CACHE=1 GGML_OPENVINO_DEVICE=GPU $RUN
```

Where to look first:

| Symptom | Look at |
|---|---|
| Wrong on every OpenVINO device | The translation: dimension order, `op_params`, views, constant types |
| Right on CPU, wrong on GPU | A GPU plugin problem: compare the CPU and GPU IR, and turn passes off with their switches |
| Right on CPU and GPU, wrong on NPU | The static path: reproduce it with `GGML_OPENVINO_FORCE_STATIC=1` on the CPU. If that is right, check for values beyond the f16 range |
| Right in `test-backend-ops`, wrong in a model | The model path: dynamic dimensions (`compute_node_dynamic_dims()`), the `op_case`, or a view input |

To check whether a default optimization causes a wrong result, turn it off with its switch from `dev_doc/OpenVINO-ENV-VARS.md` and compare the greedy output.

---

## Testing the Op

### 1. Build

Build as in [Step 3 of the contributing guide](./contributing-llamacpp-ov.md#step-3--build-with-the-openvino-backend), with warnings as errors, as CI does:

```bash
source /opt/intel/openvino/setupvars.sh
cmake -B build/ReleaseOV -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON -DLLAMA_FATAL_WARNINGS=ON
cmake --build build/ReleaseOV --parallel
```

### 2. Op Tests (`test-backend-ops`)

`test-backend-ops` compares each OpenVINO result with the ggml CPU backend and reports numerical divergence. The `-o` filter takes the short name, not the registry key:

| Registry key | Test filter |
|---|---|
| `GGML_OP_POOL_2D` | `-o POOL_2D` |
| `GGML_UNARY_OP_RELU` | `-o RELU` |
| `GGML_GLU_OP_GEGLU_QUICK` | `-o GEGLU_QUICK` |

```bash
# The tests run on the device GGML_OPENVINO_DEVICE selects; the other OpenVINO devices report 0/0
GGML_OPENVINO_DEVICE=CPU ./build/ReleaseOV/bin/test-backend-ops -o POOL_2D
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops -o POOL_2D
GGML_OPENVINO_DEVICE=NPU ./build/ReleaseOV/bin/test-backend-ops -o POOL_2D

# The support matrix must show your cases as SUPPORTED in the "(selected)" block
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops support -o POOL_2D
```

- **Test every device you have.** A device-specific limitation does not show on the CPU. CI runs `test-backend-ops` on the GPU only.
- **NPU:** the NPU computes in f16, so some cases fail the tolerances of `test-backend-ops` (RELU with bf16, for example). Compare NPU results with dev, not with zero failures.
- A case that fails only on GPU or NPU: gate it in `is_op_supported_case()` for that device, do not disable the op everywhere ([Gating Unsupported Configurations](#gating-unsupported-configurations)).
- Some ops (`FLASH_ATTN_EXT`, for example) accept only the patterns that models use. `test-backend-ops` reports their cases as not supported, which proves nothing: test them through a model.

### 3. Model Tests

`test-backend-ops` runs the op alone, as a small graph. A model runs it inside the full graph: dynamic shapes on CPU and GPU, static shapes on the NPU. Test with a model that uses the op:

```bash
M=<a model that uses the op>
P="The capital of France is"

# Your op must not appear in the log: then it runs on OpenVINO
GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1 GGML_OPENVINO_DEVICE=GPU \
  ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv -n 4 -p "$P" 2>&1 \
  | grep -o "op unsupported: .*" | sed "s/op '[^']*' //" | sort | uniq -c

# Greedy output on each device, and the NPU's static path on the CPU
for d in CPU GPU NPU; do
  GGML_OPENVINO_DEVICE=$d ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv --temp 0 -n 32 -p "$P"
done
GGML_OPENVINO_FORCE_STATIC=1 GGML_OPENVINO_DEVICE=CPU ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -no-cnv --temp 0 -n 32 -p "$P"
```

Then run the tests of [Step 5 of the contributing guide](./contributing-llamacpp-ov.md#step-5--test-your-changes): output against dev, perplexity against the ggml CPU reference, and `llama-bench -fa 1` before and after.

### 4. Op Checklist

For an op PR, add these items to the [PR checklist](./contributing-llamacpp-ov.md#pr-checklist) in your PR description:

```markdown
- [ ] Registry key with the right prefix (`GGML_OP_` / `GGML_UNARY_OP_` / `GGML_GLU_OP_`); a custom translation declared with `GGML_OP_CONVERTER`
- [ ] `compute_op_case()` case if the op has variants; `compute_node_dynamic_dims()` case if it reshapes or permutes
- [ ] Views read with `process_view_input_new()`; constants created with the input's element type
- [ ] Dimension order reversed and checked on a non-square shape
- [ ] `is_op_supported_case()` rejects only the cases that fail, each with a clear reason
- [ ] `test-backend-ops` passes on CPU and GPU; `support` shows the op as SUPPORTED on the selected device
- [ ] Tested in a model that uses the op: not in the `GGML_OPENVINO_LOG_UNSUPPORTED_OPS` log; output right on CPU, GPU and the static path
```

---

## Open a Pull Request

Follow [Steps 6-8 of the contributing guide](./contributing-llamacpp-ov.md#step-6--commit-and-push). The commit prefix is `openvino:`, for example `openvino: add support for GGML_OP_POOL_2D`. In the description of an op PR, also state:

- the devices you tested on;
- the configurations you rejected in `is_op_supported_case()`, and why;
- the model you used to test the op in the full graph.
