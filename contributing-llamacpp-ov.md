# Contributing to the llama.cpp OpenVINO Backend

This guide covers the workflow for a change to the OpenVINO backend of llama.cpp: fork, branch, build, test, and a PR into the development branch.

**Target branch for all PRs:** [`ravi9/llama.cpp` — `dev_backend_openvino`](https://github.com/ravi9/llama.cpp/tree/dev_backend_openvino)

The team takes `dev_backend_openvino` to [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) in batches, as one upstream PR. Everything merged into the development branch must be something that upstream PR can carry. [Step 4](#step-4--make-your-changes) lists the files a PR may change.

---

## Steps Overview

1. [Fork and Clone](#step-1--fork-and-clone)
2. [Create a Feature Branch from `dev_backend_openvino`](#step-2--create-a-feature-branch-from-dev_backend_openvino)
3. [Build with the OpenVINO Backend](#step-3--build-with-the-openvino-backend)
4. [Make Your Changes](#step-4--make-your-changes)
5. [Test Your Changes](#step-5--test-your-changes)
6. [Commit and Push](#step-6--commit-and-push)
7. [Raise a Pull Request](#step-7--raise-a-pull-request)
8. [CI and Review](#step-8--ci-and-review)

How the steps and the two guides fit together:

```
Set up                 Develop                             Validate and submit
Steps 1-3         -->  Step 4: scope and review rules -->  Steps 5-8: tests against dev,
fork, branch,          New or changed op:                  commit, PR, CI, review
build                  Enable New Ops Guide                PR checklist
```

The [PR checklist](#pr-checklist) at the end goes into your PR description.

---

### Step 1 — Fork and Clone

Fork [`ravi9/llama.cpp`](https://github.com/ravi9/llama.cpp) on GitHub, then clone your fork:

```bash
git clone https://github.com/<your-username>/llama.cpp.git
cd llama.cpp

# The development repo. This guide calls the remote "ov": ggml-org/llama.cpp is the real upstream.
git remote add ov https://github.com/ravi9/llama.cpp.git
git fetch ov
```

> **Note:** If your clone already has `ravi9/llama.cpp` under another name (often `upstream`), use that name in place of `ov` below.

---

### Step 2 — Create a Feature Branch from `dev_backend_openvino`

Always branch off `dev_backend_openvino`, **not** `master`:

```bash
git fetch ov
git switch -c my-feature-branch ov/dev_backend_openvino
```

> **Warning:** A branch from `master` misses the OpenVINO work on `dev_backend_openvino`, and the PR shows the difference between the two as your change.

**Keep the branch current.** `dev_backend_openvino` is rebased onto `ggml-org/llama.cpp` master regularly, and force-pushed. After that, your branch still holds the old copies of dev's commits, and the PR shows dozens of commits that are not yours. Rebase only your own commits onto the new dev; do not merge dev into your branch:

```bash
git fetch ov
# <first-own-commit>: the oldest commit of your PR (see the PR's "Commits" tab)
git rebase --onto ov/dev_backend_openvino <first-own-commit>^ my-feature-branch
git log --oneline ov/dev_backend_openvino..my-feature-branch    # must list only your commits
git push --force-with-lease origin my-feature-branch
```

After a rebase, rerun the tests that your PR's claims rest on, and say in the PR that you did.

---

### Step 3 — Build with the OpenVINO Backend

Use the OpenVINO release that [`docs/backend/OPENVINO.md`](https://github.com/ravi9/llama.cpp/blob/dev_backend_openvino/docs/backend/OPENVINO.md) pins (`OPENVINO_VERSION_MAJOR` in its build script). The CI and the validation runs use that release.

```bash
# Linux
source /opt/intel/openvino/setupvars.sh
cat /opt/intel/openvino/runtime/version.txt    # the OpenVINO build to name in your PR

# -DLLAMA_FATAL_WARNINGS=ON makes warnings errors, as in CI
cmake -B build/ReleaseOV -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON -DLLAMA_FATAL_WARNINGS=ON
cmake --build build/ReleaseOV --parallel
```

- Before you open the PR, build once from an empty build directory. An incremental build does not recompile unchanged files, so it can hide a warning.
- CI also builds on Windows with MSVC, which reports warnings that GCC does not. For Windows builds, see the [Build Instructions](https://github.com/ravi9/llama.cpp/blob/dev_backend_openvino/docs/backend/OPENVINO.md#build-instructions) in the OpenVINO docs.

---

### Step 4 — Make Your Changes

**Where the code is** (paths under `ggml/src/ggml-openvino/`):

| Path | What it does |
|---|---|
| `ggml-openvino.cpp` | Device registration, buffers, `supports_op`. An op it rejects runs on another backend. |
| `ggml-decoder.cpp` | Walks the ggml graph: inputs, dynamic dimensions, the `op_case` of each node, outputs. |
| `utils.cpp` | Graph compute: conversion, compilation, the in-process graph cache, NPU static padding. |
| `openvino/op_table.cpp`, `openvino/op/*.cpp` | One translator for each GGML op. |
| `openvino/pass/`, `openvino/pass_registry/` | Graph passes after translation: fusions and plugin workarounds, per device. |
| `ggml-quants.cpp` | Weight repacking into the OpenVINO compressed form. |
| `model-cache.cpp` | The compiled-model cache on disk: keys, `cache_settings`, the cache version. |
| `ggml-openvino-extra.cpp` | The list of `GGML_OPENVINO_*` environment variables. |
| `dev_doc/` | Developer docs: environment variables, recurrent cache, compiled-model cache. |

User docs: `docs/backend/OPENVINO.md`.

**New or changed op:** follow the [Enable New Ops Guide](./enable-llamacpp-ov-new-ops.md). It covers how to find unsupported ops (`GGML_OPENVINO_LOG_UNSUPPORTED_OPS`), the translation, gating, debugging and op tests, with a worked example. Then continue with Step 5 here.

**Debug variables:** [`dev_doc/OpenVINO-ENV-VARS.md`](https://github.com/ravi9/llama.cpp/blob/dev_backend_openvino/ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md) lists every `GGML_OPENVINO_*` variable for development: graph and IR dumps, tensor prints, the unsupported-ops log, and switches that turn off a default optimization. [Debugging Your Translation](./enable-llamacpp-ov-new-ops.md#debugging-your-translation) shows the ones you need most. They help with any change, not only ops.

**Files a PR may change.** The upstream PR can carry only OpenVINO changes. A PR that changes other files is not merged until those changes are removed.

| May change | Must not change |
|---|---|
| `ggml/src/ggml-openvino/**` | `tests/`, including `test-backend-ops.cpp` |
| `docs/backend/OPENVINO.md` | `src/` (model graphs), `common/`, `tools/` |
| `.devops/openvino.Dockerfile` | Other backends, `ggml/src/ggml.c`, `ggml/include/` |
| `.github/workflows/build-openvino.yml`, `ci-self-hosted-openvino.yml` | CMake files outside the backend |
| The OpenVINO jobs in `release.yml`, `release-publish.yml`, `build-cache.yml`, and `.github/actions/*-setup-openvino` | Jobs of other backends in shared workflows |

- When OpenVINO computes a case wrongly, fix it in the backend: in the translator, in a pass, or with a narrow `supports_op` rejection. Do not change a model graph in `src/models/`: that changes the graph for every backend.
- Never change a test to make it pass.

**Rules that reviews check:**

- **`supports_op`:** keep each rejection narrow (device, type, shape) and comment why. It is called in three places: by `test-backend-ops` before any buffer exists, by the model loader with a dummy buffer, and by the scheduler. A condition on buffer usage can move model weights off the device.
- **Every path:** a change to an op or to the decoder must work on the dynamic path (CPU, GPU), the static path (NPU; test it on CPU or GPU with `GGML_OPENVINO_FORCE_STATIC=1`), and the op-test path for small graphs. Also check SDPA and the manual GQA attention when you touch attention.
- **New `GGML_OPENVINO_*` variable:**
  1. Add it to the list in `ggml-openvino-extra.cpp`.
  2. Document it in [`dev_doc/OpenVINO-ENV-VARS.md`](https://github.com/ravi9/llama.cpp/blob/dev_backend_openvino/ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md), and in the table in `docs/backend/OPENVINO.md` if users need it.
  3. Add it to `cache_settings` in `model-cache.cpp` if it changes the converted model.
  4. Read it only on the devices it applies to.
- **Compiled-model cache:** if your change converts the same graph into a different OpenVINO model, bump the version in `model-cache.cpp` and add a comment line for it. Otherwise a cache written by an older build loads the old model. Two graphs that need different models must also get different cache keys.
- **Optimizations:** turn one on by default only when it is validated, and keep a variable that turns it off. Back it with on and off runs.
- **Stateless execution only:** `GGML_OPENVINO_STATEFUL_EXECUTION` is deprecated. Do not add code or tests for the stateful mode.
- **Format:** format the changed lines with the backend's `.clang-format`:

  ```bash
  git clang-format ov/dev_backend_openvino    # formats only the lines your branch changes
  ```

**AI agents:** the changes go to `ggml-org/llama.cpp`, so its [`AGENTS.md`](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md) applies. Many agents do not load `AGENTS.md` on their own. Please tell your agent explicitly, e.g.:

```text
Read AGENTS.md and follow it strictly. Then review all changes in this branch against it and fix any violation.
```

---

### Step 5 — Test Your Changes

Compare every result with `dev_backend_openvino` at the same base, so that a failure that already exists on dev is not counted against your change. Build dev in a second worktree once:

```bash
git worktree add ../llama.cpp-dev ov/dev_backend_openvino
cmake -S ../llama.cpp-dev -B ../llama.cpp-dev/build/ReleaseOV -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON
cmake --build ../llama.cpp-dev/build/ReleaseOV --parallel
```

The commands below use these variables. For more models, use the links in the [Validated Models](https://github.com/ravi9/llama.cpp/blob/dev_backend_openvino/docs/backend/OPENVINO.md#validated-models) table.

```bash
M=~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf     # see "Download Sample Model" in docs/backend/OPENVINO.md
DEV=../llama.cpp-dev/build/ReleaseOV/bin
PR=./build/ReleaseOV/bin
P="The capital of France is"
```

**What to run:**

| Your change | Run |
|---|---|
| Any change | One model on CPU (minimum), and on GPU and NPU if you have them |
| An op translator or `supports_op` | [Testing the Op](./enable-llamacpp-ov-new-ops.md#testing-the-op): `test-backend-ops` on CPU and GPU, and a model that uses the op |
| Decoder, graph conversion, KV cache, compiled-model cache | Greedy output against dev on several architectures; prompts of 1 token and of several hundred tokens in one process; a compiled-model cache run |
| Numerics: precision, quantization, fusions | Perplexity against the ggml CPU reference |
| A speed or memory claim | `llama-bench` before and after, with repetitions |
| NPU paths | A run on the NPU with a small context, or the static path on CPU or GPU |

**Run a model:**

```bash
for d in CPU GPU NPU; do
  GGML_OPENVINO_DEVICE=$d $PR/llama-completion -m $M -c 512 -no-cnv --temp 0 -n 32 -p "$P"
done
```

**Greedy output against dev.** `--temp 0` makes the output deterministic. The same hash means the same text:

```bash
for d in CPU GPU; do
  for b in $DEV $PR; do
    echo "$d $b: $(GGML_OPENVINO_DEVICE=$d $b/llama-completion -m $M -no-cnv --temp 0 -n 64 -p "$P" 2>/dev/null | md5sum)"
  done
done
```

Run it on models of each architecture your change can reach: dense (Llama-3.2-1B), MoE (granite-3.1-1b-a400m), sliding-window attention (gemma-3), recurrent and hybrid (Qwen3.5, LFM2.5, Falcon-H1), and embedding models (`llama-embedding`). A change that is meant to change numerics will change the text: then compare perplexity.

**Perplexity against the ggml CPU reference** (`-dev none` runs the ggml CPU backend):

```bash
./scripts/get-wikitext-2.sh
W=wikitext-2-raw/wiki.test.raw
$PR/llama-perplexity -m $M -f $W -c 512 -b 512 --chunks 4 -dev none                      # reference
for d in CPU GPU; do
  GGML_OPENVINO_DEVICE=$d $PR/llama-perplexity -m $M -f $W -c 512 -b 512 --chunks 4
  GGML_OPENVINO_DEVICE=$d $DEV/llama-perplexity -m $M -f $W -c 512 -b 512 --chunks 4
done
```

A small gap to the reference is normal (the GPU computes in f16). NaN, or a jump between dev and your branch, is a bug.

**Short and long prompts in one process.** A graph built for a one-token prompt must not be reused wrongly for a longer prompt, and the other way round:

```bash
$PR/llama-server -m $M -c 2048 --port 8080 &
sleep 20
curl -s localhost:8080/completion -d '{"prompt": "Hi", "n_predict": 8, "temperature": 0}'
LONG=$(python3 -c 'print("The quick brown fox jumps over the lazy dog. " * 60)')
curl -s localhost:8080/completion -d "{\"prompt\": \"$LONG\", \"n_predict\": 16, \"temperature\": 0}"
kill %1
```

**Compiled-model cache.** The second run must read the cache (`-lv 4` prints the cache lines) and give the same text:

```bash
export GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=/tmp/ov-cache
rm -rf $GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR
$PR/llama-completion -m $M -no-cnv --temp 0 -n 16 -p "$P" -lv 4                                       # writes the cache
GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY=1 $PR/llama-completion -m $M -no-cnv --temp 0 -n 16 -p "$P" -lv 4   # reads it only
unset GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR
```

**Op tests.** `test-backend-ops` compares each OpenVINO result with the ggml CPU backend. It runs the tests on the device that `GGML_OPENVINO_DEVICE` selects; the other OpenVINO devices report `0/0`. CI runs it on the GPU only, so run the CPU pass yourself:

```bash
GGML_OPENVINO_DEVICE=CPU $PR/test-backend-ops -o POOL_2D
GGML_OPENVINO_DEVICE=GPU $PR/test-backend-ops -o POOL_2D
```

See [Testing the Op](./enable-llamacpp-ov-new-ops.md#testing-the-op) in the new-ops guide.

**ctest,** with the exclusions CI uses (`CTEST_EXCLUDE` in `.github/workflows/build-openvino.yml`):

```bash
GGML_OPENVINO_DEVICE=GPU ctest --test-dir build/ReleaseOV -L main -E "test-llama-archs|test-llama-context|test-fp8-kv" --output-on-failure
```

**Speed.** Use the same model, device and build options for both builds. `-fa 1` is required; `llama-bench` prints the spread (`±`) of the repetitions:

```bash
for b in $DEV $PR; do
  GGML_OPENVINO_DEVICE=GPU $b/llama-bench -m $M -fa 1 -p 512 -n 128 -r 5
done
```

**NPU.** Keep the context small. Without an NPU, run the NPU's static-shape path on the CPU or GPU:

```bash
GGML_OPENVINO_DEVICE=NPU $PR/llama-completion -m $M -c 512 -no-cnv --temp 0 -n 32 -p "$P"
GGML_OPENVINO_FORCE_STATIC=1 GGML_OPENVINO_DEVICE=CPU $PR/llama-completion -m $M -c 512 -no-cnv --temp 0 -n 32 -p "$P"
```

**Optional — run the OpenVINO CI locally** (the same `ci/run.sh` command that the self-hosted OpenVINO CI runs on your PR):

```bash
source /opt/intel/openvino/setupvars.sh
GG_BUILD_OPENVINO=1 GGML_OPENVINO_DEVICE=GPU GG_BUILD_LOW_PERF=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt
```

- Without an Intel GPU, use `GGML_OPENVINO_DEVICE=CPU`.
- It makes clean Debug and Release builds in `build-ci-debug/` and `build-ci-release/`, then runs `ctest` and `test-backend-ops`. Compiler warnings are errors, as in CI.
- The logs go to `./tmp/results/`. A non-zero exit code means a step failed.
- One-time setup: `sudo apt-get install -y git-lfs python3-venv unzip && git lfs install`.
- It takes about 30-45 min, mostly in `test-backend-ops`, and uses about 4 GB of disk.

---

### Step 6 — Commit and Push

Commit subjects start with the area, then a short, lowercase, imperative description:

| Change | Prefix | Example |
|---|---|---|
| Backend code | `openvino:` | `openvino: add support for GGML_OP_POOL_2D` |
| Docs only | `docs :` | `docs : update the OpenVINO validated models` |
| CI only | `ci :` | `ci : run the OpenVINO self-hosted job on Ubuntu 26.04` |

Older commits use `ggml-openvino:`; new commits use `openvino:`. Every subject says what that commit changes: not "more cleanup" or "restore this part". In the commit body, say what was wrong and why the change fixes it.

```bash
git status        # check that only your changes are listed
git add -u        # stage changes to tracked files; add new files by name: git add <file>
git commit -m "openvino: <what changed>"
git push origin my-feature-branch
```

Once review starts, add new commits on top. Do not squash or rewrite them, except to rebase onto a new `dev_backend_openvino` ([Step 2](#step-2--create-a-feature-branch-from-dev_backend_openvino)).

---

### Step 7 — Raise a Pull Request

1. Go to your fork on GitHub: `https://github.com/<your-username>/llama.cpp`
2. Click **"Compare & pull request"** for your branch.
3. Set the base repository and branch:
   - **Base repository:** `ravi9/llama.cpp`
   - **Base branch:** `dev_backend_openvino`

   > **Warning:** GitHub may default the base repository to `ggml-org/llama.cpp`. Change it to `ravi9/llama.cpp` with base branch `dev_backend_openvino` before you submit.

4. Keep **"Allow edits by maintainers"** checked, so that a reviewer can push a fix commit to your branch.
5. **Title:** `openvino: <what it fixes or adds>`, plain, at most about 65 characters.
6. **Description:** fill in the sections of the PR template.
   - **Overview:** what the change does and why.
   - **Additional information:** the changes per file; how you tested (below); known limitations; the [PR checklist](#pr-checklist).
   - **Requirements:** keep this section, and fill in the AI usage disclosure.
7. Read the description as an outside reader would. Remove links to internal trackers, names that only your team knows ("PR C", "L12"), and text left over from AI tools.
8. Submit the PR.

**How you tested,** in the description:

- Hardware (CPU, GPU, NPU), OS, GPU and NPU driver versions.
- The OpenVINO build (`runtime/version.txt`) and the `dev_backend_openvino` commit you built on.
- Models with their quantization, the devices, and the commands.
- Each result next to dev's result. Give every claim its own test: "same output" needs a greedy comparison or perplexity numbers; "faster" needs `llama-bench` before and after.
- Results from a nightly or a local OpenVINO build are welcome in the description; say which build. Docs claims must hold with the OpenVINO release that the docs pin.

[ravi9/llama.cpp#442](https://github.com/ravi9/llama.cpp/pull/442) is a good example: it names the exact OpenVINO builds, the hardware and the base commit, and puts each result next to the result without the change.

> **Note:** PRs target `dev_backend_openvino`, **not** `master`. The team takes the changes to `ggml-org/llama.cpp` after validation.

---

### Step 8 — CI and Review

A PR that changes `ggml/src/ggml-openvino/` starts two workflows:

| Workflow | What it does | Time |
|---|---|---|
| `CI (openvino)` | Windows build with MSVC, then `ctest` | about 20 min |
| `CI (self-hosted OpenVINO backend)` | Linux on an Intel GPU: Debug and Release builds with warnings as errors, `ctest`, `test-backend-ops` | about 45 min |

- The runs of a first-time contributor wait until a maintainer approves them.
- A failed run's log usually names the problem: `gh run view <run-id> -R ravi9/llama.cpp --log-failed`.
- A reviewer may push a fix commit on top of your commits. Pull it before you push again: `git pull --ff-only origin my-feature-branch`.
- A failure can come from outside your change, for example a download error or a runner problem. Compare with the same job on other recent PRs before you change code.
- Answer review comments with new commits.
- Merge only after both workflows pass and a reviewer approves.

---

## PR checklist

Copy this list into the **Additional information** section of your PR, and tick what you did. When an item does not apply, leave it unticked and add a short reason. For an op PR, also add the [op checklist](./enable-llamacpp-ov-new-ops.md#4-op-checklist).

```markdown
- [ ] Based on the current `dev_backend_openvino`, with no merge commits from dev
- [ ] Changes only the OpenVINO paths (Step 4): nothing in `tests/`, `src/`, `common/` or other backends
- [ ] Clean build with `-DLLAMA_FATAL_WARNINGS=ON`: 0 warnings
- [ ] Changed lines formatted with `git clang-format`
- [ ] Tested against dev at the same base: a model on CPU, and on GPU and NPU where the change applies; OpenVINO build named
- [ ] `test-backend-ops` on CPU and GPU for every op touched
- [ ] No new unsupported ops in the models tested (`GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1`)
- [ ] Output checked: greedy text against dev, or perplexity against the ggml CPU reference (`-dev none`)
- [ ] Decoder, graph or cache change: tested with prompts of 1 and of several hundred tokens, and with the compiled-model cache
- [ ] New `GGML_OPENVINO_*` variable: in `ggml-openvino-extra.cpp`, in `dev_doc/OpenVINO-ENV-VARS.md`, and in `cache_settings` if it changes the converted model
- [ ] The same graph converts into a different model: cache version bumped in `model-cache.cpp`
- [ ] Speed or memory claim: `llama-bench -fa 1` before and after, with repetitions
- [ ] Docs updated for user-facing changes; docs claims hold with the pinned OpenVINO release; no performance numbers in the docs
- [ ] Commit subjects start with `openvino:` (`docs :` for docs only)
- [ ] Description readable outside the team: no internal links, no text left over from AI tools
- [ ] AI usage disclosure filled in under Requirements
```
