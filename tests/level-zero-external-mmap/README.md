# Level Zero External Memory Mapping probe

Standalone diagnostic. It does not link to or modify ArcAngel and does not load a model.

## What it checks

1. Initializes Level Zero and selects a GPU driver/device.
2. Checks whether the driver advertises `ZE_extension_external_memmap_sysmem`.
3. Creates a temporary file, maps it with `mmap`, and fills deterministic data.
4. Imports two disjoint, page-aligned windows through `zeMemAllocHost`.
5. Checks that the returned USM pointer is identical to the original mmap pointer.
6. Copies each imported window to device memory and back to ordinary host USM, then verifies the bytes.
7. Measures import/free latency separately from reuse/copy latency.
8. Prints process RSS/PSS/VmPin and minor/major page-fault counters at selected points.

**Important limitation:** this first probe validates registration and GPU copy-engine access. It does not yet prove that a SYCL/Level Zero compute kernel can dereference the imported pointer. It also fills the mapped test file before importing it, so it is not a demand-paging/RAM-pressure benchmark. Those are separate follow-up tests.

The default test is deliberately small: two 4 MiB windows, 20 import/free iterations, and 20 reuse-copy iterations. Increase sizes only after the small test succeeds.

## Dependencies

- Level Zero runtime and a working Intel GPU driver.
- Level Zero development headers exposing the External Memory Mapping descriptor (Level Zero API 1.14 or newer).
- CMake 3.20+ and a C++17 compiler.

On Debian/Ubuntu-based systems, the development package is commonly named `libze-dev`. Do not upgrade the installed Intel runtime or Mesa stack just to run this test. First inspect the package candidate and install only the headers/development package if compatible with the existing runtime.

## Build

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S tests/level-zero-external-mmap -B /tmp/l0-extmap-build
cmake --build /tmp/l0-extmap-build -j2
```

## Run

```bash
/tmp/l0-extmap-build/l0_external_mmap_probe
```

Optional arguments:

```bash
/tmp/l0-extmap-build/l0_external_mmap_probe --size-mib 4 --windows 2 --iterations 20 --reuse-copies 20
```

Keep the first run at the defaults. The program refuses unreasonable input sizes and never imports the GGUF/model files.

## Safety and interpretation

- Uses a temporary file under `/tmp`; it unlinks the file after creating the mapping.
- Does not call `mlock`, does not change kernel parameters, and does not alter driver/runtime settings.
- Uses read-only imported USM for the source windows.
- Synchronizes the command queue before freeing imported windows.
- The original mmap remains valid until all Level Zero imports have been freed.
- A successful import proves API acceptance and pointer registration, not low RSS, lazy paging, or useful decode performance.
- Record the exact extension result, import/free timings, copy verification, and memory counters. Do not infer full-model behavior from a 4 MiB test.
