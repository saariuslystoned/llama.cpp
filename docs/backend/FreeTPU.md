# llama.cpp for FreeTPU Accelerator

> [!WARNING]
> **Precision & quality loss:** `F32` `MUL_MAT` ops offloaded to FreeTPU are dynamically quantized to `INT8`, which causes noticeable quality degradation compared to running on the CPU. Prefer `Q8_0` models to match native `INT8` weights.

## Background

The FreeTPU backend offloads supported GGML operations to Google Tensor EdgeTPU hardware through the external [`libfreetpu`](https://github.com/freesilicon/freetpu) library.

## Hardware Support

| Hardware         | Status    | Verified                                          |
| ---------------- | --------- | ------------------------------------------------- |
| Google Tensor G5 | Supported | Pixel 10 Pro Fold (Linux arm64, `libfreetpu`)     |
| Google Tensor G6 | Supported | Pixel 11 Pro XL (Android arm64, `libfreetpu`)     |

Requires `/dev/edgetpu-soc`, `/dev/dma_heap/system`, and the target-matched DIVE interpreter binary (`dive_interp_rv64.bin`, discoverable via `FREETPU_DIVE_INTERP_PATH` or standard firmware paths). If the device is unavailable, `FreeTPU` reports 0 devices and `llama.cpp` falls back to CPU.

## Data Types Supported

| Data Type | Status    | Notes                                                               |
| --------- | --------- | ------------------------------------------------------------------- |
| Q8_0      | Supported | `MUL_MAT` (`src0=Q8_0`, `src1=F32\|Q8_0`, `dst=F32`, `M >= 1`) with persistent immutable weight caching and consecutive sibling batching |
| F32       | Supported | `MUL_MAT` only (`M >= 16`); dynamically quantized to `Q8_0` / `INT8` |

Additional quantized weight formats (`Q4_0`, `Q4_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) are already supported in `libfreetpu` and can be added in follow-up PRs.

## CMake Options

| CMake Option   | Default Value | Description                            |
| -------------- | ------------- | -------------------------------------- |
| `GGML_FREETPU` | `OFF`         | Compile llama.cpp with FreeTPU support |
| `FREETPU_ROOT` | `""`          | Override `libfreetpu` install prefix   |

## 1. Build `libfreetpu`

```sh
git clone https://github.com/freesilicon/freetpu
cd freetpu
cmake -S libfreetpu -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
cmake --install build --prefix /opt/freetpu
```

## 2. Build `llama.cpp`

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_FREETPU=ON \
    -DFREETPU_ROOT=/opt/freetpu
cmake --build build -j$(nproc)
```

## 3. Verify & Run

```sh
build/bin/llama-bench --list-devices
build/bin/test-backend-ops test -b FreeTPU -o MUL_MAT
```
