# Installing ArcAngel

The short version is in the [README](../README.md#install). Docker: [docker.md](docker.md).

## Quick start

```
git clone https://github.com/itstxl/arcangel && cd arcangel
./install.sh
```

The installer asks which card you have (it detects it), which setup you want (full VRAM or offload, see
[below](../README.md#models)) and, if Docker is available, whether to run natively or in a container. It shows
a plan, and after one "Go ahead?" it:

1. installs the compiler and GPU runtime if they are missing (asks for your password), or builds a Docker image
2. downloads the right model from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF),
   or reuses a copy already on disk, and the DFlash2 draft model for speculative decoding (full VRAM, 1 GB;
   `--no-dflash2` skips it)
3. builds the engine for your card (a few minutes)
4. sets up the `arcangel` service and, if you use opencode, adds the model to it
5. starts the server and checks that it answers

Then, in opencode, pick **Inkling 2 Mini (ArcAngel)**. Running the installer again is safe and is also how you
change card or setup. `./uninstall.sh` removes the service, the opencode entry and the settings (the model is
kept unless you add `--models`).

<details><summary>Options for scripted installs</summary>

`./install.sh --help` lists them all. The main ones:

| Option | Effect |
|---|---|
| `--card ID`, `--setup vram\|offload`, `-y` | install without questions (`--list-cards` shows the IDs and recipes) |
| `--model qwen4`, `--setup q2\|iq3\|q4` | Qwen4-35B-A3B and its recipe (`iq3` is UD-IQ3_XXS) |
| `--setup dual` (Inkling), `--dual` (Qwen4) | **experimental**: the model split across two of the same card |
| `--docker` / `--native` | choose how it runs |
| `--model FILE` | use a GGUF you already have |
| `--ctx N`, `--kv-bits 4\|8`, `--port N` | override the recipe |
| `--no-service`, `--no-opencode`, `--no-deps` | skip a step |
| `--build-only` | only install the tools and build (no GPU needed) |

</details>

## On Omarchy

[omarchy-arcangel](https://github.com/itstxl/omarchy-arcangel) is a bar widget for ArcAngel. Add it with:

```
omarchy plugin add https://github.com/itstxl/omarchy-arcangel --enable
```

Then open ArcAngel in the bar and click **Set up**. The panel runs this installer in a terminal; it clones
ArcAngel first when there is no checkout yet. It shows your card's setups (full VRAM and offload) and lets you
switch between them. It also has Start, Stop and Start at login for the service, and shows speed, context and
card memory. One click opens a coding agent on the model (OpenCode, pi, omp, Crush or Hermes) in a folder you
pick.

<details><summary>Why these quantizations</summary>

- Q8_K_XL is not offered: its experts are the same NVFP4 as Q4_K_XL's in layers 0-19, and it only widens the
  dense layers and layers 20-23 (already Q8_0 in Q4_K_XL) to BF16. So the larger cards spend their memory on
  context instead.
- For Inkling 2 Mini, Q3_K_XL, IQ3_XXS and IQ4_XS use weight formats its engine does not support yet (Q3_K, IQ3_S,
  IQ4_NL).
- The B570's offload recipe keeps one more looped layer in RAM, to fit in 10 GB.

</details>

## Requirements

For the native route the installer checks and installs these (with sudo, after asking):

- Linux 6.12+ with the `xe` (or `i915`) driver, and an Intel Xe2 GPU
- Intel oneAPI DPC++/C++ compiler 2025.1 or newer (tested: 2026.0), Level Zero, and the Intel compute runtime
  with `ocloc`
- CMake 3.24+ (Ninja optional, for faster builds), Python 3.10+ with venv (`python3-venv` on Debian / Ubuntu),
  and 10-20 GB of disk for the model

With `--no-deps` the installer only checks, and prints the command that installs whatever is missing.

| Distribution | Native install |
|---|---|
| Arch, CachyOS, Omarchy, EndeavourOS | tested end to end on a B580 |
| Ubuntu 24.04, 25.10 | packages and build tested (container, no GPU); adds Intel's oneAPI repository, and on 24.04 Intel's graphics PPA |
| Ubuntu 26.04 | native route run on two Arc Pro B70s by a user (issue #13) |
| Fedora 43 | packages and build tested (container, no GPU); adds Intel's oneAPI repository |
| Debian 13 | no Intel GPU runtime packages: use the Docker route (the installer recommends it there) |
| others | install the list above yourself, or use Docker |

Before downloading anything, the installer checks the compiler version, the kernel, the GPU driver and that
Level Zero can see the GPU, so a missing piece shows up in seconds rather than after a 10 GB download.
