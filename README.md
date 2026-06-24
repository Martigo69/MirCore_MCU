# MIR Core MCU

MCU-oriented C++ inference runtime and checkpoint exporters for selected
`mir-core` beat, downbeat, and music-information-retrieval models.

This project is designed to be uploaded and used as a standalone GitHub repo.
It includes:

- C++ MCU runtime code under `src/mir_core_mcu/`
- generated MCU weight arrays under `generated/`
- Python checkpoint exporters under `tools/`
- a vendored Python reference copy of `mir_core` under `python_reference/`
- packaged baseline checkpoints from `mir-core`

This is **not** a file-for-file C++ rewrite of the whole Python project.
Training, datasets, evaluation, preprocessing, and postprocessing remain in the
bundled Python reference package. The MCU code focuses on firmware-side
inference.

For the exact port status, see [PORT_COVERAGE.md](PORT_COVERAGE.md).

## Repository Layout

```text
MirCore_MCU/
  src/mir_core_mcu/
    runtime/                 shared C++ math kernels
    models/
      bock_tcn/              BockTCN MCU runtime
      beatnet/               BeatNet, BeatNet+, MultiHead BeatNet runtime
      beast/                 BEAST fixed-shape MCU runtime
      classifier/            MelCNN, MFCCCNN, BeatNetConvClassifier runtime
      spectnt/               SpecTNT fixed-shape MCU runtime
  generated/
    beatnet/                 exported BeatNet model-1 baseline arrays
    bock_tcn/                BockTCN generated arrays
    beast/                   BEAST export target
    beatnet_plus/            BeatNet+ export target
    classifier/              classifier export target
    spectnt/                 SpecTNT export target
  tools/                     Python checkpoint-to-C++ exporters
  python_reference/          original Python mir_core package and baselines
  checkpoints/               optional local custom checkpoints
```

## Requirements

For Python export tools:

- Python 3.10 or newer
- PyTorch, only when reading `.pt` or `.pkl` checkpoints
- NumPy

For MCU firmware:

- A C++17-capable embedded toolchain
- PlatformIO if you want to consume this as a PlatformIO library

Install the bundled Python reference package:

```powershell
cd C:\Users\mrity\Downloads\Beatrate\MirCore_MCU
python -m pip install -e .\python_reference
```

Optional syntax check for exporter scripts:

```powershell
python -m py_compile tools\export_beatnet_mcu_model.py tools\export_beatnet_plus_mcu_model.py tools\export_bock_tcn_mcu_model.py tools\export_beast_mcu_model.py tools\export_spectnt_mcu_model.py
```

If Windows blocks PyTorch DLL loading, the exporters that read checkpoints will
not run in that Python environment. The pre-exported BeatNet baseline arrays are
already committed under `generated/beatnet/`.

## Baseline Checkpoints

The repo includes the packaged baselines from `mir-core` in
`python_reference/mir_core/checkpoints/`.

Default baselines:

```text
python_reference/mir_core/checkpoints/bocktcn/baseline.pkl
python_reference/mir_core/checkpoints/beatnet/model_1_weights.pt
python_reference/mir_core/checkpoints/beatnet_plus/baseline.pt
python_reference/mir_core/checkpoints/beast/baseline.pt
```

Default baseline SHA256 values:

```text
bocktcn:      f406175bf34b017ec2a6930f17d777631eebed312cec0eada9803f4867e99251
beatnet:      619091bc317ca3e83b45591d46f6de3d5a41588bcb39fe9fe7be30cffa6aca84
beatnet_plus: ed52f90e27ff9b5ef3c63f59c6d4b37366f60a21a48ea1d46d7c3e18d6f1977e
beast:        e77f272f1c1f68521958d3947b1d7b72616fda2281755417b96dd6d3f7ddddc4
```

Put your own checkpoints in `checkpoints/` if you want to override these.

## Export Weights

Run commands from the repo root:

```powershell
cd C:\Users\mrity\Downloads\Beatrate\MirCore_MCU
```

Export BeatNet model 1:

```powershell
python tools\export_beatnet_mcu_model.py
```

Export BeatNet+:

```powershell
python tools\export_beatnet_plus_mcu_model.py
```

Export BockTCN:

```powershell
python tools\export_bock_tcn_mcu_model.py
```

Export BEAST:

```powershell
python tools\export_beast_mcu_model.py
```

Export SpecTNT with a custom checkpoint:

```powershell
python tools\export_spectnt_mcu_model.py --checkpoint checkpoints\spectnt.pt
```

Generated arrays are written under `generated/<model>/`.

## Use From C++

Include runtime headers from `src/` and generated weights from `generated/`.

BeatNet baseline example:

```cpp
#include "mir_core_mcu/models/beatnet/beatnet.h"
#include "generated/beatnet/beatnet_mcu_weights.h"

mir_core_mcu::beatnet::BeatNetCRNN model;
auto weights = mir_core_mcu::beatnet::baselineModel1Weights();
```

BockTCN:

```cpp
#include "mir_core_mcu/models/bock_tcn/bock_tcn_mcu_infer.h"
```

BEAST:

```cpp
#include "mir_core_mcu/models/beast/beast.h"
```

SpecTNT:

```cpp
#include "mir_core_mcu/models/spectnt/spectnt.h"
```

## PlatformIO Use

`library.json` allows this folder to be consumed as a PlatformIO library.

From another PlatformIO firmware project:

```ini
lib_deps =
  file://C:/Users/mrity/Downloads/Beatrate/MirCore_MCU
```

Then build:

```powershell
python -m platformio run
```

## What Is Ported

Implemented or started in C++:

- BockTCN fixed-window inference
- BeatNet CRNN
- BeatNet+ single-branch CRNN
- MultiHead BeatNet structure
- MelCNN
- MFCCCNN
- BeatNetConvClassifier
- BEAST fixed-shape forward path
- SpecTNT fixed-shape forward path

Bundled as Python reference, not converted into MCU C++:

- training loops
- datasets and dataloaders
- evaluation and plotting
- desktop preprocessing
- DBN and particle-filter postprocessing
- experiment preset helpers

Still needing validation or future work:

- numerical parity tests for BEAST and SpecTNT against PyTorch checkpoints
- BeatNet+ generated C++ arrays after PyTorch export can run
- classifier exporters
- MultiHead BeatNet exporters
- full firmware examples for each model family

## Notes For GitHub

This repository includes baseline checkpoint binaries from `mir-core`. The
largest included checkpoint is below GitHub's 100 MB per-file limit, but the
repository is still relatively large. If you later export BEAST weights into
C++ arrays, those files may become very large; consider Git LFS if needed.
