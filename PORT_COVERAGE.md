# MIR Core To MCU Port Coverage

This file compares available `mir-core` Python code against the current
`MirCore_MCU` C++ port.

## Summary

`MirCore_MCU` is not a complete C++ port of all `mir-core` code.

The original Python `mir_core` package is bundled under `python_reference/` for
training, datasets, preprocessing, evaluation, postprocessing, checkpoint
loading, and PyTorch reference behavior. The C++ MCU runtime under `src/` ports
only the firmware-side inference pieces.

Current status:

- Complete enough for first MCU inference integration: BockTCN
- Architecture-level runtime started: BeatNet, BeatNet+, MultiHead BeatNet,
  MelCNN, MFCCCNN, BeatNetConvClassifier
- Fixed-shape C++ forward path added: BEAST, SpecTNT
- Bundled as Python reference, not C++: training, datasets, desktop evaluation,
  plotting, preprocessing, DBN/particle-filter postprocessing

## Model Coverage

| mir-core source | MCU location | Status |
| --- | --- | --- |
| `models/bock_tcn/tcn.py` | `src/mir_core_mcu/models/bock_tcn/` | Ported for fixed-window inference |
| `models/beatnet/crnn.py` | `src/mir_core_mcu/models/beatnet/beatnet.h` | Runtime architecture ported; baseline exporter and generated model-1 arrays present from packaged checkpoint SHA256 `619091bc317ca3e83b45591d46f6de3d5a41588bcb39fe9fe7be30cffa6aca84` |
| `models/beatnet/beatnet_plus.py` | `src/mir_core_mcu/models/beatnet/beatnet.h` | Single-branch runtime architecture ported; dual branch not ported |
| `models/beatnet/multihead.py` | `src/mir_core_mcu/models/beatnet/multihead.h` | Structure ported; exporter still needed |
| `models/classifier/architectures.py` | `src/mir_core_mcu/models/classifier/` | MelCNN, MFCCCNN, BeatNetConvClassifier ported; MelCNNAttention not ported |
| `models/classifier/genre_classifier.py` | none | Not ported |
| `models/beast/model.py` | `src/mir_core_mcu/models/beast/` | Fixed-shape C++ forward path added; needs PyTorch numerical validation |
| `models/beast/attention.py` | `src/mir_core_mcu/runtime/transformer_ops.h` | Multi-head attention kernel added; relative-position exactness still needs validation |
| `models/beast/Streaming_encoder_layer.py` | `src/mir_core_mcu/models/beast/beast.cpp` | Fixed-window encoder path added; contextual streaming block parity needs validation |
| `models/beast/trasformer_utils.py` | `src/mir_core_mcu/runtime/transformer_ops.h` | LayerNorm/feed-forward kernels added |
| `models/beast/utils.py` | none | Not ported |
| `models/spectnt/model.py` | `src/mir_core_mcu/models/spectnt/` | Fixed-shape C++ forward path added; needs PyTorch numerical validation |

## Non-Model Runtime Coverage

| mir-core source | MCU status |
| --- | --- |
| `beats/schema.py` | Not ported as a separate module; basic output conventions are embedded in structs |
| `beats/tensor_converters.py` | Partially represented by output mapping in model code |
| `preprocessing/*` | Not ported |
| `postprocessing/peak_picking.py` | Not ported |
| `postprocessing/dbn.py` | Not ported |
| `postprocessing/particle_filter.py` | Not ported |
| `datasets/*` | Bundled in `python_reference/mir_core/datasets`; not converted to MCU C++ |
| `training/*` | Bundled in `python_reference/mir_core/training`; not converted to MCU C++ |
| `evaluation/*` | Bundled in `python_reference/mir_core/evaluation`; not converted to MCU C++ |
| `classifier/experiments/*` and `beats/experiments/*` | Bundled in `python_reference`; not converted to MCU C++ |

## Exporter Coverage

| Exporter | Status |
| --- | --- |
| `tools/export_bock_tcn_mcu_model.py` | Present |
| `tools/export_beatnet_mcu_model.py` | Present; defaults to packaged mir-core BeatNet model-1 baseline |
| `tools/export_beatnet_plus_mcu_model.py` | Present; defaults to packaged mir-core BeatNet+ baseline |
| `tools/export_beast_mcu_model.py` | Present |
| `tools/export_spectnt_mcu_model.py` | Present |
| MultiHead BeatNet exporter | Not present yet |
| Classifier exporter | Not present yet |

## Duplicate File Policy

There should be no compatibility copies at the root of `MirCore_MCU`.

Canonical locations:

- Python exporters: `tools/`
- C++ runtime: `src/mir_core_mcu/`
- Generated weights: `generated/`
- Local checkpoints: `checkpoints/`
