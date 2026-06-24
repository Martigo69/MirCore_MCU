# Python Reference

This folder vendors the original Python `mir_core` package used as the source
reference for the MCU port.

It includes:

- model definitions
- training modules
- datasets and loaders
- preprocessing
- evaluation
- postprocessing
- packaged baseline checkpoints

The MCU firmware does not compile this Python code. It is included so the repo
is self-contained for checkpoint export, training reference, and numerical
comparison against the original PyTorch models.

Install locally from `MirCore_MCU`:

```powershell
python -m pip install -e .\python_reference
```

Then import:

```python
import mir_core
```
