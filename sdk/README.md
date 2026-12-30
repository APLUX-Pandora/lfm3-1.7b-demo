# LFM3-1.7B SDK

Python and C SDK for running LFM3-1.7B on Qualcomm NPU devices via the PNPU backend.

## What's included

| Path | Contents |
| --- | --- |
| `include/` | C ABI headers (`pandora_lfm3_1p7b.h`, `pandora_runtime.h`) |
| `lib/` | Single statically-merged native library (`libpandora_lfm3_1p7b.so`) and bundled Hexagon DSP skel libraries under `lib/pnpu/` |
| `python/` | `pandora_lfm3_1p7b` Python package |
| `wheels/` | Shared `pandora-runtime` and `pandora-openai` wheels |
| `SHA256SUMS` | File checksums for SDK verification |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

```python
from pandora_lfm3_1p7b import LanguageModel

with LanguageModel.from_pretrained(
    "models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu",
    context_length=8192,
) as model:
    result = model.generate(
        [{"role": "user", "content": "My name is Alice. What is the capital of France?"}],
        max_new_tokens=128,
        thinking=False,  # set True to enable thinking (read result.thinking)
        do_sample=True,
        temperature=0.1,
        top_k=50,
        repetition_penalty=1.1,
    )
    print(result.text, result.finish_reason)
```

Omitting sampling parameters defaults to greedy decoding. Recommended sampling profiles (from `models.json`):

| Mode | `do_sample` | `temperature` | `top_k` | `repetition_penalty` |
| --- | --- | --- | --- | --- |
| Default | `True` | `0.1` | `50` | `1.1` |

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime API](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Model setup](../docs/MODEL_SETUP.md)
