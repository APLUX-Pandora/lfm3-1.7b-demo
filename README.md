# LFM3-1.7B

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/LFM3-1.7B"><img src="https://img.shields.io/badge/Hugging%20Face-LFM3--1.7B-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: LFM3-1.7B"></a>
  <a href="https://github.com/APLUX-Pandora/lfm3-1.7b-demo"><img src="https://img.shields.io/badge/GitHub-LFM3--1.7B-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: LFM3-1.7B"></a>
</p>

On-device text generation and multi-turn conversation SDK for LFM3-1.7B running on Qualcomm NPU devices (PNPU backend), with streaming chat, optional thinking mode, tool calling, structured JSON output, reusable KV/recurrent caching, an OpenAI-compatible HTTP API, and a Web UI.

Based on [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B).

**Demo recording:** reserved for a post-release recording.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/lfm3-1.7b-demo.git
cd lfm3-1.7b-demo
```

### Prepare the device

Use a compatible Linux device (QCS8550, QCS9075, QCS8625, or QCS8275) with Aidlux LMS and the required drivers, DSP firmware, and BSP/FastRPC support. The SDK bundles its PNPU Hexagon DSP runtime libraries under `sdk/lib/pnpu/`.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

Download the encrypted `.pnpu` model file — a single model file works across all supported devices (see [Model setup](docs/MODEL_SETUP.md#targets)).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/LFM3-1.7B --local-dir models --include "targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu"
```

Available `.pnpu` variants under `targets/pnpu/` (see [Model setup](docs/MODEL_SETUP.md)):

| Variant | File | Size |
| --- | --- | --- |
| `Q4_K_M` (recommended) | `models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu` | ~1.03 GiB |
| `Q4_0` (faster, smaller) | `models/targets/pnpu/LFM3-1.7B-Q4_0.pnpu` | ~0.98 GiB |

## 3. Run the Web Demo

```bash
sh openai/start.sh --model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu
```

Open the printed `https://<device-ip>:7860/?token=…` address in your browser, accept the certificate warning once, and chat with LFM3-1.7B with optional thinking mode and sampling controls. Stop it with `Ctrl+C`.

## 4. Python Usage

In the same environment, from the Demo root:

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

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## 5. OpenAI API

Call LFM3-1.7B from any OpenAI client. Start the server on the device (the Web Demo in section 3 is the same server; if it is already running, skip this step):

```bash
sh openai/start.sh --model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu          # API + Web page
sh openai/start.sh --model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu --no-web # API only
```

In a second terminal on the device, from the Demo root:

```bash
source .venv/bin/activate
pip install -r openai/requirements.txt
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7860/v1", api_key="local")
reply = client.chat.completions.create(
    model="lfm3-1.7b",
    messages=[{"role": "user", "content": "My name is Alice. What is the capital of France?"}],
    max_tokens=128,
    reasoning_effort="none",  # default off; set "medium" to enable thinking (read message.reasoning_content)
    temperature=0.1,
    extra_body={"top_k": 50, "repetition_penalty": 1.1},
)
print(reply.choices[0].message.content)
```

More in the [OpenAI API guide](openai/README.md): tool calling, structured output, thinking mode, streaming, multi-turn conversations, curl, and calls from other machines.

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download, and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method, and parameter
- [Runtime API](sdk/RUNTIME_API.md): CPU affinity, PNPU performance mode, and NPU device selection
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python examples
- [OpenAI API guide](openai/README.md): OpenAI-compatible HTTP server, Web UI, and examples

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE), and [LICENSES](LICENSES/).
