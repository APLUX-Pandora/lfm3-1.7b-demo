# Model setup

## Device requirements

- Linux aarch64 (Ubuntu 22.04, 24.04, or 26.04) on a supported Qualcomm NPU device
- Aidlux LMS installed and activated (`sudo lms check` returns `true`)
- Required Qualcomm DSP firmware and FastRPC drivers
- Python 3.10–3.12 with `huggingface_hub>=1.0,<2`

## Targets

A single universal encrypted `.pnpu` model file works across all supported SoCs below (does not include QCS6490):

| SoC | `soc_id` | Target folder |
| --- | --- | --- |
| QCS8550 | `603` | `targets/pnpu` |
| QCS9075 (IQ9) | `676` | `targets/pnpu` |
| QCS8625 | `702` | `targets/pnpu` |
| QCS8275 (IQ8) | `675` | `targets/pnpu` |

Available `.pnpu` variants under `targets/pnpu/`:

| Variant | File | Size |
| --- | --- | --- |
| `Q4_K_M` (recommended) | `targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu` | ~1.03 GiB |
| `Q4_0` (faster, smaller) | `targets/pnpu/LFM3-1.7B-Q4_0.pnpu` | ~0.98 GiB |

## Download

From the Demo root (run `hf auth login` first if the repository is private):

```bash
hf download APLUX-Pandora/LFM3-1.7B --local-dir models --include "targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu"
```

Or download the faster, smaller `Q4_0` variant:

```bash
hf download APLUX-Pandora/LFM3-1.7B --local-dir models --include "targets/pnpu/LFM3-1.7B-Q4_0.pnpu"
```

## Folder layout

```text
models/
  targets/
    pnpu/
      LFM3-1.7B-Q4_K_M.pnpu   # recommended
      LFM3-1.7B-Q4_0.pnpu     # optional (faster, smaller)
```

## PNPU backend

- **Format & security**: The SDK accepts only encrypted `.pnpu` model packages verified against live Aidlux LMS authorization. Plaintext model files, tampered headers, or unencrypted downgraded packages are rejected with `InputError`.
- **Explicit path**: Pass the `.pnpu` file path directly to `LanguageModel.from_pretrained("models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu")` or `--model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu`.
- **Single-file portability**: One `.pnpu` file runs on QCS8550, QCS9075 (IQ9), QCS8625, and QCS8275 (IQ8).

## Troubleshooting

- **`AuthorizationError`**: Run `sudo lms check` and ensure the device license is active.
- **`InputError` on model load**: Confirm the downloaded file is an intact encrypted `.pnpu` package from `APLUX-Pandora/LFM3-1.7B` under `targets/pnpu/`.
- **`ModelPackageError` (file not found)**: Confirm the `--model-file` path exists relative to your current working directory.
