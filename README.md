# int-llm precision ladder

**TinyLlama-1.1B fits in two bytes per weight and matches the Q16.48 C reference on all 632 tested greedy choices across 32 prompts.** Mixed F11/F12 signed int16 weights reduce the weight file from 8.80 GB to 2.20 GB. Five prompts reached end of sequence early. [TinyLlama measurements](TINYLLAMA_RESULTS.md)

The direct SafeTensors-to-MGWI converter reproduced all 1,100,048,384 integer codes and every byte of the reference packed file. Activations and the KV cache still use Q16.48. The token comparison uses the original C model, while the byte comparison uses the rounded model stored at full width. [C reference](https://github.com/nmicic/int-llm) · [Converter results](TINYLLAMA_RESULTS.md#direct-safetensors-to-mgwi-conversion) · [Project article](https://huggingface.co/blog/nmicic/int-llm-precision-ladder)

**Nenad Micic, Belgium** · [LinkedIn](https://be.linkedin.com/in/nenadmicic) · [ORCID](https://orcid.org/0009-0005-6816-8621) · [Citation and BibTeX](citation.md) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25017363)

## What F12 means

`F12` means 12 fractional bits after deterministic fixed-point rounding. It
does **not** mean a 12-bit container. In the compact path each F11 or F12 code
occupies one little-endian signed 16-bit integer.

Only weights are narrowed:

- model weights: mixed F11/F12 signed-int16 codes;
- activations, KV cache, nonlinear functions, and other state: Q16.48;
- matrix accumulation: signed 128-bit intermediate;
- comparison oracle: the original Q16.48 integer runtime.

The rounded model is not numerically identical to the original oracle. The
exact claim is limited to the checked greedy decisions. Raw-logit identity is
claimed only between the rounded-wide and packed forms of the same candidate.

## Results at a glance

| Experiment | Result | Important boundary |
| --- | --- | --- |
| MicroGPT uniform F12 | 20/20 samples and 122/122 greedy decisions; packed and rounded-wide raw logits identical | Small screening model |
| TinyLlama mixed F11/F12 | 32 prompts, 632/632 evaluated greedy decisions | Short deterministic gate, not general quality parity |
| Direct TinyLlama conversion | 2,200,116,192-byte MGWI, byte-identical to the reference packed file | Pinned single-file TinyLlama checkpoint and plan |
| AMD packed vs rounded-wide | 23.209% lower generation time; 73.303% lower peak RSS | Same integer model, one AMD host |
| AMD packed vs FP32 runtime | FP32 was 3.168899x faster; packed used about 69.1% less peak RSS | Different runtime stacks; not arithmetic-only |

The compact TinyLlama file is 2,200,116,192 bytes, compared with
8,800,406,496 bytes for Q16.48 MGW and 2,200,119,864 bytes for the source
safetensors file. The representation removes the fourfold storage expansion
introduced by the conservative Q16.48 oracle.

See [`TINYLLAMA_RESULTS.md`](TINYLLAMA_RESULTS.md) for the full model result and
[`RESULTS.md`](RESULTS.md) for the small-model precision sweep.

## MCU transfer

The complete uniform-F12 MicroGPT workload was also run from flash on four
physical boards in five ISA configurations. Every packed lane reproduced the
same 20 samples, 122 inference steps, and canonical raw-logit hash as its
rounded-wide F12 control.

| Target | FPU | Linked-flash reduction | Full-run time reduction |
| --- | --- | ---: | ---: |
| Seeed XIAO RP2040, Cortex-M0+ | No | 45.29% | 17.335% |
| Raspberry Pi Pico 2, Cortex-M33 | Present, not used by the model path | 45.832% | 53.968% |
| Raspberry Pi Pico 2, Hazard3 RV32IMAC | No | 41.473% | 44.732% |
| Arduino MKR Zero, Cortex-M0+ | No | 63.343% | 0.027668% (parity) |
| ESP32-C6, RV32IMAC | No | 23.575% | 19.726353% |

These are within-target packed-versus-rounded-wide comparisons. They are not
floating-point comparisons, and the MKR Zero result shows that narrower
storage does not guarantee a speedup even without an FPU. Firmware sources,
generated models, and pinned PlatformIO profiles are under `spikes/mcu-*`;
the measurements are summarized in [`MCU_RESULTS.md`](MCU_RESULTS.md).

## GPU result: still parked

The GPU evidence remains negative or narrowly mixed:

- exact unpacked Q16.48 integer kernels were **2.44--3.68x slower** than native
  BF16/cuBLAS on substantial real TinyLlama matrix shapes;
- matched four-byte FP32 and INT32 Q16.16 CUDA-core controls remained at
  roughly **0.98--1.01x parity**, so integer arithmetic alone showed no useful
  advantage;
- storing identical synthetic integer codes as resident int16 instead of
  int32 reduced a rotated 12-GEMV sequence by **41.2--42.1%**, but this is a
  representation/bandwidth result, not a model, layer, token, or runtime win.

The CUDA report gives the matrix shapes, hardware and measured times for each implementation. [GPU results](GPU_RESULTS.md)

## Run the local validation

The full local check requires Make, a C compiler and Python 3 with NumPy. Run it from the repository root.

```sh
sh scripts/validate.sh local
```

It builds the native tools, runs the unit tests, checks the committed
MicroGPT model, validates the portable/native F12 host fixture, and runs the
host-side GPU arithmetic tests. It does not use SSH, flash hardware, download
TinyLlama, or rerun CUDA measurements.

For a quick check with standard Python 3, run `sh scripts/validate.sh quick`. A successful run prints `QUICK_VALIDATION=PASS`.

Useful individual commands:

```sh
make test
make inspect
make sweep
make sensitivity
make mixed
make llama-mgwi
python3 spikes/mcu-f12-microgpt/prepare.py
```

Generated small-model result tables are committed under `results/`. Large
TinyLlama weights are intentionally not stored in this repository.

## Direct TinyLlama conversion

The pinned direct converter is `tools/safetensors_to_mgwi.py`. The retained
gate can be rerun when the exact external inputs are available:

```sh
python3 spikes/safetensors-direct-mgwi/run_gate.py \
  --model-dir /path/to/TinyLlama-1.1B-Chat-v1.0 \
  --retained-mgwi /path/to/reference.mgwi \
  --rounded-mgw /path/to/rounded.mgw \
  --output-dir /path/to/new-result
```

The behavioral gate is in
`spikes/safetensors-direct-mgwi/run_correctness_gate.py`. Both runners pin the
expected sizes and SHA-256 identities and fail closed on a mismatch.

MGWI is currently a trusted-input experimental format. The loader and tools
are not offered as a hostile-file security boundary.

## Repository layout

- `src/` — MicroGPT and TinyLlama integer runtimes;
- `tools/` — precision sweeps, MGW rounding, MGWI packing, and direct
  safetensors conversion;
- `tests/` — self-contained numerical and format tests;
- `spikes/safetensors-direct-mgwi/` — retained full-conversion and correctness
  gates;
- `spikes/mcu-*` — compact MicroGPT firmware sources and build profiles;
- `spikes/gpu-*` — CUDA reference kernels and host arithmetic tests;
- `results/` — compact machine-readable small-model results;
- `scripts/validate.sh` — publication-tree acceptance command.

## Limits

- The TinyLlama claim covers short greedy regression gates, not arbitrary
  prompts, sampling, or chat-quality equivalence.
- The 23.209% time improvement compares packed and rounded-wide integer paths
  on one AMD host. It is not a comparison with FP32.
- The practical FP32 control was substantially faster than the current packed
  C runtime. The compact representation's strongest x86 result is memory and
  file size, not speed.
- The MCU results compare two integer representations of one tiny model. No
  MCU floating-point comparison is claimed.
- The CUDA results do not establish an integer inference advantage.
- The Q16.48 path remains the behavioral oracle; lower precision is a checked
  candidate, not a replacement truth source.

See [`PROVENANCE.md`](PROVENANCE.md) and [`VALIDATION.md`](VALIDATION.md) for
source identities and the exact validation boundary.

## Background

The original project published the C model and describes the arithmetic used for the wide reference. [MicroGPT model card](https://huggingface.co/nmicic/int-llm) · [Original int-llm article](https://huggingface.co/blog/nmicic/int-llm)

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

## License

Apache-2.0. See [LICENSE](LICENSE).
