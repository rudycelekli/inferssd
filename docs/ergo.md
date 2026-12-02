<!-- SPDX-License-Identifier: Apache-2.0 -->
# Amazon Ergo

The Windows x64 and Apple Silicon packages include an `ergo` GGUF architecture backport in the InferSSD CPU runtime. Use `inferssd serve` or `inferssd cli` with a local Ergo GGUF or a Hub repository that publishes one. The launcher reads the GGUF architecture from the file header to select the packaged Ergo runtime. For weights that exceed the available budget, the launcher assigns the usual automatic SSD budget. [llama.cpp Ergo backport source](https://github.com/ggml-org/llama.cpp/pull/33485)

Amazon publishes the original model as 65 Hugging Face safetensors shards with MXFP4 routed experts and BF16 weights. Use the backported converter to create GGUF before launching those weights. The source tensor data totals about 626 GB. Plan for about 1.25 TB of space if the source and GGUF will share a disk, plus working space. Keep all converted GGUF shards together on a local SSD and pass the first shard as `-m`. [Amazon Ergo checkpoint](https://huggingface.co/Amazon-FMR/Ergo)

## Prepare the converter

From a llama.cpp checkout at `b12900` (`441d0459869d534e94919e61c2193b4b7e8ef4a4`), apply the [package patch](../scripts/llama-ssd-b12900.patch). Use a Python virtual environment for the converter dependencies. Replace the placeholder path with the local InferSSD checkout.

```sh
git apply --unidiff-zero /path/to/inferssd/scripts/llama-ssd-b12900.patch
python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
```

Use the path to a downloaded, complete Amazon Ergo snapshot and choose an output path on the target SSD. The converter retains MXFP4 for the routed experts, uses BF16 for eligible matrices, and keeps F32 where required. Conversion and inference have separate memory requirements. The converter can materialize entire tensors, including the 8 GiB source token embedding matrix.

```sh
python convert_hf_to_gguf.py /path/to/Ergo --outtype bf16 --split-max-size 16G --outfile /ssd/Ergo.gguf
inferssd serve -m /ssd/Ergo-00001-of-NNNNN.gguf --context 2048 --no-mmproj
```

Replace `NNNNN` with the shard count reported by the converter. A metadata-only plan for revision `5700ec7df58ec686f71aff5705e640c03aa530f9` produces 45 shards totaling about 622 GB. Full-size Ergo throughput depends on CPU throughput and the effective SSD read rate. The attention, shared and eight routed experts per token, and output projections together require tens of gigabytes of weights if absent from cache. Context, activation and weight memory have separate allocations. [Planned Ergo revision](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9)

For a short command-line check, set `INFERSSD_SSD_STATS=1` in the shell and run plain
completion. Look for `InferSSD SSD streaming (CPU)` and output from the four-token request.

```sh
inferssd llama completion -m /ssd/Ergo-00001-of-NNNNN.gguf -c 256 \
  -p "Once upon a time" -n 4 --temp 0 --ignore-eos --no-conversation
```

## Validate on Windows or macOS

The synthetic fixture covers four layers with local and global attention, a dense feed-forward block, shared experts, and MXFP4 routed experts. Generating and converting it requires no model download. Use the converter checkout from the previous section and the paths to the installed InferSSD launcher and its bundled `llama-ssd/llama-server` binary. Use the `.exe` binaries on Windows.

```sh
python /path/to/inferssd/tests/integration/fixtures/make-ergo-fixture.py ergo-hf-fixture
python convert_hf_to_gguf.py ergo-hf-fixture --outtype auto --outfile ergo-fixture.gguf
python /path/to/inferssd/tests/integration/llama-ssd-ergo.py /path/to/installed/llama-ssd/llama-server ergo-fixture.gguf ergo-evidence --inferssd /path/to/installed/bin/inferssd
```

The test compares greedy token IDs and reported token probabilities across resident CPU, forced SSD with a 2 MiB weight budget, and the installed launcher's automatic Ergo route. It checks native read telemetry and records the observed weight cap and peak weight allocation in `ergo-evidence/result.json`. The reference uses the patched server's resident path so that all three runs exercise the same Ergo model implementation. This fixture establishes the conversion and inference paths for the architecture. Full-checkpoint validation additionally requires an installed Ergo GGUF and storage large enough to hold it.
