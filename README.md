# vllm-fa2-fp8-kv

FP8 KV-cache for vLLM's **FlashAttention-2** backend on **Ampere** GPUs (RTX 3090 / SM 8.6).

Warning: Completely vibe coded! This paragraph is the only human generated
content in the repo. I put this together so I could quantize my KV cache
without loss of performance while using my older GPUs. It works well for my
specific use case of Qwen 3.6 27B with MTP spread across two RTX 3090 GPUs via
tensor parallelism. Perhaps this will be useful for someone else, though I make
no claims about its ability to work in other use cases, or its correctness in
this one for that matter...

## Purpose

vLLM only supports an FP8 KV cache through FlashAttention-3 (Hopper) or FlashInfer. On
Ampere, `--kv-cache-dtype fp8` is hard-gated off for FA2. These patches add a **storage-only
FP8 (e4m3) KV-cache read path** to the FA2 paged kernel so that, on a dual RTX 3090 box, you
can roughly **double usable KV-cache capacity** while keeping **FlashAttention-2**,
**MTP speculative decoding**, and **tensor parallelism**.

Ampere has no FP8 tensor cores, so this is *storage only*: K/V are kept as e4m3 in the paged
cache and **dequantized to bf16 in registers at load time** inside the kernel. The query stays
bf16 and the attention math (QK · softmax · PV) is unchanged.

## What's in here

```
patches/flash-attention-fp8-kv.patch       # the FA2 fork: kernel dequant path + build
patches/vllm-fp8-kv.patch                  # vLLM: backend gate, query stays bf16, descale plumbing
tests/test_fa2_fp8_kv.py                   # standalone kernel correctness
tests/compare_capture.py, server_probe.py  # server-level greedy capture / compare helpers
```

## Pins / toolchain

| Component | Pin |
|-----------|-----|
| vLLM (`github.com/vllm-project/vllm`) | `27fa5aa3b952a6108de127423397e50364a95fcb` (main) |
| flash-attention fork (`github.com/vllm-project/flash-attention`) | base `bce29425653ec0fbc579d329883030e832d15ada` |
| CUDA | 12.9 (`/usr/local/cuda-12.9`) |
| PyTorch | 2.11.0+cu128 · Python 3.12 · gcc 13 |

The patches were generated against those exact commits.

## Patch & build

```bash
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.6            # compile only for sm_86 (gets the software fp8 path)

# 1. Clone both repos at the pins
git clone https://github.com/vllm-project/vllm.git
git -C vllm checkout 27fa5aa3b952a6108de127423397e50364a95fcb
git clone https://github.com/vllm-project/flash-attention.git
git -C flash-attention checkout bce29425653ec0fbc579d329883030e832d15ada
git -C flash-attention submodule update --init csrc/cutlass

# 2. Apply the patches
git -C vllm            apply /path/to/patches/vllm-fp8-kv.patch
git -C flash-attention apply /path/to/patches/flash-attention-fp8-kv.patch

# 3. Python env + matching torch (vLLM is installed editable; only the FA2 ext is compiled)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip wheel ninja setuptools ccache
pip install -e ./vllm --no-build-isolation        # editable: vLLM .py edits need no recompile

# 4. Build ONLY the FA2 extension for head_dim {128,256} on sm_86 (~13 min cold, minutes incremental).
#    FA2_REDUCED_HEADDIMS keeps the build small; Qwen3.6-27B uses head_dim 256.
cmake ./flash-attention -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DVLLM_TARGET_DEVICE=cuda -DPython_EXECUTABLE=$(which python3.12) \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDA_ARCHS=8.6 \
  -DFA2_REDUCED_HEADDIMS=ON -DFA3_ENABLED=OFF \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -B fa2-build
cmake --build fa2-build -j16 --target _vllm_fa2_C

# 5. Install the built kernel into vLLM
cp fa2-build/_vllm_fa2_C.abi3.so vllm/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so
```

### Environment fixes (pre-existing, unrelated to FP8)
- `VLLM_USE_FLASHINFER_SAMPLER=0` — flashinfer 0.6.11's sampling kernel doesn't compile against
  CUDA 12.9's CUB (`BlockAdjacentDifference::FlagHeads` was removed). Uses the native Torch sampler.
- Ensure `torchvision` matches torch's CUDA build:
  `pip install --no-deps torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128`
  (transformers imports it transitively even with `--language-model-only`).

## Run

```bash
CUDA_VISIBLE_DEVICES=0,2 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
vllm serve Qwen/Qwen3.6-27B-FP8 --tensor-parallel-size 2 --max-model-len 131072 \
  --max-num-seqs 4 --gpu-memory-utilization 0.978 --reasoning-parser qwen3 \
  --host 127.0.0.1 --port 8008 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --language-model-only --enable-prefix-caching --kv-cache-dtype fp8
```

Verify the standalone kernel before serving:
`python -m pytest tests/test_fa2_fp8_kv.py -q`  (needs the built `.so` + a CUDA GPU).

## Technical overview

**Where the barrier was.** Two things blocked FP8 KV on FA2/Ampere: (1) vLLM's
`FlashAttentionBackend.supports_kv_cache_dtype()` only allowed fp8 for FA3 on Hopper, and (2)
the FA2 `varlen_fwd` paged kernel only accepted bf16/fp16 K/V — there was no FP8 read path.

**Kernel (the fork).** Paged KV always routes to the split-KV kernel
(`compute_attn_1rowblock_splitkv`). The patch adds a `Kv_fp8` template flag threaded through the
launch templates. When set, the K/V gmem→smem copies are replaced by a new device helper,
`copy_kv_fp8_dequant_paged` (`utils.h`): each thread loads the 1-byte `cutlass::float_e4m3_t`
elements it owns from the paged cache, converts them to `float` (software path on sm_86, since
the hardware `cvt.*.e4m3` needs sm_89+), multiplies by a per-tensor descale, and stores bf16
into the existing swizzled smem tile. Everything after the smem barrier — the Vt transpose, QK
GEMM, online softmax/mask, and PV GEMM — is **byte-for-byte the bf16 path**. Because dequant
happens strictly *before* scores are formed, varlen, causal masking, and multi-token-query
(MTP verify, `q_len > 1`) all inherit the existing-correct behavior for free. `Flash_fwd_params`
gains `k_descale_ptr` / `v_descale_ptr` / `kv_cache_fp8`; `mha_varlen_fwd` accepts two trailing
optional descale tensors. To keep compile time bounded, the `Kv_fp8=true` kernel is only
instantiated for bf16 + head_dim {128, 256} (the dims this deployment serves), sharded one
instantiation per file like the stock kernels, and built for sm_86 only.

**vLLM side.** The backend gate is opened for FA2 on SM 8.x. The FA2 wrapper forwards the
per-tensor `k_descale`/`v_descale` (stride-0 views of the fp32 scalar; the kernel reads element
`[0]`) to the op. Critically, `flash_attn_supports_quant_query_input()` is corrected to be
FA3-only — otherwise vLLM quantizes the *query* to fp8 (a Hopper feature) and the bf16 FA2
kernel rejects it; here the query stays bf16 and only K/V are dequantized.

## License

This repository (the patches, tests, and README) is licensed under the
**Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

The patches modify two upstream projects and, when applied, the patched files remain under
their upstream licenses:

- **vLLM** — Apache License 2.0
- **vLLM flash-attention fork** — BSD 3-Clause License

All original copyright and license notices in the upstream files are retained by the patches.
New source files added by the flash-attention patch are derivative works of that BSD 3-Clause
project and are offered under BSD 3-Clause to stay compatible. See [`NOTICE`](NOTICE) for details.
