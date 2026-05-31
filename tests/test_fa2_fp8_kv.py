"""
Validation test: FP8 KV-cache dequant read path for FlashAttention-2.

Tests the patched FA2 varlen paged attention with fp8 K/V vs bf16 K/V.
Verifies:
- Single-token decode (q_len=1)
- Multi-token queries (q_len=2,3) covering MTP verify shape
- Causal masking
- Paged block table
- Per-tensor k_scale / v_scale

Run with:
    python -m pytest tests/test_fa2_fp8_kv.py -v
"""

import math
import pytest
import torch

# Try importing the patched FA2 op
try:
    from vllm.vllm_flash_attn.flash_attn_interface import (
        FA2_AVAILABLE,
        flash_attn_varlen_func,
    )
    HAVE_FA2 = FA2_AVAILABLE
except ImportError:
    HAVE_FA2 = False

skip_no_fa2 = pytest.mark.skipif(not HAVE_FA2, reason="FA2 not available")

# head dims this FA2 build supports (Qwen3.6-27B uses 256); block_size=16
HEAD_DIMS = [128, 256]
PAGE_BLOCK_SIZE = 16
DTYPE = torch.bfloat16


def make_paged_kvcache(
    num_pages: int,
    num_kv_heads: int,
    head_dim: int,
    page_block_size: int = PAGE_BLOCK_SIZE,
    dtype: torch.dtype = DTYPE,
    device: str = "cuda",
) -> torch.Tensor:
    """Allocate a (num_pages, page_block_size, num_kv_heads, head_dim) cache."""
    return torch.randn(
        num_pages, page_block_size, num_kv_heads, head_dim,
        dtype=dtype, device=device,
    )


def quant_to_fp8(
    x: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Per-tensor quantize bf16 tensor to float8_e4m3fn; return (fp8, scale)."""
    # scale = max_abs / e4m3_max (448.0)
    e4m3_max = torch.finfo(torch.float8_e4m3fn).max  # 448.0
    scale = float(x.abs().max().item()) / e4m3_max
    if scale == 0.0:
        scale = 1.0
    x_fp8 = (x.float() / scale).clamp(-e4m3_max, e4m3_max).to(torch.float8_e4m3fn)
    return x_fp8, scale


def dequant_fp8(fp8: torch.Tensor, scale: float) -> torch.Tensor:
    return fp8.float() * scale


def run_varlen_paged(
    q: torch.Tensor,            # (total_q, num_heads, head_dim)
    key_cache: torch.Tensor,    # (num_pages, page_block_size, num_kv_heads, head_dim) bf16
    value_cache: torch.Tensor,  # same shape
    cu_seqlens_q: torch.Tensor, # (batch+1,) int32
    seqused_k: torch.Tensor,    # (batch,) int32
    block_table: torch.Tensor,  # (batch, max_num_blocks) int32
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Call flash_attn_varlen_func with paged kvcache (bf16 or fp8)."""
    head_dim = q.shape[-1]
    softmax_scale = 1.0 / math.sqrt(head_dim)

    is_fp8 = key_cache.dtype == torch.float8_e4m3fn

    if is_fp8:
        # Per-tensor scales as CUDA device tensors
        k_descale_t = torch.tensor(k_scale, dtype=torch.float32, device="cuda")
        v_descale_t = torch.tensor(v_scale, dtype=torch.float32, device="cuda")
    else:
        k_descale_t = None
        v_descale_t = None

    out = flash_attn_varlen_func(
        q=q,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seqused_k,
        block_table=block_table,
        causal=causal,
        softmax_scale=softmax_scale,
        fa_version=2,
        k_descale=k_descale_t,
        v_descale=v_descale_t,
        return_softmax_lse=False,
    )
    return out


def reference_attn(
    q: torch.Tensor,            # (batch, q_len, num_heads, head_dim)
    k: torch.Tensor,            # (batch, kv_len, num_kv_heads, head_dim) bf16
    v: torch.Tensor,            # same
    causal: bool,
) -> torch.Tensor:
    """Pure-torch masked SDPA reference."""
    B, Sq, H, D = q.shape
    _, Sk, Hk, _ = k.shape
    # Expand GQA
    k = k.repeat_interleave(H // Hk, dim=2)
    v = v.repeat_interleave(H // Hk, dim=2)
    # (B, H, Sq, D) @ (B, H, D, Sk) -> (B, H, Sq, Sk)
    q_t = q.transpose(1, 2).float()
    k_t = k.transpose(1, 2).float()
    v_t = v.transpose(1, 2).float()
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
    if causal:
        # Bottom-right causal mask
        q_pos = torch.arange(Sq, device=q.device).unsqueeze(1)    # (Sq, 1)
        k_pos = torch.arange(Sk, device=q.device).unsqueeze(0)    # (1, Sk)
        # query i can attend key j when j <= Sk - Sq + i  (bottom-right)
        mask = k_pos > (Sk - Sq + q_pos)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_t)           # (B, H, Sq, D)
    return out.transpose(1, 2).to(q.dtype)  # (B, Sq, H, D)


def build_test_tensors(
    batch_size: int,
    q_lens: list[int],          # per-seq query lengths
    kv_lens: list[int],         # per-seq kv (context) lengths
    num_heads: int,
    num_kv_heads: int,
    causal: bool,
    fp8: bool,
    head_dim: int = 128,
    seed: int = 42,
) -> dict:
    """Build all tensors for one test case."""
    torch.manual_seed(seed)
    device = "cuda"

    total_q = sum(q_lens)
    max_seqlen_q = max(q_lens)
    max_seqlen_k = max(kv_lens)

    # Queries (bf16 always)
    q = torch.randn(total_q, num_heads, head_dim, dtype=DTYPE, device=device)

    # Allocate a paged KV cache large enough for all sequences
    pages_needed = sum(
        math.ceil(kl / PAGE_BLOCK_SIZE) for kl in kv_lens
    )
    # Add some extra pages to test non-trivial block_table
    total_pages = pages_needed + 2

    kv_cache_bf16 = make_paged_kvcache(total_pages, num_kv_heads, head_dim)
    kv_cache_v_bf16 = make_paged_kvcache(total_pages, num_kv_heads, head_dim)

    # Build block_table (contiguous page assignment)
    max_blocks = math.ceil(max_seqlen_k / PAGE_BLOCK_SIZE)
    block_table = torch.zeros(
        batch_size, max_blocks, dtype=torch.int32, device=device,
    )
    page_ptr = 0
    for b, kl in enumerate(kv_lens):
        n_pages = math.ceil(kl / PAGE_BLOCK_SIZE)
        block_table[b, :n_pages] = torch.arange(
            page_ptr, page_ptr + n_pages, dtype=torch.int32,
        )
        page_ptr += n_pages

    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seqlens_q[1:] = torch.tensor(q_lens, dtype=torch.int32).cumsum(0)

    if fp8:
        # Quantize K and V caches to fp8
        k_fp8, k_scale = quant_to_fp8(kv_cache_bf16)
        v_fp8, v_scale = quant_to_fp8(kv_cache_v_bf16)
        # Dequantize back to bf16 for reference
        k_dequant = dequant_fp8(k_fp8, k_scale).to(DTYPE).reshape(
            kv_cache_bf16.shape
        )
        v_dequant = dequant_fp8(v_fp8, v_scale).to(DTYPE).reshape(
            kv_cache_v_bf16.shape
        )
        return dict(
            q=q, k_fp8=k_fp8, v_fp8=v_fp8,
            k_dequant=k_dequant, v_dequant=v_dequant,
            k_bf16=kv_cache_bf16, v_bf16=kv_cache_v_bf16,
            k_scale=k_scale, v_scale=v_scale,
            block_table=block_table, seqused_k=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            q_lens=q_lens, kv_lens=kv_lens, causal=causal,
        )
    else:
        return dict(
            q=q, k_bf16=kv_cache_bf16, v_bf16=kv_cache_v_bf16,
            block_table=block_table, seqused_k=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            q_lens=q_lens, kv_lens=kv_lens, causal=causal,
        )


@skip_no_fa2
@pytest.mark.parametrize("q_lens,kv_lens", [
    ([1], [16]),                     # single decode, single full page
    ([1], [32]),                     # single decode, two pages
    ([1, 1], [16, 32]),              # batch decode
    ([2], [32]),                     # MTP verify shape (q_len=2)
    ([3], [48]),                     # MTP verify q_len=3
    ([2, 1], [32, 16]),              # mixed batch
    ([1], [127]),                    # partial last page (seqlen not multiple of 16)
    ([2], [33]),                     # partial last page + multi-query
])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(16, 4), (8, 2)])
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_fp8_vs_dequant_exact(q_lens, kv_lens, causal, num_heads, num_kv_heads, head_dim):
    """
    FA2 fp8 path output should exactly match running FA2 on dequantized bf16 K/V.
    (Same fp8 bytes → same dequant → same bf16 → same attention result.)
    """
    batch_size = len(q_lens)
    tensors = build_test_tensors(
        batch_size, q_lens, kv_lens, num_heads, num_kv_heads, causal,
        fp8=True, head_dim=head_dim,
    )

    # Run fp8 path
    out_fp8 = run_varlen_paged(
        q=tensors["q"],
        key_cache=tensors["k_fp8"],
        value_cache=tensors["v_fp8"],
        cu_seqlens_q=tensors["cu_seqlens_q"],
        seqused_k=tensors["seqused_k"],
        block_table=tensors["block_table"],
        max_seqlen_q=tensors["max_seqlen_q"],
        max_seqlen_k=tensors["max_seqlen_k"],
        causal=causal,
        k_scale=tensors["k_scale"],
        v_scale=tensors["v_scale"],
    )

    # Run bf16 path on dequantized cache (should produce identical result)
    out_dequant = run_varlen_paged(
        q=tensors["q"],
        key_cache=tensors["k_dequant"],
        value_cache=tensors["v_dequant"],
        cu_seqlens_q=tensors["cu_seqlens_q"],
        seqused_k=tensors["seqused_k"],
        block_table=tensors["block_table"],
        max_seqlen_q=tensors["max_seqlen_q"],
        max_seqlen_k=tensors["max_seqlen_k"],
        causal=causal,
    )

    # FP8 path output should match dequant path exactly (same values in registers)
    assert out_fp8.shape == out_dequant.shape
    max_diff = (out_fp8.float() - out_dequant.float()).abs().max().item()
    assert max_diff < 1e-4, (
        f"FP8 vs dequant mismatch: max_diff={max_diff:.2e}, "
        f"q_lens={q_lens}, kv_lens={kv_lens}, causal={causal}"
    )


@skip_no_fa2
@pytest.mark.parametrize("q_lens,kv_lens", [
    ([1], [32]),
    ([2], [32]),
    ([1, 1], [32, 16]),
])
@pytest.mark.parametrize("causal", [True])
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_fp8_vs_bf16_numerical(q_lens, kv_lens, causal, head_dim):
    """
    FA2 fp8 output should be close (not exact) to bf16 reference.
    Quantization introduces bounded error; check max relative error is small.
    """
    num_heads, num_kv_heads = 16, 4
    batch_size = len(q_lens)
    tensors = build_test_tensors(
        batch_size, q_lens, kv_lens, num_heads, num_kv_heads, causal,
        fp8=True, head_dim=head_dim,
    )

    out_fp8 = run_varlen_paged(
        q=tensors["q"],
        key_cache=tensors["k_fp8"],
        value_cache=tensors["v_fp8"],
        cu_seqlens_q=tensors["cu_seqlens_q"],
        seqused_k=tensors["seqused_k"],
        block_table=tensors["block_table"],
        max_seqlen_q=tensors["max_seqlen_q"],
        max_seqlen_k=tensors["max_seqlen_k"],
        causal=causal,
        k_scale=tensors["k_scale"],
        v_scale=tensors["v_scale"],
    )

    out_bf16 = run_varlen_paged(
        q=tensors["q"],
        key_cache=tensors["k_bf16"],
        value_cache=tensors["v_bf16"],
        cu_seqlens_q=tensors["cu_seqlens_q"],
        seqused_k=tensors["seqused_k"],
        block_table=tensors["block_table"],
        max_seqlen_q=tensors["max_seqlen_q"],
        max_seqlen_k=tensors["max_seqlen_k"],
        causal=causal,
    )

    # Relative L2 (Frobenius) error is the meaningful measure of quantization quality.
    # Per-element max error is inherently large for e4m3 (3 mantissa bits → ~20% worst
    # element), but it averages out: relative L2 for storage-only fp8 KV is a few percent.
    # The exact-match test (test_fp8_vs_dequant_exact) is the real kernel-correctness gate;
    # this test just bounds the quantization noise vs the original bf16 cache.
    diff = out_fp8.float() - out_bf16.float()
    rel_l2 = diff.norm().item() / (out_bf16.float().norm().item() + 1e-6)
    assert rel_l2 < 0.06, (
        f"FP8 vs BF16 relative L2 too large: rel_l2={rel_l2:.4f}, "
        f"q_lens={q_lens}, kv_lens={kv_lens}"
    )


@skip_no_fa2
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_scale_sensitivity(head_dim):
    """Verify that the scale is correctly applied (not 1.0 always)."""
    q_lens, kv_lens = [1], [32]
    num_heads, num_kv_heads = 8, 2
    tensors = build_test_tensors(1, q_lens, kv_lens, num_heads, num_kv_heads, True,
                                 fp8=True, head_dim=head_dim)

    # Run with correct scale
    out_correct = run_varlen_paged(
        q=tensors["q"],
        key_cache=tensors["k_fp8"], value_cache=tensors["v_fp8"],
        cu_seqlens_q=tensors["cu_seqlens_q"], seqused_k=tensors["seqused_k"],
        block_table=tensors["block_table"],
        max_seqlen_q=tensors["max_seqlen_q"], max_seqlen_k=tensors["max_seqlen_k"],
        causal=True, k_scale=tensors["k_scale"], v_scale=tensors["v_scale"],
    )

    # Run with wrong scale (2x) — output should differ
    out_wrong = run_varlen_paged(
        q=tensors["q"],
        key_cache=tensors["k_fp8"], value_cache=tensors["v_fp8"],
        cu_seqlens_q=tensors["cu_seqlens_q"], seqused_k=tensors["seqused_k"],
        block_table=tensors["block_table"],
        max_seqlen_q=tensors["max_seqlen_q"], max_seqlen_k=tensors["max_seqlen_k"],
        causal=True, k_scale=tensors["k_scale"] * 2, v_scale=tensors["v_scale"] * 2,
    )

    diff = (out_correct.float() - out_wrong.float()).abs().max().item()
    assert diff > 1e-3, f"Scale sensitivity test failed: outputs too similar (diff={diff:.2e})"
