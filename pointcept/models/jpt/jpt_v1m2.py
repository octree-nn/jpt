"""Accelerated Just Point Transformers (JPT).

Code in this file is fully written by Codex, using the jpt_v1m1 implementation
as a reference, and all rights reserved.

It runs about 2x faster than the reference implementation. All acceleration code
lives in this module; JPTV1m1 supplies native fallbacks.

"""

from pointcept.models.builder import MODELS
from .jpt_v1m1 import JPTV1m1 as _JPTReference
from .jpt_v1m1 import Grids, PatchEmbed, PatchDecode, offset2batch

__all__ = ["JPTV1m2"]

import torch
from torch import Tensor, nn

from pointcept.models.jpt.jpt_v1m1 import (
    Attention,
    AttentionBlock,
    CrossAttention,
    CrossAttentionBlock,
    RoPE,
)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _attn_rotate_kernel(
        X,
        C,
        S,
        Y,
        N,
        H: tl.constexpr,
        D: tl.constexpr,
        XN: tl.constexpr,
        XH: tl.constexpr,
        XD: tl.constexpr,
        CN: tl.constexpr,
        CD: tl.constexpr,
        SN: tl.constexpr,
        SD: tl.constexpr,
        INVERSE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = i < N * H * (D // 2)
        n = i // (H * (D // 2))
        h = i // (D // 2) % H
        d = i % (D // 2)
        a = tl.load(X + n * XN + h * XH + 2 * d * XD, mask, 0).to(tl.float32)
        b = tl.load(X + n * XN + h * XH + (2 * d + 1) * XD, mask, 0).to(tl.float32)
        c = tl.load(C + n * CN + d * CD, mask, 0).to(tl.float32)
        s = tl.load(S + n * SN + d * SD, mask, 0).to(tl.float32)
        if INVERSE:
            u = a * c + b * s
            v = b * c - a * s
        else:
            u = a * c - b * s
            v = a * s + b * c
        tl.store(Y + 2 * i, u, mask)
        tl.store(Y + 2 * i + 1, v, mask)

    @triton.jit
    def _attn_pack_kernel(
        Q,
        K,
        V,
        C,
        S,
        Y,
        N,
        H: tl.constexpr,
        D: tl.constexpr,
        QN: tl.constexpr,
        QH: tl.constexpr,
        QD: tl.constexpr,
        KN: tl.constexpr,
        KH: tl.constexpr,
        KD: tl.constexpr,
        VN: tl.constexpr,
        VH: tl.constexpr,
        VD: tl.constexpr,
        CN: tl.constexpr,
        CD: tl.constexpr,
        SN: tl.constexpr,
        SD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = i < N * H * (D // 2)
        n = i // (H * (D // 2))
        h = i // (D // 2) % H
        d = i % (D // 2)
        c = tl.load(C + n * CN + d * CD, mask, 0).to(tl.float32)
        s = tl.load(S + n * SN + d * SD, mask, 0).to(tl.float32)
        qa = tl.load(Q + n * QN + h * QH + 2 * d * QD, mask, 0).to(tl.float32)
        qb = tl.load(Q + n * QN + h * QH + (2 * d + 1) * QD, mask, 0).to(tl.float32)
        ka = tl.load(K + n * KN + h * KH + 2 * d * KD, mask, 0).to(tl.float32)
        kb = tl.load(K + n * KN + h * KH + (2 * d + 1) * KD, mask, 0).to(tl.float32)
        va = tl.load(V + n * VN + h * VH + 2 * d * VD, mask, 0)
        vb = tl.load(V + n * VN + h * VH + (2 * d + 1) * VD, mask, 0)
        base = n * 3 * H * D + h * D + 2 * d
        tl.store(Y + base, qa * c - qb * s, mask)
        tl.store(Y + base + 1, qa * s + qb * c, mask)
        tl.store(Y + base + H * D, ka * c - kb * s, mask)
        tl.store(Y + base + H * D + 1, ka * s + kb * c, mask)
        tl.store(Y + base + 2 * H * D, va, mask)
        tl.store(Y + base + 2 * H * D + 1, vb, mask)


def _attn_supported(x, c, s):
    return (
        triton is not None
        and x.is_cuda
        and x.ndim == 3
        and x.numel() > 0
        and x.shape[-1] % 2 == 0
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and c.shape == s.shape == (x.shape[0], 1, x.shape[-1] // 2)
        and c.dtype == s.dtype == torch.float32
        and c.device == s.device == x.device
        and not c.requires_grad
        and not s.requires_grad
    )


def _attn_rotate(x, c, s, inverse=False):
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    n, h, d = x.shape
    _attn_rotate_kernel[(triton.cdiv(n * h * (d // 2), 256),)](
        x,
        c,
        s,
        output,
        n,
        h,
        d,
        *x.stride(),
        c.stride(0),
        c.stride(2),
        s.stride(0),
        s.stride(2),
        inverse,
        256,
        enable_fp_fusion=False,
    )
    return output


def _attn_inverse_rotate(grad, c, s):
    if torch.is_grad_enabled():
        # Keep higher order derivatives available without affecting training's
        # ordinary first order backward kernel.
        pairs = grad.float().reshape(*grad.shape[:-1], -1, 2)
        a, b = pairs.unbind(-1)
        return torch.stack((a * c + b * s, b * c - a * s), -1).flatten(2).to(grad.dtype)
    return _attn_rotate(grad, c, s, inverse=True)


class _AttnRotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(c, s)
        return _attn_rotate(x, c, s)

    @staticmethod
    def backward(ctx, grad):
        c, s = ctx.saved_tensors
        return _attn_inverse_rotate(grad, c, s), None, None


class _AttnPack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, c, s):
        ctx.save_for_backward(c, s)
        n, h, d = q.shape
        out = torch.empty((n, 3, h, d), dtype=q.dtype, device=q.device)
        _attn_pack_kernel[(triton.cdiv(n * h * (d // 2), 256),)](
            q,
            k,
            v,
            c,
            s,
            out,
            n,
            h,
            d,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            c.stride(0),
            c.stride(2),
            s.stride(0),
            s.stride(2),
            256,
            enable_fp_fusion=False,
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        c, s = ctx.saved_tensors
        q, k, v = grad.unbind(1)
        return (
            _attn_inverse_rotate(q, c, s),
            _attn_inverse_rotate(k, c, s),
            v,
            None,
            None,
        )


def _attn_apply_rope(x: Tensor, cosa: Tensor, sina: Tensor) -> Tensor:
    """Rotate with the reference's FP32 intermediate and output dtype."""
    if _attn_supported(x, cosa, sina):
        return _AttnRotate.apply(x, cosa, sina)
    return RoPE.apply_rope(x, cosa, sina)


def _attn_pack_qkv_rope(q, k, v, cosa, sina):
    """Rotate q/k and pack q/k/v without FP32 intermediate tensor allocations."""
    if (
        _attn_supported(q, cosa, sina)
        and _attn_supported(k, cosa, sina)
        and k.shape == v.shape == q.shape
        and k.dtype == v.dtype == q.dtype
        and k.device == v.device == q.device
    ):
        return _AttnPack.apply(q, k, v, cosa, sina)
    return torch.stack(
        (RoPE.apply_rope(q, cosa, sina), RoPE.apply_rope(k, cosa, sina), v), 1
    )


def _attn_normalize_to_input_dtype(norm, x, fast_norm):
    if (
        fast_norm
        and x.is_cuda
        and triton is not None
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and type(norm) is nn.LayerNorm
        and not _attn_has_hooks(norm)
        and norm.weight is not None
        and norm.bias is not None
        and norm.weight.dtype == norm.bias.dtype == torch.float32
        and norm.weight.is_contiguous()
        and norm.bias.is_contiguous()
        and tuple(norm.normalized_shape) == (x.shape[-1],)
        and (torch.is_autocast_enabled("cuda") or x.dtype == norm.weight.dtype)
    ):
        return _attn_layer_norm(x, norm.weight, norm.bias, norm.eps, x.dtype)
    return norm(x).to(x.dtype)


if triton is not None:

    @triton.jit
    def _attn_norm_pack_fwd(
        X,
        WQ,
        BQ,
        WK,
        BK,
        C,
        S,
        Y,
        STATS,
        M,
        H: tl.constexpr,
        D: tl.constexpr,
        EPSQ: tl.constexpr,
        EPSK: tl.constexpr,
        CN: tl.constexpr,
        CD: tl.constexpr,
        SN: tl.constexpr,
        SD: tl.constexpr,
        BR: tl.constexpr,
        BD: tl.constexpr,
    ):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        d = tl.arange(0, BD)
        base = (r // H)[:, None] * (3 * H * D) + (r % H)[:, None] * D + d[None, :]
        mask = (r < M)[:, None] & (d < D)[None, :]
        q = tl.load(X + base, mask, 0).to(tl.float32)
        k = tl.load(X + base + H * D, mask, 0).to(tl.float32)
        mq = tl.sum(q, 1) / D
        mk = tl.sum(k, 1) / D
        bq = tl.where(d[None, :] < D, q - mq[:, None], 0.0)
        bk = tl.where(d[None, :] < D, k - mk[:, None], 0.0)
        rq = tl.rsqrt(tl.sum(bq * bq, 1) / D + EPSQ)
        rk = tl.rsqrt(tl.sum(bk * bk, 1) / D + EPSK)
        wq = tl.load(WQ + d, d < D, 0).to(tl.float32)
        wk = tl.load(WK + d, d < D, 0).to(tl.float32)
        biasq = tl.load(BQ + d, d < D, 0).to(tl.float32)
        biask = tl.load(BK + d, d < D, 0).to(tl.float32)
        q = (
            (bq * rq[:, None] * wq[None, :] + biasq[None, :])
            .to(X.dtype.element_ty)
            .to(tl.float32)
        )
        k = (
            (bk * rk[:, None] * wk[None, :] + biask[None, :])
            .to(X.dtype.element_ty)
            .to(tl.float32)
        )
        cos = tl.load(C + (r // H)[:, None] * CN + (d // 2)[None, :] * CD, mask, 0)
        sin = tl.load(S + (r // H)[:, None] * SN + (d // 2)[None, :] * SD, mask, 0)
        partner = tl.broadcast_to((d ^ 1)[None, :], (BR, BD))
        sign = tl.where(d % 2 == 0, -1.0, 1.0)
        qout = q * cos + tl.gather(q, partner, 1) * sin * sign[None, :]
        kout = k * cos + tl.gather(k, partner, 1) * sin * sign[None, :]
        tl.store(Y + base, qout, mask)
        tl.store(Y + base + H * D, kout, mask)
        tl.store(Y + base + 2 * H * D, tl.load(X + base + 2 * H * D, mask, 0), mask)
        tl.store(STATS + r * 4, mq, r < M)
        tl.store(STATS + r * 4 + 1, rq, r < M)
        tl.store(STATS + r * 4 + 2, mk, r < M)
        tl.store(STATS + r * 4 + 3, rk, r < M)

    @triton.jit
    def _attn_norm_pack_bwd(
        X,
        WQ,
        WK,
        C,
        S,
        STATS,
        G,
        DX,
        PARTIAL,
        M,
        H: tl.constexpr,
        D: tl.constexpr,
        CN: tl.constexpr,
        CD: tl.constexpr,
        SN: tl.constexpr,
        SD: tl.constexpr,
        BR: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid * BR + tl.arange(0, BR)
        d = tl.arange(0, BD)
        base = (r // H)[:, None] * (3 * H * D) + (r % H)[:, None] * D + d[None, :]
        mask = (r < M)[:, None] & (d < D)[None, :]
        gq = tl.load(G + base, mask, 0).to(tl.float32)
        gk = tl.load(G + base + H * D, mask, 0).to(tl.float32)
        cos = tl.load(C + (r // H)[:, None] * CN + (d // 2)[None, :] * CD, mask, 0)
        sin = tl.load(S + (r // H)[:, None] * SN + (d // 2)[None, :] * SD, mask, 0)
        partner = tl.broadcast_to((d ^ 1)[None, :], (BR, BD))
        sign = tl.where(d % 2 == 0, 1.0, -1.0)
        gq = (
            (gq * cos + tl.gather(gq, partner, 1) * sin * sign[None, :])
            .to(X.dtype.element_ty)
            .to(tl.float32)
        )
        gk = (
            (gk * cos + tl.gather(gk, partner, 1) * sin * sign[None, :])
            .to(X.dtype.element_ty)
            .to(tl.float32)
        )
        q = tl.load(X + base, mask, 0).to(tl.float32)
        k = tl.load(X + base + H * D, mask, 0).to(tl.float32)
        mq = tl.load(STATS + r * 4, r < M, 0)
        rq = tl.load(STATS + r * 4 + 1, r < M, 0)
        mk = tl.load(STATS + r * 4 + 2, r < M, 0)
        rk = tl.load(STATS + r * 4 + 3, r < M, 0)
        qhat = (q - mq[:, None]) * rq[:, None]
        khat = (k - mk[:, None]) * rk[:, None]
        wq = tl.load(WQ + d, d < D, 0).to(tl.float32)
        wk = tl.load(WK + d, d < D, 0).to(tl.float32)
        vq, vk = gq * wq[None, :], gk * wk[None, :]
        dq = (
            vq - tl.sum(vq, 1)[:, None] / D - qhat * (tl.sum(vq * qhat, 1)[:, None] / D)
        ) * rq[:, None]
        dk = (
            vk - tl.sum(vk, 1)[:, None] / D - khat * (tl.sum(vk * khat, 1)[:, None] / D)
        ) * rk[:, None]
        tl.store(DX + base, dq, mask)
        tl.store(DX + base + H * D, dk, mask)
        tl.store(DX + base + 2 * H * D, tl.load(G + base + 2 * H * D, mask, 0), mask)
        tl.store(
            PARTIAL + pid * 4 * D + d, tl.sum(tl.where(mask, gq * qhat, 0.0), 0), d < D
        )
        tl.store(
            PARTIAL + pid * 4 * D + D + d, tl.sum(tl.where(mask, gq, 0.0), 0), d < D
        )
        tl.store(
            PARTIAL + pid * 4 * D + 2 * D + d,
            tl.sum(tl.where(mask, gk * khat, 0.0), 0),
            d < D,
        )
        tl.store(
            PARTIAL + pid * 4 * D + 3 * D + d, tl.sum(tl.where(mask, gk, 0.0), 0), d < D
        )


def _attn_can_norm_pack(qkv, qnorm, knorm, c, s):
    return (
        qkv.is_contiguous()
        and _attn_supported(qkv[:, 0], c, s)
        and all(
            type(norm) is nn.LayerNorm
            and not _attn_has_hooks(norm)
            and norm.weight is not None
            and norm.bias is not None
            and norm.weight.dtype == norm.bias.dtype == torch.float32
            and norm.weight.is_contiguous()
            and norm.bias.is_contiguous()
            and tuple(norm.normalized_shape) == (qkv.shape[-1],)
            for norm in (qnorm, knorm)
        )
        and (torch.is_autocast_enabled("cuda") or qkv.dtype == torch.float32)
    )


def _attn_norm_pack_qkv_rope(qkv, qnorm, knorm, c, s):
    if _attn_can_norm_pack(qkv, qnorm, knorm, c, s):
        return _AttnNormPack.apply(
            qkv,
            qnorm.weight,
            qnorm.bias,
            knorm.weight,
            knorm.bias,
            c,
            s,
            qnorm.eps,
            knorm.eps,
        )
    q, k, v = qkv.unbind(1)
    return _attn_pack_qkv_rope(qnorm(q).to(q.dtype), knorm(k).to(k.dtype), v, c, s)


class _AttnNormPack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, bq, wk, bk, c, s, epsq, epsk):
        n, _, h, d = x.shape
        y = torch.empty_like(x)
        stats = torch.empty((n * h, 4), device=x.device, dtype=torch.float32)
        _attn_norm_pack_fwd[(triton.cdiv(n * h, 16),)](
            x,
            wq,
            bq,
            wk,
            bk,
            c,
            s,
            y,
            stats,
            n * h,
            h,
            d,
            epsq,
            epsk,
            c.stride(0),
            c.stride(2),
            s.stride(0),
            s.stride(2),
            16,
            triton.next_power_of_2(d),
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, wq, bq, wk, bk, c, s, stats)
        ctx.epsq, ctx.epsk = epsq, epsk
        return y

    @staticmethod
    def backward(ctx, grad):
        x, wq, bq, wk, bk, c, s, stats = ctx.saved_tensors
        if torch.is_grad_enabled():
            with torch.enable_grad(), torch.autocast(x.device.type, enabled=False):
                q, k, v = x.unbind(1)
                q = torch.nn.functional.layer_norm(
                    q.float(), (x.shape[-1],), wq, bq, ctx.epsq
                ).to(x.dtype)
                k = torch.nn.functional.layer_norm(
                    k.float(), (x.shape[-1],), wk, bk, ctx.epsk
                ).to(x.dtype)
                output = torch.stack(
                    (RoPE.apply_rope(q, c, s), RoPE.apply_rope(k, c, s), v), 1
                )
                inputs = (x, wq, bq, wk, bk)
                values = iter(
                    torch.autograd.grad(
                        output,
                        [t for t in inputs if t.requires_grad],
                        grad,
                        create_graph=True,
                        allow_unused=True,
                    )
                )
                result = tuple(
                    next(values) if t.requires_grad else None for t in inputs
                )
                return *result, None, None, None, None
        grad = grad.contiguous()
        n, _, h, d = x.shape
        parts = triton.cdiv(n * h, 32)
        partial = torch.empty((parts, 4, d), dtype=torch.float32, device=x.device)
        dx = torch.empty_like(x)
        _attn_norm_pack_bwd[(parts,)](
            x,
            wq,
            wk,
            c,
            s,
            stats,
            grad,
            dx,
            partial,
            n * h,
            h,
            d,
            c.stride(0),
            c.stride(2),
            s.stride(0),
            s.stride(2),
            32,
            triton.next_power_of_2(d),
            num_warps=4,
            enable_fp_fusion=False,
        )
        dwq, dbq, dwk, dbk = partial.sum(0).unbind(0)
        return dx, dwq, dbq, dwk, dbk, None, None, None, None


class _AttnAttention(Attention):
    def forward(self, x, cosa, sina, cu_seqlens, max_seqlen):
        import flash_attn

        n, c = x.shape
        qkv = self.qkv(x).view(n, 3, self.num_heads, self.h_dim)
        if getattr(self, "fast_norm", False) and _attn_can_norm_pack(
            qkv, self.q_norm, self.k_norm, cosa, sina
        ):
            qkv = _attn_norm_pack_qkv_rope(qkv, self.q_norm, self.k_norm, cosa, sina)
        else:
            q, k, v = qkv.unbind(1)
            q = _attn_normalize_to_input_dtype(
                self.q_norm, q, getattr(self, "fast_norm", False)
            )
            k = _attn_normalize_to_input_dtype(
                self.k_norm, k, getattr(self, "fast_norm", False)
            )
            qkv = _attn_pack_qkv_rope(q, k, v, cosa, sina)
        original_dtype = qkv.dtype
        if original_dtype not in (torch.float16, torch.bfloat16):
            qkv = qkv.half()
        out = flash_attn.flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen)
        return self.proj(out.reshape(-1, c).to(original_dtype))


class _AttnCrossAttention(CrossAttention):
    def forward(
        self,
        x,
        context,
        cu_seqlens_q,
        max_seqlen_q,
        cu_seqlens_k,
        max_seqlen_k,
        cosa_q=None,
        sina_q=None,
        cosa_k=None,
        sina_k=None,
    ):
        import flash_attn

        q = self.q(x).view(-1, self.num_heads, self.h_dim)
        k, v = self.kv(context).view(-1, 2, self.num_heads, self.h_dim).unbind(1)
        q = _attn_normalize_to_input_dtype(
            self.q_norm, q, getattr(self, "fast_norm", False)
        )
        k = _attn_normalize_to_input_dtype(
            self.k_norm, k, getattr(self, "fast_norm", False)
        )
        if all(a is not None for a in (cosa_q, sina_q, cosa_k, sina_k)):
            q = _attn_apply_rope(q, cosa_q, sina_q)
            k = _attn_apply_rope(k, cosa_k, sina_k)
        original_dtype = q.dtype
        if original_dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.half(), k.half(), v.half()
        out = flash_attn.flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
        )
        return self.proj(
            out.reshape(-1, self.num_heads * self.h_dim).to(original_dtype)
        )


class _AttnOuterNorm(nn.LayerNorm):
    def forward(self, x):
        if (
            triton is not None
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.weight is not None
            and self.bias is not None
            and self.weight.dtype == self.bias.dtype == torch.float32
            and self.weight.is_contiguous()
            and self.bias.is_contiguous()
            and torch.is_autocast_enabled("cuda")
            and not _attn_has_hooks(self)
        ):
            return _attn_layer_norm(
                x, self.weight, self.bias, self.eps, torch.get_autocast_dtype("cuda")
            )
        return super().forward(x)


def _attn_has_hooks(module):
    global_hooks = torch.nn.modules.module
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or global_hooks._global_forward_hooks
        or global_hooks._global_forward_pre_hooks
        or global_hooks._global_backward_hooks
        or global_hooks._global_backward_pre_hooks
    )


def _attn_layer_norm(x, weight, bias, eps, dtype):
    return _AttnLayerNorm.apply(x, weight, bias, eps, dtype)


class _AttnLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, dtype):
        from flash_attn.ops.triton.layer_norm import _layer_norm_fwd

        flat = x.reshape(-1, x.shape[-1])
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        y, _, mean, rstd, _, _, _, _ = _layer_norm_fwd(
            flat, weight, bias, eps, out_dtype=dtype
        )
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.eps, ctx.dtype = eps, dtype
        return y.reshape(x.shape)

    @staticmethod
    def backward(ctx, grad):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Recompute the differentiable native expression for higher order
            # derivatives instead of silently dropping the graph in Triton.
            with torch.enable_grad(), torch.autocast(x.device.type, enabled=False):
                dtype = torch.float32 if weight.dtype == torch.float32 else x.dtype
                output = torch.nn.functional.layer_norm(
                    x.to(dtype), (x.shape[-1],), weight, bias, ctx.eps
                ).to(ctx.dtype)
                inputs = (x, weight, bias)
                required = [t for t in inputs if t.requires_grad]
                values = iter(
                    torch.autograd.grad(
                        output, required, grad, create_graph=True, allow_unused=True
                    )
                )
                grads = tuple(next(values) if t.requires_grad else None for t in inputs)
            return *grads, None, None
        from flash_attn.ops.triton.layer_norm import _layer_norm_bwd

        flat = x.reshape(-1, x.shape[-1])
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        grad = grad.reshape(-1, x.shape[-1])
        dx, dw, db, _, _, _, _, _ = _layer_norm_bwd(
            grad, flat, weight, bias, ctx.eps, mean, rstd
        )
        return dx.reshape(x.shape), dw, db, None, None


def _optimize_attention(module: nn.Module, fast_norm: bool | str = "all") -> nn.Module:
    """Enable fused RoPE in place, preserving modules, parameters and RNG use.

    ``fast_norm=True`` fuses FP32-accumulating q/k LayerNorm with RoPE and
    packing. Its reduction order changes rounding. Default ``fast_norm="all"``
    additionally accelerates known
    block LayerNorms immediately feeding autocast Linear projections. It emits
    the dtype that those projections consume, and retains FP32 statistics and
    affine computation. Point embedding/decoding normalizers are untouched.
    Native LayerNorm epsilon and affine weights remain. Higher-order backward
    recomputes differentiable native expressions. Hooked, CPU, FP64 and
    unsupported module configurations use native normalization.
    """
    if fast_norm not in (False, True, "qk", "all"):
        raise ValueError("fast_norm must be False, True, 'qk', or 'all'")
    for child in module.modules():
        if type(child) is Attention:
            child.__class__ = _AttnAttention
        elif type(child) is CrossAttention:
            child.__class__ = _AttnCrossAttention
        if isinstance(child, (_AttnAttention, _AttnCrossAttention)):
            child.fast_norm = bool(fast_norm)
        if type(child) in (
            AttentionBlock,
            CrossAttentionBlock,
            _ResidualAttentionBlock,
        ):
            names = (
                ("norm1", "norm2")
                if type(child) in (AttentionBlock, _ResidualAttentionBlock)
                else ("norm1", "norm2", "norm3")
            )
            for name in names:
                norm = getattr(child, name)
                if (
                    type(norm) not in (nn.LayerNorm, _AttnOuterNorm)
                    or norm.weight is None
                    or norm.bias is None
                ):
                    continue
                if fast_norm == "all":
                    norm.__class__ = _AttnOuterNorm
                elif type(norm) is _AttnOuterNorm:
                    norm.__class__ = nn.LayerNorm
    return module


import torch
from torch import Tensor, nn

_GridReference = Grids

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _grid_spread(value):
        value = value.to(tl.int64) & 65535
        value = (value | (value << 32)) & 0x001F00000000FFFF
        value = (value | (value << 16)) & 0x001F0000FF0000FF
        value = (value | (value << 8)) & 0x100F00F00F00F00F
        value = (value | (value << 4)) & 0x10C30C30C30C30C3
        return (value | (value << 2)) & 0x1249249249249249

    @triton.jit
    def _grid_compact(value):
        value = value & 0x1249249249249249
        value = (value ^ (value >> 2)) & 0x10C30C30C30C30C3
        value = (value ^ (value >> 4)) & 0x100F00F00F00F00F
        value = (value ^ (value >> 8)) & 0x001F0000FF0000FF
        value = (value ^ (value >> 16)) & 0x001F00000000FFFF
        return (value ^ (value >> 32)) & 65535

    @triton.jit
    def _grid_encode_kernel(
        grid, key, N, S0: tl.constexpr, S1: tl.constexpr, BLOCK: tl.constexpr
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(grid + idx * S0, idx < N, other=0)
        y = tl.load(grid + idx * S0 + S1, idx < N, other=0)
        z = tl.load(grid + idx * S0 + 2 * S1, idx < N, other=0)
        b = tl.load(grid + idx * S0 + 3 * S1, idx < N, other=0).to(tl.int64)
        value = (
            (_grid_spread(x) << 2)
            | (_grid_spread(y) << 1)
            | _grid_spread(z)
            | (b << 48)
        )
        tl.store(key + idx, value, idx < N)

    @triton.jit
    def _grid_parent_kernel(
        key, parent, offset, N, BITS: tl.constexpr, BLOCK: tl.constexpr
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(key + idx, idx < N, other=0)
        result = ((value & 0xFFFFFFFFFFFF) >> (3 * BITS)) | (value & (-1 << 48))
        if BITS == 1:
            slot = value & 7
        else:
            mask: tl.constexpr = (1 << BITS) - 1
            slot = (
                ((_grid_compact(value >> 2) & mask) << (2 * BITS))
                | ((_grid_compact(value >> 1) & mask) << BITS)
                | (_grid_compact(value) & mask)
            )
        tl.store(parent + idx, result, idx < N)
        tl.store(offset + idx, slot, idx < N)

    @triton.jit
    def _grid_decode_kernel(key, x, y, z, b, N, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(key + idx, idx < N, other=0)
        spatial = value & 0xFFFFFFFFFFFF
        tl.store(x + idx, _grid_compact(spatial >> 2), idx < N)
        tl.store(y + idx, _grid_compact(spatial >> 1), idx < N)
        tl.store(z + idx, _grid_compact(spatial), idx < N)
        tl.store(b + idx, value >> 48, idx < N)


class _FastGrids(_GridReference):
    """Use the ordering of Morton keys for binary grid hierarchies."""

    def build(self, grid: Tensor):
        if grid.ndim != 2 or grid.shape[1] != 4:
            raise ValueError("grid must have shape [num_points, 4] (x, y, z, batch)")
        if not grid.is_cuda or triton is None or grid.shape[0] == 0:
            return super().build(grid)
        key = torch.empty(grid.shape[0], dtype=torch.int64, device=grid.device)
        _grid_encode_kernel[(triton.cdiv(len(key), 256),)](
            grid, key, len(key), *grid.stride(), 256
        )
        key, inverse, counts = torch.unique(
            key, sorted=True, return_inverse=True, return_counts=True
        )
        self.grids = {1: key}
        self.maps = {(0, 1): (key, inverse, counts, None)}
        return inverse, counts

    def xyzb(self, size: int):
        if size not in self.grids:
            raise KeyError(f"grid size {size} has not been built")
        key = self.grids[size]
        if not key.is_cuda or triton is None or key.numel() == 0:
            return super().xyzb(size)
        output = tuple(torch.empty_like(key) for _ in range(4))
        _grid_decode_kernel[(triton.cdiv(len(key), 256),)](key, *output, len(key), 256)
        return output

    def downsample(self, size_in: int, size_out: int):
        if size_in not in self.grids:
            raise KeyError(f"input grid size {size_in} has not been built")
        if size_in <= 0 or size_out <= size_in or size_out % size_in != 0:
            raise ValueError("size_out must be a larger integer multiple of size_in")

        relation = (size_in, size_out)
        if relation in self.maps:
            return self.maps[relation]
        ratio = size_out // size_in
        if ratio & (ratio - 1) or ratio > 65536:
            return super().downsample(size_in, size_out)

        fine_key = self.grids[size_in]
        bits = ratio.bit_length() - 1
        if fine_key.is_cuda and triton is not None and fine_key.numel() != 0:
            parent_key, offset = torch.empty_like(fine_key), torch.empty_like(fine_key)
            _grid_parent_kernel[(triton.cdiv(len(fine_key), 256),)](
                fine_key, parent_key, offset, len(fine_key), bits, 256
            )
        else:
            parent_key = ((fine_key & ((1 << 48) - 1)) >> (3 * bits)) | (
                fine_key & (-1 << 48)
            )
            # OCNN's low Morton bits are z, y, x; patch slots are xyz-major.
            if bits == 1:
                offset = fine_key & 7
            else:
                offset = torch.zeros_like(fine_key)
                for bit in range(bits):
                    offset |= ((fine_key >> (3 * bit + 2)) & 1) << (2 * bits + bit)
                    offset |= ((fine_key >> (3 * bit + 1)) & 1) << (bits + bit)
                    offset |= ((fine_key >> (3 * bit)) & 1) << bit
        # Removing low spatial bits preserves global order, including batches.
        key, inverse, counts = torch.unique_consecutive(
            parent_key, return_inverse=True, return_counts=True
        )
        self.grids[size_out] = key
        mapping = key, inverse, counts, offset
        self.maps[relation] = mapping
        return mapping


_PatchReferenceEmbed = PatchEmbed
_PatchReferenceDecode = PatchDecode

if triton is not None:

    @triton.jit
    def _patch_indexed_mm_kernel(
        X,
        W,
        Idx,
        Inv,
        Out,
        M,
        K: tl.constexpr,
        N: tl.constexpr,
        WS0: tl.constexpr,
        WS1: tl.constexpr,
        X_PARENT: tl.constexpr,
        O_PARENT: tl.constexpr,
        ADD: tl.constexpr,
        BM: tl.constexpr = 32,
        BN: tl.constexpr = 64,
        BK: tl.constexpr = 32,
    ):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        fine = tl.load(Idx + rows, rows < M, other=0)
        parent = tl.load(Inv + fine, rows < M, other=0)
        xr = parent if X_PARENT else fine
        dest = parent if O_PARENT else fine
        kk = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for start in range(tl.cdiv(K, BK)):
            ki = start * BK + kk
            a = tl.load(
                X + xr[:, None] * K + ki[None, :],
                (rows[:, None] < M) & (ki[None, :] < K),
                other=0,
            )
            b = tl.load(
                W + ki[:, None] * WS0 + cols[None, :] * WS1,
                (ki[:, None] < K) & (cols[None, :] < N),
                other=0,
            )
            acc = tl.dot(a, b, acc)
        ptr = Out + dest[:, None] * N + cols[None, :]
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        if ADD:
            acc += tl.load(ptr, mask, other=0)
        tl.store(ptr, acc, mask)


def _patch_indexed_mm(x, weight, idx, inverse, out, x_parent, out_parent, add):
    if idx.numel() == 0:
        return
    if min(weight.shape) >= 384:
        bm, bn, bk = 64, 128, 64
    elif min(weight.shape) >= 256 and x_parent and not out_parent:
        bm, bn, bk = 128, 64, 32
    else:
        bm, bn, bk = 32, 64, 32
    _patch_indexed_mm_kernel[
        (triton.cdiv(idx.numel(), bm), triton.cdiv(weight.shape[1], bn))
    ](
        x,
        weight,
        idx,
        inverse,
        out,
        idx.numel(),
        weight.shape[0],
        weight.shape[1],
        *weight.stride(),
        x_parent,
        out_parent,
        add,
        BM=bm,
        BN=bn,
        BK=bk,
    )


def _patch_slot_indices(grids, relation, offset, slots):
    cache = getattr(grids, "_patch_slot_indices", None)
    if cache is None:
        cache = grids._patch_slot_indices = {}
    if relation not in cache or cache[relation][0] is not offset:
        order = torch.argsort(offset, stable=True)
        counts = torch.bincount(offset, minlength=slots).tolist()
        cache[relation] = (offset, order.split(counts))
    return cache[relation][1]


def _patch_projection_has_hooks(proj):
    global_hooks = torch.nn.modules.module
    return bool(
        type(proj) is not nn.Linear
        or any(
            getattr(global_hooks, name, None)
            for name in (
                "_global_forward_hooks",
                "_global_forward_pre_hooks",
                "_global_backward_hooks",
                "_global_backward_pre_hooks",
            )
        )
        or proj._forward_hooks
        or proj._forward_pre_hooks
        or proj._backward_hooks
        or proj._backward_pre_hooks
    )


def _patch_cast(x, weight, bias):
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        return (
            x.to(dtype).contiguous(),
            weight.to(dtype),
            None if bias is None else bias.to(dtype),
        )
    return x.contiguous(), weight, bias


def _patch_accum_mm(a, b):
    if a.is_cuda and a.dtype in (torch.float16, torch.bfloat16):
        if torch.is_grad_enabled():
            return torch.mm(a.float(), b.float())
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b)


def _patch_can_fuse(x):
    return (
        triton is not None
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (
            x.dtype in (torch.float16, torch.bfloat16)
            or torch.is_autocast_enabled(x.device.type)
        )
    )


class _PatchOccupiedEmbed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, inverse, indices, count, fused, lookup):
        original_x, original_weight = x, weight
        x, weight, bias = _patch_cast(x, weight, bias)
        ctx.save_for_backward(x, weight, inverse, original_x, original_weight)
        ctx.indices = indices
        ctx.has_bias = bias is not None
        ctx.fused = (
            fused
            and triton is not None
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
        )
        channels = x.shape[1]
        accum_dtype = (
            torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        )
        if ctx.fused and lookup is not None:
            with torch.autocast(x.device.type, enabled=False):
                return _patch_occupied_project(
                    x, weight, inverse, indices, lookup, bias
                )
        out = torch.zeros((count, weight.shape[0]), dtype=accum_dtype, device=x.device)
        with torch.autocast(x.device.type, enabled=False):
            for slot, idx in enumerate(indices):
                ws = weight[:, slot * channels : (slot + 1) * channels].t()
                if ctx.fused:
                    _patch_indexed_mm(x, ws, idx, inverse, out, False, True, True)
                else:
                    part = _patch_accum_mm(x[idx], ws)
                    out.index_add_(0, inverse[idx], part)
            if bias is not None:
                out.add_(bias)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        x, weight, inverse, original_x, original_weight = ctx.saved_tensors
        higher_order = torch.is_grad_enabled()
        if higher_order:
            x = original_x.to(x.dtype).contiguous()
            weight = original_weight.to(weight.dtype)
        channels = x.shape[1]
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        indexed_dw = (
            not higher_order
            and triton is not None
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and x.shape[0] >= 4096
            and not torch.are_deterministic_algorithms_enabled()
        )
        dw = (
            (
                torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
                if indexed_dw
                else torch.empty_like(weight)
            )
            if ctx.needs_input_grad[1]
            else None
        )
        with torch.autocast(x.device.type, enabled=False):
            for slot, idx in enumerate(ctx.indices):
                if dx is not None:
                    if ctx.fused and not higher_order:
                        _patch_indexed_mm(
                            grad,
                            weight[:, slot * channels : (slot + 1) * channels],
                            idx,
                            inverse,
                            dx,
                            True,
                            False,
                            False,
                        )
                    else:
                        dx[idx] = (
                            grad[inverse[idx]].to(x.dtype)
                            @ weight[:, slot * channels : (slot + 1) * channels]
                        )
                if dw is not None:
                    view = dw[:, slot * channels : (slot + 1) * channels]
                    if indexed_dw:
                        _patch_weight_mm(grad, x, idx, inverse, view, True, False)
                    else:
                        gs = grad[inverse[idx]].to(x.dtype)
                        view.copy_(gs.t() @ x[idx])
            db = grad.sum(0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return (
            dx,
            None if dw is None else dw.to(weight.dtype),
            db,
            None,
            None,
            None,
            None,
            None,
        )


class _PatchOccupiedDecode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, inverse, indices, fused, lookup):
        original_x, original_weight = x, weight
        x, weight, bias = _patch_cast(x, weight, bias)
        ctx.save_for_backward(x, weight, inverse, original_x, original_weight)
        ctx.indices = indices
        ctx.lookup = lookup
        ctx.has_bias = bias is not None
        ctx.fused = (
            fused
            and triton is not None
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
        )
        channels = weight.shape[0] // len(indices)
        out = torch.empty((inverse.numel(), channels), dtype=x.dtype, device=x.device)
        with torch.autocast(x.device.type, enabled=False):
            for slot, idx in enumerate(indices):
                lo, hi = slot * channels, (slot + 1) * channels
                if ctx.fused and bias is None:
                    _patch_indexed_mm(
                        x, weight[lo:hi].t(), idx, inverse, out, True, False, False
                    )
                else:
                    out[idx] = torch.nn.functional.linear(
                        x[inverse[idx]],
                        weight[lo:hi],
                        None if bias is None else bias[lo:hi],
                    )
        return out

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        x, weight, inverse, original_x, original_weight = ctx.saved_tensors
        higher_order = torch.is_grad_enabled()
        if higher_order:
            x = original_x.to(x.dtype).contiguous()
            weight = original_weight.to(weight.dtype)
        channels = grad.shape[1]
        accum_dtype = (
            torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        )
        dx = (
            torch.zeros(x.shape, dtype=accum_dtype, device=x.device)
            if ctx.needs_input_grad[0]
            else None
        )
        indexed_dw = (
            not higher_order
            and triton is not None
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and x.shape[0] >= 4096
            and not torch.are_deterministic_algorithms_enabled()
        )
        dw = (
            (
                torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
                if indexed_dw
                else torch.empty_like(weight)
            )
            if ctx.needs_input_grad[1]
            else None
        )
        gathered_dx = (
            dx is not None
            and ctx.fused
            and not higher_order
            and ctx.lookup is not None
            and max(channels, x.shape[1]) <= 256
        )
        db = (
            weight.new_empty(weight.shape[0])
            if ctx.has_bias and ctx.needs_input_grad[2]
            else None
        )
        with torch.autocast(x.device.type, enabled=False):
            if gathered_dx:
                if channels == 256 and inverse.numel() < x.shape[0] * 1.6:
                    dx = _patch_occupied_project(
                        grad, weight.t(), inverse, ctx.indices, ctx.lookup
                    )
                else:
                    dx = _patch_gather_mm(
                        grad, weight.t(), ctx.lookup, bm=64, bn=64, bk=32
                    )
            for slot, idx in enumerate(ctx.indices):
                lo, hi = slot * channels, (slot + 1) * channels
                need_gathers = (
                    (dx is not None and not gathered_dx and not ctx.fused)
                    or not indexed_dw
                    or db is not None
                    or higher_order
                )
                gs = grad[idx].to(x.dtype) if need_gathers else None
                parent = inverse[idx] if need_gathers else None
                if dx is not None and not gathered_dx:
                    if ctx.fused and not higher_order:
                        _patch_indexed_mm(
                            grad, weight[lo:hi], idx, inverse, dx, False, True, True
                        )
                    else:
                        dx.index_add_(0, parent, _patch_accum_mm(gs, weight[lo:hi]))
                if dw is not None:
                    if indexed_dw:
                        _patch_weight_mm(grad, x, idx, inverse, dw[lo:hi], False, True)
                    else:
                        dw[lo:hi] = gs.t() @ x[parent]
                if db is not None:
                    db[lo:hi] = gs.sum(0)
        return (
            None if dx is None else dx.to(x.dtype),
            None if dw is None else dw.to(weight.dtype),
            db,
            None,
            None,
            None,
            None,
        )


class _PatchOccupiedEmbedModule(_PatchReferenceEmbed):
    fused = False

    def forward(self, x: Tensor, grids, size_in: int):
        if size_in == 1:
            x = grids.reduce(x)
        elif x.shape[0] != grids.grids[size_in].shape[0]:
            raise ValueError(
                "x and the input grid must contain the same number of cells"
            )
        size_out = size_in * self.grid_size
        key, inverse, _, offset = grids.downsample(size_in, size_out)
        indices = _patch_slot_indices(
            grids, (size_in, size_out), offset, self.grid_size**3
        )
        fused = self.fused
        if fused is None:
            fused = True
        lookup = (
            _patch_lookup(
                grids, (size_in, size_out), inverse, offset, self.grid_size**3
            )
            if fused and x.shape[1] >= 256
            else None
        )
        out = _PatchOccupiedEmbed.apply(
            x,
            self.proj.weight,
            self.proj.bias,
            inverse,
            indices,
            key.shape[0],
            fused,
            lookup,
        )
        return out, size_out


class _PatchOccupiedDecodeModule(_PatchReferenceDecode):
    fused = False

    def forward(self, x: Tensor, grids, size_in: int):
        if size_in % self.grid_size != 0:
            raise ValueError("size_in must be divisible by grid_size")
        size_out = size_in // self.grid_size
        _, inverse, _, offset = grids.upsample(size_in, size_out)
        indices = _patch_slot_indices(
            grids, (size_out, size_in), offset, self.grid_size**3
        )
        lookup = (
            _patch_lookup(
                grids, (size_out, size_in), inverse, offset, self.grid_size**3
            )
            if self.fused is not False
            else None
        )
        out = _PatchOccupiedDecode.apply(
            x,
            self.proj.weight,
            self.proj.bias,
            inverse,
            indices,
            self.fused is not False,
            lookup,
        )
        if size_out == 1:
            out = grids.expand(out)
        return out, size_out


class _PatchFastEmbed(_PatchOccupiedEmbedModule):
    """Use sparse slot GEMMs when they outperform the small dense stem."""

    fused = None

    def forward(self, x: Tensor, grids, size_in: int):
        if (
            not _patch_can_fuse(x)
            or self.proj.weight.dtype
            not in (torch.float16, torch.bfloat16, torch.float32)
            or self.proj.bias is not None
            and self.proj.bias.dtype
            not in (torch.float16, torch.bfloat16, torch.float32)
            or self.grid_size != 2
            or x.shape[1] < 64
            or _patch_projection_has_hooks(self.proj)
        ):
            return _PatchReferenceEmbed.forward(self, x, grids, size_in)
        return super().forward(x, grids, size_in)


class _PatchFastDecode(_PatchOccupiedDecodeModule):
    """Retain the dense GEMM for the narrow intermediate decoding stages."""

    fused = None

    def forward(self, x: Tensor, grids, size_in: int):
        size_out = size_in // self.grid_size
        sparse_narrow = size_out == 1 or (
            size_out == 2 and self.fused is not False and _patch_can_fuse(x)
        )
        if (
            not _patch_can_fuse(x)
            or self.proj.weight.dtype
            not in (torch.float16, torch.bfloat16, torch.float32)
            or self.proj.bias is not None
            and self.proj.bias.dtype
            not in (torch.float16, torch.bfloat16, torch.float32)
            or self.grid_size != 2
            or _patch_projection_has_hooks(self.proj)
            or (self.out_channels < 256 and not sparse_narrow)
        ):
            return _PatchReferenceDecode.forward(self, x, grids, size_in)
        return super().forward(x, grids, size_in)


def _optimize_patches(model, fused=None):
    """Enable measured patch paths in-place without replacing any parameters.

    This only changes projection execution; parameter objects, state-dict keys,
    initialization, dtype and training mode are retained. Projections carrying
    module hooks use the original dense path so their hooks still execute.
    """
    for module in model.modules():
        if type(module) in (_PatchReferenceEmbed, _PatchFastEmbed):
            module.__class__ = _PatchFastEmbed
            module.fused = fused
        elif type(module) in (_PatchReferenceDecode, _PatchFastDecode):
            module.__class__ = _PatchFastDecode
            module.fused = fused
    return model


if triton is not None:

    # Occupied row counts vary per batch. Keep M out of the JIT cache key.
    @triton.jit(do_not_specialize=["M"])
    def _patch_gather_mm_kernel(
        X,
        W,
        Lookup,
        Bias,
        Y,
        M,
        CI: tl.constexpr,
        CO: tl.constexpr,
        S: tl.constexpr,
        W0: tl.constexpr,
        W1: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        p = tl.program_id(0)
        mn = tl.cdiv(M, BM)
        nn = tl.cdiv(CO, BN)
        group = p // (8 * nn)
        first = group * 8
        gm = tl.minimum(mn - first, 8)
        mi = first + p % gm
        ni = (p % (8 * nn)) // gm
        row = mi * BM + tl.arange(0, BM)
        col = ni * BN + tl.arange(0, BN)
        ki = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for slot in range(S):
            fine = tl.load(Lookup + row * S + slot, row < M, other=-1)
            for step in range(tl.cdiv(CI, BK)):
                channel = step * BK + ki
                k = slot * CI + channel
                a = tl.load(
                    X + fine[:, None] * CI + channel[None, :],
                    (fine[:, None] >= 0) & (row[:, None] < M) & (channel[None, :] < CI),
                    other=0,
                )
                b = tl.load(
                    W + col[None, :] * W0 + k[:, None] * W1,
                    (col[None, :] < CO) & (channel[:, None] < CI),
                    other=0,
                )
                acc = tl.dot(a, b, acc)
        if HAS_BIAS:
            acc += tl.load(Bias + col, col < CO, other=0)[None, :]
        tl.store(
            Y + row[:, None] * CO + col[None, :],
            acc,
            (row[:, None] < M) & (col[None, :] < CO),
        )


def _patch_lookup(grids, relation, inverse, offset, slots):
    cache = getattr(grids, "_patch_lookup_cache", None)
    if cache is None:
        cache = grids._patch_lookup_cache = {}
    if relation not in cache or cache[relation][0] is not offset:
        lookup = torch.full(
            (grids.grids[relation[1]].numel(), slots),
            -1,
            device=inverse.device,
            dtype=torch.int32,
        )
        lookup[inverse, offset] = torch.arange(
            inverse.numel(), device=inverse.device, dtype=torch.int32
        )
        cache[relation] = (offset, lookup)
    return cache[relation][1]


def _patch_gather_mm(x, weight, lookup, bias=None, bm=32, bn=64, bk=64):
    out = torch.empty(
        (lookup.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype
    )
    _patch_gather_mm_kernel[
        (triton.cdiv(lookup.shape[0], bm) * triton.cdiv(weight.shape[0], bn),)
    ](
        x,
        weight,
        lookup,
        bias,
        out,
        lookup.shape[0],
        x.shape[1],
        weight.shape[0],
        lookup.shape[1],
        *weight.stride(),
        bias is not None,
        bm,
        bn,
        bk,
    )
    return out


if triton is not None:

    # Each occupied slot can have a different row count in every batch.
    @triton.jit(do_not_specialize=["M"])
    def _patch_weight_mm_kernel(
        A,
        B,
        Idx,
        Inv,
        DW,
        M,
        CA: tl.constexpr,
        CB: tl.constexpr,
        AP: tl.constexpr,
        BP: tl.constexpr,
        D0: tl.constexpr,
        D1: tl.constexpr,
        BM: tl.constexpr = 32,
        BN: tl.constexpr = 64,
        BK: tl.constexpr = 32,
        CHUNK: tl.constexpr = 2048,
    ):
        ai = tl.program_id(0) * BM + tl.arange(0, BM)
        bi = tl.program_id(1) * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        base = tl.program_id(2) * CHUNK
        acc = tl.full((BM, BN), 0, tl.float32)
        for start in range(tl.cdiv(CHUNK, BK)):
            k = base + start * BK + kk
            fine = tl.load(Idx + k, k < M, other=0)
            parent = tl.load(Inv + fine, k < M, other=0)
            ar = parent if AP else fine
            br = parent if BP else fine
            av = tl.load(
                A + ar[None, :] * CA + ai[:, None],
                (ai[:, None] < CA) & (k[None, :] < M),
                other=0,
            )
            bv = tl.load(
                B + br[:, None] * CB + bi[None, :],
                (bi[None, :] < CB) & (k[:, None] < M),
                other=0,
            )
            acc = tl.dot(av, bv, acc)
        tl.atomic_add(
            DW + ai[:, None] * D0 + bi[None, :] * D1,
            acc,
            (ai[:, None] < CA) & (bi[None, :] < CB),
            sem="relaxed",
        )


def _patch_weight_mm(
    a, b, idx, inverse, out, a_parent, b_parent, bm=None, bn=64, bk=None, chunk=None
):
    if idx.numel() == 0:
        return
    if bm is None:
        bm = 32 if max(a.shape[1], b.shape[1]) <= 128 else 64
    if bk is None:
        bk = 32 if max(a.shape[1], b.shape[1]) <= 128 else 64
    if chunk is None:
        chunk = 1024 if max(a.shape[1], b.shape[1]) <= 128 else 2048
    _patch_weight_mm_kernel[
        (
            triton.cdiv(a.shape[1], bm),
            triton.cdiv(b.shape[1], bn),
            triton.cdiv(idx.numel(), chunk),
        )
    ](
        a,
        b,
        idx,
        inverse,
        out,
        idx.numel(),
        a.shape[1],
        b.shape[1],
        a_parent,
        b_parent,
        *out.stride(),
        bm,
        bn,
        bk,
        chunk,
    )


if triton is not None:

    @triton.jit(do_not_specialize=["M"])
    def _patch_reduce_occupied_kernel(
        Partial,
        Lookup,
        Bias,
        Y,
        M,
        C: tl.constexpr,
        S: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        B: tl.constexpr,
    ):
        i = tl.program_id(0) * B + tl.arange(0, B)
        row = i // C
        col = i % C
        acc = tl.full((B,), 0, tl.float32)
        for slot in range(S):
            fine = tl.load(Lookup + row * S + slot, row < M, other=-1)
            val = tl.load(Partial + fine * C + col, (row < M) & (fine >= 0), other=0)
            acc += val
        if HAS_BIAS:
            acc += tl.load(Bias + col, row < M, other=0)
        tl.store(Y + i, acc, row < M)


def _patch_occupied_project(x, weight, inverse, indices, lookup, bias=None):
    partial = torch.empty(
        (inverse.numel(), weight.shape[0]), device=x.device, dtype=torch.float32
    )
    ci = x.shape[1]
    for slot, idx in enumerate(indices):
        _patch_indexed_mm(
            x,
            weight[:, slot * ci : (slot + 1) * ci].t(),
            idx,
            inverse,
            partial,
            False,
            False,
            False,
        )
    out = torch.empty(
        (lookup.shape[0], weight.shape[0]), device=x.device, dtype=x.dtype
    )
    _patch_reduce_occupied_kernel[(triton.cdiv(out.numel(), 256),)](
        partial,
        lookup,
        bias,
        out,
        lookup.shape[0],
        weight.shape[0],
        lookup.shape[1],
        bias is not None,
        256,
    )
    return out


import torch
from torch import nn
from pointcept.models.jpt.jpt_v1m1 import CrossAttention, RoPE

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _attn_cross_norm_fwd(
        X,
        W,
        B,
        C,
        S,
        Y,
        ST,
        M,
        H: tl.constexpr,
        D: tl.constexpr,
        XN: tl.constexpr,
        XH: tl.constexpr,
        XD: tl.constexpr,
        CN: tl.constexpr,
        CD: tl.constexpr,
        SN: tl.constexpr,
        SD: tl.constexpr,
        EPS: tl.constexpr,
        BR: tl.constexpr,
        BD: tl.constexpr,
    ):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        d = tl.arange(0, BD)
        mask = (r < M)[:, None] & (d < D)[None, :]
        base = (r // H)[:, None] * XN + (r % H)[:, None] * XH + d[None, :] * XD
        x = tl.load(X + base, mask, 0).to(tl.float32)
        mean = tl.sum(x, 1) / D
        centered = tl.where(d[None, :] < D, x - mean[:, None], 0.0)
        rstd = tl.rsqrt(tl.sum(centered * centered, 1) / D + EPS)
        w = tl.load(W + d, d < D, 0).to(tl.float32)
        b = tl.load(B + d, d < D, 0).to(tl.float32)
        y = (
            (centered * rstd[:, None] * w[None, :] + b[None, :])
            .to(X.dtype.element_ty)
            .to(tl.float32)
        )
        c = tl.load(C + (r // H)[:, None] * CN + (d // 2)[None, :] * CD, mask, 0)
        s = tl.load(S + (r // H)[:, None] * SN + (d // 2)[None, :] * SD, mask, 0)
        partner = tl.broadcast_to((d ^ 1)[None, :], (BR, BD))
        sign = tl.where(d % 2 == 0, -1.0, 1.0)
        y = y * c + tl.gather(y, partner, 1) * s * sign[None, :]
        tl.store(Y + r[:, None] * D + d[None, :], y, mask)
        tl.store(ST + r * 2, mean, r < M)
        tl.store(ST + r * 2 + 1, rstd, r < M)

    @triton.jit
    def _attn_cross_norm_bwd(
        X,
        W,
        C,
        S,
        ST,
        G,
        GV,
        DX,
        PART,
        M,
        H: tl.constexpr,
        D: tl.constexpr,
        XN: tl.constexpr,
        XH: tl.constexpr,
        XD: tl.constexpr,
        GN: tl.constexpr,
        GH: tl.constexpr,
        GD: tl.constexpr,
        VN: tl.constexpr,
        VH: tl.constexpr,
        VD: tl.constexpr,
        CN: tl.constexpr,
        CD: tl.constexpr,
        SN: tl.constexpr,
        SD: tl.constexpr,
        KV: tl.constexpr,
        HAS_GV: tl.constexpr,
        BR: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid * BR + tl.arange(0, BR)
        d = tl.arange(0, BD)
        mask = (r < M)[:, None] & (d < D)[None, :]
        xb = (r // H)[:, None] * XN + (r % H)[:, None] * XH + d[None, :] * XD
        gb = (r // H)[:, None] * GN + (r % H)[:, None] * GH + d[None, :] * GD
        g = tl.load(G + gb, mask, 0).to(tl.float32)
        c = tl.load(C + (r // H)[:, None] * CN + (d // 2)[None, :] * CD, mask, 0)
        s = tl.load(S + (r // H)[:, None] * SN + (d // 2)[None, :] * SD, mask, 0)
        partner = tl.broadcast_to((d ^ 1)[None, :], (BR, BD))
        sign = tl.where(d % 2 == 0, 1.0, -1.0)
        g = (
            (g * c + tl.gather(g, partner, 1) * s * sign[None, :])
            .to(X.dtype.element_ty)
            .to(tl.float32)
        )
        x = tl.load(X + xb, mask, 0).to(tl.float32)
        mean = tl.load(ST + r * 2, r < M, 0)
        rstd = tl.load(ST + r * 2 + 1, r < M, 0)
        xhat = (x - mean[:, None]) * rstd[:, None]
        w = tl.load(W + d, d < D, 0).to(tl.float32)
        wg = g * w[None, :]
        dx = (
            wg - tl.sum(wg, 1)[:, None] / D - xhat * tl.sum(wg * xhat, 1)[:, None] / D
        ) * rstd[:, None]
        stride = 2 * H * D if KV else H * D
        outbase = (r // H)[:, None] * stride + (r % H)[:, None] * D + d[None, :]
        tl.store(DX + outbase, dx, mask)
        if KV:
            if HAS_GV:
                vb = (r // H)[:, None] * VN + (r % H)[:, None] * VH + d[None, :] * VD
                gv = tl.load(GV + vb, mask, 0)
            else:
                gv = tl.full((BR, BD), 0, tl.float32)
            tl.store(DX + outbase + H * D, gv, mask)
        tl.store(
            PART + pid * 2 * D + d, tl.sum(tl.where(mask, g * xhat, 0.0), 0), d < D
        )
        tl.store(PART + pid * 2 * D + D + d, tl.sum(tl.where(mask, g, 0.0), 0), d < D)


def _attn_cross_can_normalize(x, norm, c, s):
    q = x[:, 0] if x.ndim == 4 else x
    return (
        _attn_supported(q, c, s)
        and x.is_contiguous()
        and type(norm) is nn.LayerNorm
        and not _attn_has_hooks(norm)
        and norm.weight is not None
        and norm.bias is not None
        and norm.weight.dtype == norm.bias.dtype == torch.float32
        and norm.weight.is_contiguous()
        and norm.bias.is_contiguous()
        and tuple(norm.normalized_shape) == (x.shape[-1],)
        and (torch.is_autocast_enabled("cuda") or x.dtype == torch.float32)
    )


def _attn_cross_normalize_rope(x, norm, c, s):
    if _attn_cross_can_normalize(x, norm, c, s):
        return _AttnCrossNormRope.apply(x, norm.weight, norm.bias, c, s, norm.eps)
    q = x[:, 0] if x.ndim == 4 else x
    return RoPE.apply_rope(norm(q).to(q.dtype), c, s), x[:, 1] if x.ndim == 4 else None


class _AttnCrossNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, c, s, eps):
        q = x[:, 0] if x.ndim == 4 else x
        n, h, d = q.shape
        y = torch.empty((n, h, d), device=x.device, dtype=x.dtype)
        stats = torch.empty((n * h, 2), device=x.device, dtype=torch.float32)
        _attn_cross_norm_fwd[(triton.cdiv(n * h, 16),)](
            q,
            w,
            b,
            c,
            s,
            y,
            stats,
            n * h,
            h,
            d,
            *q.stride(),
            c.stride(0),
            c.stride(2),
            s.stride(0),
            s.stride(2),
            eps,
            16,
            triton.next_power_of_2(d),
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, w, b, c, s, stats)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        value = x[:, 1] if x.ndim == 4 else None
        if value is not None and not x.requires_grad:
            ctx.mark_non_differentiable(value)
        return y, value

    @staticmethod
    def backward(ctx, g, gv):
        x, w, b, c, s, stats = ctx.saved_tensors
        q = x[:, 0] if x.ndim == 4 else x
        if g is None:
            g = torch.zeros_like(q)
        if torch.is_grad_enabled():
            with torch.enable_grad(), torch.autocast(x.device.type, enabled=False):
                q = x[:, 0] if x.ndim == 4 else x
                q = torch.nn.functional.layer_norm(
                    q.float(), (x.shape[-1],), w, b, ctx.eps
                ).to(x.dtype)
                y = RoPE.apply_rope(q, c, s)
                outputs, grads = [y], [g]
                if x.ndim == 4 and gv is not None:
                    outputs.append(x[:, 1])
                    grads.append(gv)
                inputs = (x, w, b)
                values = iter(
                    torch.autograd.grad(
                        outputs,
                        [v for v in inputs if v.requires_grad],
                        grads,
                        create_graph=True,
                        allow_unused=True,
                    )
                )
                result = tuple(
                    next(values) if v.requires_grad else None for v in inputs
                )
                return *result, None, None, None
        n, h, d = q.shape
        parts = triton.cdiv(n * h, 32)
        dx = torch.empty_like(x)
        partial = torch.empty((parts, 2, d), device=x.device, dtype=torch.float32)
        vs = gv.stride() if gv is not None else (0, 0, 0)
        _attn_cross_norm_bwd[(parts,)](
            q,
            w,
            c,
            s,
            stats,
            g,
            gv,
            dx,
            partial,
            n * h,
            h,
            d,
            *q.stride(),
            *g.stride(),
            *vs,
            c.stride(0),
            c.stride(2),
            s.stride(0),
            s.stride(2),
            x.ndim == 4,
            gv is not None,
            32,
            triton.next_power_of_2(d),
            num_warps=4,
            enable_fp_fusion=False,
        )
        dw, db = partial.sum(0).unbind(0)
        return dx, dw, db, None, None, None


class _AttnFusedCrossAttention(_AttnCrossAttention):
    def forward(
        self,
        x,
        context,
        cu_seqlens_q,
        max_seqlen_q,
        cu_seqlens_k,
        max_seqlen_k,
        cosa_q=None,
        sina_q=None,
        cosa_k=None,
        sina_k=None,
    ):
        import flash_attn

        q = self.q(x).view(-1, self.num_heads, self.h_dim)
        kv = self.kv(context).view(-1, 2, self.num_heads, self.h_dim)
        if (
            getattr(self, "fast_norm", True)
            and all(a is not None for a in (cosa_q, sina_q, cosa_k, sina_k))
            and _attn_cross_can_normalize(q, self.q_norm, cosa_q, sina_q)
            and _attn_cross_can_normalize(kv, self.k_norm, cosa_k, sina_k)
        ):
            q, _ = _attn_cross_normalize_rope(q, self.q_norm, cosa_q, sina_q)
            k, v = _attn_cross_normalize_rope(kv, self.k_norm, cosa_k, sina_k)
        else:
            k, v = kv.unbind(1)
            q = _attn_normalize_to_input_dtype(
                self.q_norm, q, getattr(self, "fast_norm", True)
            )
            k = _attn_normalize_to_input_dtype(
                self.k_norm, k, getattr(self, "fast_norm", True)
            )
            if all(a is not None for a in (cosa_q, sina_q, cosa_k, sina_k)):
                q = _attn_apply_rope(q, cosa_q, sina_q)
                k = _attn_apply_rope(k, cosa_k, sina_k)
        dtype = q.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.half(), k.half(), v.half()
        out = flash_attn.flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
        )
        return self.proj(out.reshape(-1, self.num_heads * self.h_dim).to(dtype))


def _optimize_cross_attention(model):
    for module in model.modules():
        if isinstance(module, CrossAttention):
            module.__class__ = _AttnFusedCrossAttention
    return model


import torch
from torch import nn
from pointcept.models.jpt.jpt_v1m1 import AttentionBlock, DropPath

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _residual_norm_fwd(
        A,
        R,
        Mask,
        W,
        B,
        Y,
        O,
        Mean,
        Rstd,
        C: tl.constexpr,
        EPS: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        a = tl.load(A + row * C + col, col < C, 0).to(tl.float32)
        r = tl.load(R + row * C + col, col < C, 0).to(tl.float32)
        if HAS_MASK:
            scale = tl.load(Mask + row).to(tl.float32)
            a = (a * scale).to(A.dtype.element_ty).to(tl.float32)
        y = (a + r).to(Y.dtype.element_ty).to(tl.float32)
        tl.store(Y + row * C + col, y, col < C)
        mean = tl.sum(tl.where(col < C, y, 0), 0) / C
        centered = tl.where(col < C, y - mean, 0)
        rstd = tl.rsqrt(tl.sum(centered * centered, 0) / C + EPS)
        w = tl.load(W + col, col < C, 0).to(tl.float32)
        b = tl.load(B + col, col < C, 0).to(tl.float32)
        tl.store(O + row * C + col, centered * rstd * w + b, col < C)
        tl.store(Mean + row, mean)
        tl.store(Rstd + row, rstd)

    @triton.jit
    def _residual_norm_bwd(
        DN,
        DY,
        Mask,
        DA,
        DR,
        N,
        C: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(DN + i, i < N, 0).to(tl.float32)
        r = tl.load(DY + i, i < N, 0).to(tl.float32)
        dy = (a + r).to(DR.dtype.element_ty)
        tl.store(DR + i, dy, i < N)
        if HAS_MASK:
            scale = tl.load(Mask + i // C, i < N, 0).to(tl.float32)
            dy = dy.to(tl.float32) * scale
        tl.store(DA + i, dy, i < N)


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, residual, mask, weight, bias, eps):
        y = torch.empty_like(a)
        normal = torch.empty_like(a)
        mean = torch.empty(a.shape[0], device=a.device, dtype=torch.float32)
        rstd = torch.empty_like(mean)
        _residual_norm_fwd[(a.shape[0],)](
            a,
            residual,
            mask,
            weight,
            bias,
            y,
            normal,
            mean,
            rstd,
            a.shape[1],
            eps,
            mask is not None,
            triton.next_power_of_2(a.shape[1]),
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(y, mask, weight, bias, mean, rstd)
        ctx.eps = eps
        return normal, y

    @staticmethod
    def backward(ctx, grad_normal, grad_y):
        y, mask, weight, bias, mean, rstd = ctx.saved_tensors
        if torch.is_grad_enabled():
            # y is a returned output, so its gradient connection is available
            # for double backward without retaining branch/residual activations.
            yf = y.float()
            mu = yf.mean(-1, keepdim=True)
            inv = torch.rsqrt((yf - mu).square().mean(-1, keepdim=True) + ctx.eps)
            normalized = (yf - mu) * inv
            gn = grad_normal.float()
            weighted = gn * weight.float()
            dn = (
                (
                    weighted
                    - weighted.mean(-1, keepdim=True)
                    - normalized * (weighted * normalized).mean(-1, keepdim=True)
                )
                * inv
            ).to(y.dtype)
            dr = dn + grad_y
            da = dr if mask is None else dr * mask
            return (
                da,
                dr,
                None,
                (gn * normalized).sum(0).to(weight.dtype),
                gn.sum(0).to(bias.dtype),
                None,
            )
        from flash_attn.ops.triton.layer_norm import _layer_norm_bwd

        dn, dw, db, *_ = _layer_norm_bwd(
            grad_normal.contiguous(), y, weight, bias, ctx.eps, mean, rstd
        )
        da, dr = torch.empty_like(y), torch.empty_like(y)
        _residual_norm_bwd[(triton.cdiv(y.numel(), 1024),)](
            dn,
            grad_y.contiguous(),
            mask,
            da,
            dr,
            y.numel(),
            y.shape[1],
            mask is not None,
            1024,
            enable_fp_fusion=False,
        )
        return da, dr, None, dw, db, None


def _residual_norm(a, residual, mask, weight, bias, eps):
    if not a.is_cuda or triton is None:
        y = residual + (a if mask is None else a * mask)
        return (
            torch.nn.functional.layer_norm(
                y.float(), (y.shape[-1],), weight, bias, eps
            ).to(a.dtype),
            y,
        )
    return _ResidualNorm.apply(a, residual, mask, weight, bias, eps)


def _residual_has_hooks(module):
    return _attn_has_hooks(module)


class _ResidualAttentionBlock(AttentionBlock):
    def forward(self, x, cosa, sina, cu_seq_lens, max_seqlen):
        norm = self.norm2
        if (
            triton is None
            or not x.is_cuda
            or not torch.is_autocast_enabled("cuda")
            or x.dtype not in (torch.float16, torch.bfloat16)
            or torch.get_autocast_dtype("cuda") != x.dtype
            or not x.is_contiguous()
            or type(norm) is not _AttnOuterNorm
            or norm.weight is None
            or norm.bias is None
            or not norm.weight.is_contiguous()
            or not norm.bias.is_contiguous()
            or norm.weight.dtype != torch.float32
            or norm.bias.dtype != torch.float32
            or type(self.ls1) is not nn.Identity
            or type(self.drop1) is not DropPath
            or _residual_has_hooks(norm)
            or _residual_has_hooks(self.drop1)
        ):
            return AttentionBlock.forward(self, x, cosa, sina, cu_seq_lens, max_seqlen)
        branch = self.ls1(self.attn(self.norm1(x), cosa, sina, cu_seq_lens, max_seqlen))
        # A local module hook may legally alter the projected branch layout,
        # precision or broadcast shape. Continue natively with that same branch
        # instead of recomputing attention or assuming a packed low-precision row.
        if (
            branch.shape != x.shape
            or branch.device != x.device
            or branch.dtype != x.dtype
            or not branch.is_contiguous()
            or _residual_has_hooks(norm)
            or _residual_has_hooks(self.drop1)
        ):
            residual = x + self.drop1(branch)
            return residual + self.drop2(self.ls2(self.mlp(norm(residual))))
        mask = None
        if self.drop1.training and self.drop1.drop_prob:
            keep = 1 - self.drop1.drop_prob
            mask = branch.new_empty((branch.shape[0], 1)).bernoulli_(keep)
            if keep > 0 and self.drop1.scale_by_keep:
                mask.div_(keep)
        normal, residual = _residual_norm(
            branch, x, mask, norm.weight, norm.bias, norm.eps
        )
        return residual + self.drop2(self.ls2(self.mlp(normal)))


def _optimize_residual(model):
    for module in model.modules():
        if type(module) is AttentionBlock:
            module.__class__ = _ResidualAttentionBlock
    return model


@MODELS.register_module("JPTV1m2")
class JPTV1m2(_JPTReference):
    """State-compatible JPT with fused attention and occupied-voxel projections."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _optimize_attention(self, fast_norm="all")
        _optimize_patches(self)
        _optimize_cross_attention(self)
        _optimize_residual(self)

    def construct_input(self, data_dict):
        coord = data_dict["grid_coord"]
        batch = (
            data_dict["batch"]
            if "batch" in data_dict
            else offset2batch(data_dict["offset"])
        )
        if coord.ndim != 2 or coord.shape[1] != 3:
            raise ValueError("grid_coord must have shape [num_points, 3]")
        if batch.ndim != 1 or batch.shape[0] != coord.shape[0]:
            raise ValueError("batch must have shape [num_points]")
        return _FastGrids(torch.cat([coord, batch.unsqueeze(1)], dim=1))
