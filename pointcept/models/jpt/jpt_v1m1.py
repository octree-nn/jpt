"""Just Point Transformers (JPT).

Code in this file is written by Peng-Shuai Wang (wangps@hotmail.com), all rights
reserved.

"""

import torch
from torch import nn, Tensor
from torch.nn.init import trunc_normal_
from torch.utils.checkpoint import checkpoint
from collections.abc import Sequence
from ocnn.octree import key2xyz, xyz2key
import flash_attn
from timm.layers import Mlp
from timm.models.vision_transformer import LayerScale, DropPath

from pointcept.models.builder import MODELS


@torch.no_grad()
def offset2bincount(offset):
    return torch.diff(
        offset, prepend=torch.tensor([0], device=offset.device, dtype=torch.long)
    )


@torch.no_grad()
def offset2batch(offset):
    bincount = offset2bincount(offset)
    return torch.arange(
        len(bincount), device=offset.device, dtype=torch.long
    ).repeat_interleave(bincount)


class Grids:
    r"""Sorted and sparse grids.

    Grid sizes are expressed in units of the input voxel size. Keys at every
    size use the regular OCNN key layout, which keeps the batch index in the
    upper 16 bits. A relation  ``(fine_size, coarse_size) -> (key, inverse,
    counts, offset)`` maps every occupied fine voxel to a coarse voxel and to
    one of its dense patch slots.
    """

    def __init__(self, grid: Tensor | None = None):
        # size -> key
        self.grids: dict[int, Tensor] = {}

        # (fine_size, coarse_size) -> (key, inverse, counts, offset)
        self.maps: dict[
            tuple[int, int], tuple[Tensor, Tensor, Tensor, Tensor | None]
        ] = {}

        if grid is not None:
            self.build(grid)

    def build(self, grid: Tensor):
        if grid.ndim != 2 or grid.shape[1] != 4:
            raise ValueError("grid must have shape [num_points, 4] (x, y, z, batch)")

        x, y, z, b = grid.unbind(dim=1)
        key = xyz2key(x, y, z, b)
        key, inverse, counts = torch.unique(  # sorting happens here
            key, sorted=True, return_inverse=True, return_counts=True
        )
        self.grids = {1: key}
        self.maps = {(0, 1): (key, inverse, counts, None)}
        return inverse, counts

    def reduce(self, x: Tensor) -> Tensor:
        r"""Average point features that occupy the same input voxel."""

        if (0, 1) not in self.maps:
            raise RuntimeError("build() must be called before reduce()")
        _, inverse, counts, _ = self.maps[(0, 1)]
        if x.ndim != 2 or x.shape[0] != inverse.shape[0]:
            raise ValueError("x must have shape [num_points, channels]")

        out = x.new_zeros((counts.shape[0], x.shape[1]))
        out.index_add_(0, inverse, x)
        return out / counts.to(dtype=x.dtype).unsqueeze(1)

    def expand(self, x: Tensor) -> Tensor:
        r"""Map features on unique unit voxels back to the input point order."""

        if (0, 1) not in self.maps:
            raise RuntimeError("build() must be called before expand()")
        inverse = self.maps[(0, 1)][1]
        return x[inverse]

    def xyzb(self, size: int):
        if size not in self.grids:
            raise KeyError(f"grid size {size} has not been built")
        return key2xyz(self.grids[size])

    def downsample(self, size_in: int, size_out: int):
        r"""Build and cache a fine-to-coarse grid mapping."""

        if size_in not in self.grids:
            raise KeyError(f"input grid size {size_in} has not been built")
        if size_in <= 0 or size_out <= size_in or size_out % size_in != 0:
            raise ValueError("size_out must be a larger integer multiple of size_in")

        relation = (size_in, size_out)
        if relation in self.maps:
            return self.maps[relation]

        ratio = size_out // size_in
        x, y, z, b = key2xyz(self.grids[size_in])
        parent_x = torch.div(x, ratio, rounding_mode="floor")
        parent_y = torch.div(y, ratio, rounding_mode="floor")
        parent_z = torch.div(z, ratio, rounding_mode="floor")
        parent_key = xyz2key(parent_x, parent_y, parent_z, b)
        key, inverse, counts = torch.unique(
            parent_key, sorted=True, return_inverse=True, return_counts=True
        )
        offset = (x % ratio) * ratio**2 + (y % ratio) * ratio + z % ratio

        self.grids[size_out] = key
        mapping = key, inverse, counts, offset
        self.maps[relation] = mapping
        return mapping

    def upsample(self, size_in: int, size_out: int):
        sizes = (size_out, size_in)
        if sizes not in self.maps:
            raise KeyError(
                f"downsample relation {sizes} must be built before upsampling"
            )
        return self.maps[sizes]

    @staticmethod
    def compute_cu_seqlens(batch_id: Tensor, patch_size: int = 1024):
        _, token_counts = torch.unique_consecutive(batch_id, return_counts=True)
        token_counts = token_counts.tolist()

        offset = 0
        shift = patch_size // 2
        cu_seqs = {"full": [], "win": [], "swin": []}
        max_seqs = {"full": max(token_counts), "win": patch_size, "swin": patch_size}
        for count in token_counts:
            cu_seqs["full"].append(offset)
            cu_seqs["win"].extend(range(offset, offset + count, patch_size))
            cu_seqs["swin"].append(offset)
            cu_seqs["swin"].extend(range(offset + shift, offset + count, patch_size))
            offset += count

        for key in cu_seqs:
            cu_seqs[key].append(offset)
            cu_seqs[key] = torch.tensor(
                cu_seqs[key], dtype=torch.int32, device=batch_id.device
            )
        return cu_seqs, max_seqs

    @staticmethod
    def sample_token_idx(
        cu_seqlens: Tensor, max_seq: int, token_keep_ratio: float, sample_tokens: bool
    ) -> tuple[Tensor, Tensor, int]:
        """Sample tokens in order, keeping at least one per nonempty sample."""
        assert token_keep_ratio > 0.0, "token_keep_ratio must be positive"

        device = cu_seqlens.device
        num_tokens = int(cu_seqlens[-1].item())
        idx = torch.arange(num_tokens, device=device)

        if token_keep_ratio >= 1.0 or not sample_tokens:
            return idx, cu_seqlens, max_seq

        # Sample tokens based on the keep ratio
        mask = torch.rand(num_tokens, device=device) < token_keep_ratio

        # make sure at least one token is kept per nonempty sample
        starts = cu_seqlens[:-1]
        lengths = cu_seqlens[1:] - starts
        kept = starts + (torch.rand(starts.shape, device=device) * lengths).long()
        mask[kept[lengths > 0]] = True

        # Compute the new cumulative sequence lengths and maximum sequence length
        sampled_idx = idx[mask]
        sampled_cu_seqlens = torch.searchsorted(sampled_idx, cu_seqlens, out_int32=True)
        max_seqs = (sampled_cu_seqlens[1:] - sampled_cu_seqlens[:-1]).max().item()

        return sampled_idx, sampled_cu_seqlens, max_seqs


class PatchEmbed(nn.Module):
    r"""Embed patches into a lower resolution grid."""

    def __init__(
        self, in_channels: int, out_channels: int, grid_size: int, bias: bool = True
    ):
        super().__init__()
        self.grid_size = grid_size
        self.out_channels = out_channels
        self.proj = nn.Linear(grid_size**3 * in_channels, out_channels, bias=bias)

    def forward(self, x: Tensor, grids: Grids, size_in: int):
        if size_in == 1:
            x = grids.reduce(x)  # to reduce duplicate points in the same voxel
        elif x.shape[0] != grids.grids[size_in].shape[0]:
            raise ValueError(
                "x and the input grid must contain the same number of cells"
            )

        size_out = size_in * self.grid_size
        key, inverse, _, offset = grids.downsample(size_in, size_out)

        patches = x.new_zeros(key.shape[0], self.grid_size**3, x.shape[1])
        patches[inverse, offset] = x
        out = self.proj(patches.flatten(1))
        return out, size_out


class PatchDecode(nn.Module):
    r"""Decode patches from a lower resolution grid."""

    def __init__(
        self, in_channels: int, out_channels: int, grid_size: int, bias: bool = True
    ):
        super().__init__()
        self.grid_size = grid_size
        self.out_channels = out_channels
        self.proj = nn.Linear(in_channels, grid_size**3 * out_channels, bias=bias)

    def forward(self, x: Tensor, grids: Grids, size_in: int):
        if size_in % self.grid_size != 0:
            raise ValueError("size_in must be divisible by grid_size")

        size_out = size_in // self.grid_size
        _, inverse, _, offset = grids.upsample(size_in, size_out)

        x = self.proj(x)
        x = x.view(-1, self.grid_size**3, self.out_channels)
        out = x[inverse, offset]
        if size_out == 1:
            out = grids.expand(out)
        return out, size_out


class RoPE(nn.Module):

    def __init__(self, theta: float = 1000.0, freq_split: tuple = (12, 12, 8)):
        super().__init__()
        self.theta = theta
        self.freq_split = freq_split

    def compute_axial_freqs(self, xyz):
        r"""Compute the axial frequencies for RoPE.

        Args:
            xyz: [num, 3] tensor of xyz coordinates
        """

        inv_freqs = [
            1.0 / self.theta ** (torch.arange(split, device=xyz.device).float() / split)
            for split in self.freq_split
        ]
        freqs_pos = [
            xyz[:, axis].float().unsqueeze(-1) * freqs_axis
            for axis, freqs_axis in enumerate(inv_freqs)
        ]
        cosa = torch.cat([freq_pos.cos() for freq_pos in freqs_pos], dim=-1)
        sina = torch.cat([freq_pos.sin() for freq_pos in freqs_pos], dim=-1)
        return cosa.unsqueeze(1), sina.unsqueeze(1)

    @staticmethod
    def apply_rope(x: Tensor, cosa: Tensor, sina: Tensor):
        r"""Apply RoPE to x.

        Args:
            x: [num, heads, dim]
            cosa, sina: [num, 1, dim // 2]
            output: [num, heads, dim]
        """

        xs = x.float().reshape(*x.shape[:-1], -1, 2)
        x1, x2 = xs.unbind(dim=-1)
        out = torch.stack([x1 * cosa - x2 * sina, x1 * sina + x2 * cosa], dim=-1)
        return out.flatten(2).type_as(x)

    @staticmethod
    def apply_qk_rope(
        q: Tensor, k: Tensor, cosa: Tensor, sina: Tensor
    ) -> tuple[Tensor, Tensor]:
        r"""RoPE applies the same rotation to q and k."""

        return (
            RoPE.apply_rope(q, cosa, sina),
            RoPE.apply_rope(k, cosa, sina),
        )


class Attention(nn.Module):

    def __init__(self, dim: int = 768, num_heads: int = 12, qk_norm: bool = True):
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.h_dim = dim // num_heads

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.h_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.h_dim) if qk_norm else nn.Identity()

    def forward(
        self, x: Tensor, cosa: Tensor, sina: Tensor, cu_seqlens: Tensor, max_seqlen: int
    ):
        N, C = x.shape
        qkv = self.qkv(x).view(N, 3, self.num_heads, self.h_dim)
        q, k, v = qkv.unbind(dim=1)

        q = self.q_norm(q).to(q.dtype)
        k = self.k_norm(k).to(k.dtype)
        q, k = RoPE.apply_qk_rope(q, k, cosa, sina)
        qkv = torch.stack([q, k, v], dim=1)

        qkv_dtype = qkv.dtype
        if qkv_dtype not in (torch.float16, torch.bfloat16):
            qkv = qkv.half()
        x = flash_attn.flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen)

        x = x.reshape(-1, C).to(qkv_dtype)
        x = self.proj(x)
        return x


class AttentionBlock(nn.Module):

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        layer_scale_init: float | None = None,
        qk_norm: bool = True,
        drop_path: float = 0.0,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
        mlp_layer: nn.Module = Mlp,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim=dim, num_heads=num_heads, qk_norm=qk_norm)
        self.ls1 = (
            LayerScale(dim, init_values=layer_scale_init)
            if layer_scale_init is not None
            else nn.Identity()
        )
        self.drop1 = DropPath(drop_path)

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(
            in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer
        )
        self.ls2 = (
            LayerScale(dim, init_values=layer_scale_init)
            if layer_scale_init is not None
            else nn.Identity()
        )
        self.drop2 = DropPath(drop_path)

    def forward(
        self,
        x: Tensor,
        cosa: Tensor,
        sina: Tensor,
        cu_seq_lens: Tensor,
        max_seqlen: int,
    ) -> Tensor:
        x = x + self.drop1(
            self.ls1(self.attn(self.norm1(x), cosa, sina, cu_seq_lens, max_seqlen))
        )
        x = x + self.drop2(self.ls2(self.mlp(self.norm2(x))))
        return x


class CrossAttention(nn.Module):

    def __init__(
        self,
        q_dim: int,
        h_dim: int = 768,
        num_heads: int = 12,
        context_dim: int | None = None,
        qkv_bias: bool = True,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        assert h_dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.h_dim = h_dim // num_heads
        context_dim = h_dim if context_dim is None else context_dim

        self.q = nn.Linear(q_dim, h_dim, bias=qkv_bias)
        self.kv = nn.Linear(context_dim, 2 * h_dim, bias=qkv_bias)
        self.proj = nn.Linear(h_dim, h_dim)
        self.q_norm = nn.LayerNorm(self.h_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.h_dim) if qk_norm else nn.Identity()

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        cu_seqlens_q: Tensor,
        max_seqlen_q: int,
        cu_seqlens_k: Tensor,
        max_seqlen_k: int,
        cosa_q: Tensor | None = None,
        sina_q: Tensor | None = None,
        cosa_k: Tensor | None = None,
        sina_k: Tensor | None = None,
    ) -> Tensor:
        q = self.q(x)
        kv = self.kv(context)

        q = q.view(-1, self.num_heads, self.h_dim)
        kv = kv.view(-1, 2, self.num_heads, self.h_dim)
        k, v = kv.unbind(dim=1)

        q = self.q_norm(q).to(q.dtype)
        k = self.k_norm(k).to(k.dtype)

        if (
            cosa_q is not None
            and sina_q is not None
            and cosa_k is not None
            and sina_k is not None
        ):
            q = RoPE.apply_rope(q, cosa_q, sina_q)
            k = RoPE.apply_rope(k, cosa_k, sina_k)

        q_dtype = q.dtype
        if q_dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.half(), k.half(), v.half()
        x = flash_attn.flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
        )
        x = x.reshape(-1, self.num_heads * self.h_dim).to(q_dtype)
        return self.proj(x)


class CrossAttentionBlock(nn.Module):

    def __init__(
        self,
        q_dim: int,
        h_dim: int = 768,
        num_heads: int = 12,
        context_dim: int | None = None,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        context_dim = h_dim if context_dim is None else context_dim

        self.attn = CrossAttention(
            q_dim=q_dim,
            h_dim=h_dim,
            num_heads=num_heads,
            context_dim=context_dim,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )
        self.norm1 = nn.LayerNorm(q_dim, elementwise_affine=True, eps=1e-6)
        self.norm2 = nn.LayerNorm(context_dim, elementwise_affine=True, eps=1e-6)
        self.norm3 = nn.LayerNorm(h_dim, elementwise_affine=True, eps=1e-6)
        self.residual_proj = (
            nn.Linear(q_dim, h_dim, bias=False) if q_dim != h_dim else nn.Identity()
        )
        self.mlp = Mlp(
            in_features=h_dim,
            hidden_features=int(h_dim * mlp_ratio),
            act_layer=nn.GELU,
        )

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        cu_seqlens_q: Tensor,
        max_seqlen_q: int,
        cu_seqlens_k: Tensor,
        max_seqlen_k: int,
        cosa_q: Tensor | None = None,
        sina_q: Tensor | None = None,
        cosa_k: Tensor | None = None,
        sina_k: Tensor | None = None,
    ) -> Tensor:
        x = self.residual_proj(x) + self.attn(
            self.norm1(x),
            self.norm2(context),
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_k=max_seqlen_k,
            cosa_q=cosa_q,
            sina_q=sina_q,
            cosa_k=cosa_k,
            sina_k=sina_k,
        )
        x = x + self.mlp(self.norm3(x))
        return x


class Embeder(nn.Module):
    r"""Embed points with consecutive patch-embedding stages."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        grid_sizes: Sequence[int],
        norm_layer: type[nn.Module] = nn.BatchNorm1d,
    ):
        super().__init__()
        self.grid_sizes = tuple(int(grid_size) for grid_size in grid_sizes)

        self.patch_embeds = nn.ModuleList(
            [
                PatchEmbed(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    grid_size,
                    bias=True,
                )
                for i, grid_size in enumerate(self.grid_sizes)
            ]
        )
        self.norms = nn.ModuleList(
            [norm_layer(out_channels) for _ in range(len(self.grid_sizes) - 1)]
        )
        self.gelu = nn.GELU()

    def forward(self, x: Tensor, grids: Grids, size_in: int = 1):
        num = len(self.patch_embeds)
        for i in range(num):
            x, size_in = self.patch_embeds[i](x, grids, size_in)
            if i < num - 1:
                x = self.norms[i](x)
                x = self.gelu(x)
        return x, size_in


class Decoder(nn.Module):
    r"""Decode point features through the reverse patch hierarchy."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        grid_sizes: Sequence[int],
        norm_layer: type[nn.Module] = nn.BatchNorm1d,
        with_pre_layer: bool = True,
    ):
        super().__init__()

        self.pre = (
            nn.Sequential(
                norm_layer(in_channels),
                nn.GELU(),
                nn.Linear(in_channels, out_channels, bias=False),
                norm_layer(out_channels),
                nn.GELU(),
            )
            if with_pre_layer
            else nn.Identity()
        )

        self.grid_sizes = tuple(int(grid_size) for grid_size in grid_sizes)
        self.patch_decodes = nn.ModuleList(
            [
                PatchDecode(
                    in_channels if i == 0 and not with_pre_layer else out_channels,
                    out_channels,
                    grid_size,
                    bias=False,
                )
                for i, grid_size in enumerate(reversed(self.grid_sizes))
            ]
        )
        self.norms = nn.ModuleList(
            [norm_layer(out_channels) for _ in range(len(self.grid_sizes))]
        )
        self.gelu = nn.GELU()

    def forward(self, x: Tensor, grids: Grids, size_in: int):
        x = self.pre(x)
        num = len(self.patch_decodes)
        for i in range(num):
            x, size_in = self.patch_decodes[i](x, grids, size_in)
            x = self.norms[i](x)
            x = self.gelu(x)
        return x


@MODELS.register_module("JPTV1m1")
class JPTV1m1(nn.Module):

    def __init__(
        self,
        in_channels: int = 6,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        layer_scale_init: float | None = None,
        qk_norm: bool = True,
        drop_path: float = 0.3,
        up_mlp_dim: int = 128,
        rope_theta: float = 1000.0,
        patch_size: int = 1024,
        token_keep_ratio: float = 1.0,
        freq_split: tuple[int, int, int] = (12, 12, 8),
        grid_sizes: Sequence[int] = (4,),
        point_norm: str = "batch_norm",
        use_checkpoint: bool = True,
        cross_attn_rng: int = -1,
        adjust_patch: bool = True,
        global_attn_num: int = 10,
        with_pre_layer: bool = True,
    ) -> None:
        super().__init__()

        if patch_size < 32:
            raise ValueError("patch_size must be at least 32")
        if not isinstance(num_heads, int) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")
        if embed_dim <= 0 or embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if len(freq_split) != 3 or any(
            not isinstance(split, int) or split < 0 for split in freq_split
        ):
            raise ValueError("freq_split must contain three non-negative integers")
        if 2 * sum(freq_split) != embed_dim // num_heads:
            raise ValueError("2*sum(freq_split) must equal the attn head dimension")
        if len(grid_sizes) == 0 or any(
            not isinstance(grid_size, int) or grid_size <= 1 for grid_size in grid_sizes
        ):
            raise ValueError("grid_sizes must be nonempty and contain integers > 1")
        if not 0.01 <= token_keep_ratio <= 1.0:
            raise ValueError("token_keep_ratio must be in [0.01, 1]")
        if not isinstance(global_attn_num, int) or not 0 <= global_attn_num <= depth:
            raise ValueError("global_attn_num must be an integer in [0, depth]")

        point_norm_layers = {
            "batch_norm": nn.BatchNorm1d,
            "rms_norm": nn.RMSNorm,
            "layer_norm": nn.LayerNorm,
        }
        point_norm_layer = point_norm_layers[point_norm]

        self.depth = depth
        self.patch_size = patch_size
        self.token_keep_ratio = token_keep_ratio
        self.out_channels = up_mlp_dim
        self.grid_sizes = tuple(int(grid_size) for grid_size in grid_sizes)
        self.use_checkpoint = use_checkpoint
        self.cross_attn_rng = cross_attn_rng
        self.global_attn_num = global_attn_num
        self.attn_types = self.get_attn_types()

        # Example with `patch_size=1024` and `token_keep_ratio=0.5`:
        #
        # | adjust_patch | Mode     | Backbone tokens    | Window size |
        # |--------------|----------|--------------------|-------------|
        # | True         | Training | Randomly keep ~50% | 512         |
        # | True         | Testing  | Keep all           | 1024        |
        # | False        | Training | Randomly keep ~50% | 1024        |
        # | False        | Testing  | Randomly keep ~50% | 1024        |
        self.adjust_patch = adjust_patch

        drop_ratios = torch.linspace(0, drop_path, depth).tolist()
        self.point_embed = Embeder(
            in_channels, embed_dim, self.grid_sizes, point_norm_layer
        )
        self.pos_enc = RoPE(rope_theta, freq_split)
        self.blocks = nn.ModuleList(
            [
                AttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                    qk_norm=qk_norm,
                    drop_path=drop_ratios[i],
                    act_layer=nn.GELU,
                    norm_layer=nn.LayerNorm,
                )
                for i in range(depth)
            ]
        )
        self.embed_to_token = CrossAttentionBlock(
            q_dim=embed_dim,
            h_dim=embed_dim,
            num_heads=num_heads,
            context_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            qk_norm=qk_norm,
        )
        self.reconstruct_from_token = CrossAttentionBlock(
            q_dim=embed_dim,
            h_dim=embed_dim,
            num_heads=num_heads,
            context_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            qk_norm=qk_norm,
        )
        self.point_decode = Decoder(
            embed_dim, up_mlp_dim, self.grid_sizes, point_norm_layer, with_pre_layer
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif hasattr(module, "init_weights"):
            module.init_weights()

    def get_cross_attn_config(self):
        if self.cross_attn_rng < 1:
            patch_size = self.patch_size
            attn_key = "full"
        else:
            patch_size = self.patch_size * self.cross_attn_rng
            attn_key = "win"
        return patch_size, attn_key

    def get_attn_types(self):
        attns = ["win" if i % 2 == 0 else "swin" for i in range(self.depth)]
        for i in range(self.global_attn_num):
            attns[(2 * i + 1) * self.depth // (2 * self.global_attn_num)] = "full"
        return attns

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

        grids = Grids(torch.cat([coord, batch.unsqueeze(1)], dim=1))
        return grids

    def forward(self, data_dict):
        grids = self.construct_input(data_dict)
        full_feat, grid_size = self.point_embed(data_dict["feat"], grids, size_in=1)
        full_xyzb = grids.xyzb(grid_size)

        # Patch coordinates refer to voxel corners
        full_xyz = torch.stack(full_xyzb[:3], dim=1)
        full_batch_id = full_xyzb[3]
        patch_size, attn_key = self.get_cross_attn_config()
        full_cu_seqs, full_max_seqs = grids.compute_cu_seqlens(
            full_batch_id, patch_size  # !!! larger patch size for cross-attn !!!
        )
        # RoPE uses patch centers, so we add 0.5 here
        full_cosa, full_sina = self.pos_enc.compute_axial_freqs(full_xyz + 0.5)

        # With fixed windows, sample tokens during both training and evaluation.
        idx, sampled_cu_seqlens, sampled_max_seqs = grids.sample_token_idx(
            full_cu_seqs[attn_key],
            full_max_seqs[attn_key],
            self.token_keep_ratio,
            sample_tokens=self.training or not self.adjust_patch,
        )

        cosa = full_cosa[idx]
        sina = full_sina[idx]
        feat = self.embed_to_token(
            x=full_feat[idx],
            context=full_feat,
            cu_seqlens_q=sampled_cu_seqlens,
            max_seqlen_q=sampled_max_seqs,
            cu_seqlens_k=full_cu_seqs[attn_key],
            max_seqlen_k=full_max_seqs[attn_key],
            cosa_q=cosa,
            sina_q=sina,
            cosa_k=full_cosa,
            sina_k=full_sina,
        )

        # Match attention windows to the reduced token count during training.
        patch_size = (
            int(self.patch_size * self.token_keep_ratio)
            if self.training and self.adjust_patch
            else self.patch_size
        )
        cu_seqs, max_seqs = grids.compute_cu_seqlens(full_batch_id[idx], patch_size)
        for i, blk in enumerate(self.blocks):
            attn = self.attn_types[i]
            blk_args = (feat, cosa, sina, cu_seqs[attn], max_seqs[attn])
            if self.use_checkpoint and self.training:
                feat = checkpoint(blk, *blk_args, use_reentrant=False)
            else:
                feat = blk(*blk_args)

        feat = self.reconstruct_from_token(
            x=full_feat,
            context=feat,
            cu_seqlens_q=full_cu_seqs[attn_key],
            max_seqlen_q=full_max_seqs[attn_key],
            cu_seqlens_k=sampled_cu_seqlens,
            max_seqlen_k=sampled_max_seqs,
            cosa_q=full_cosa,
            sina_q=full_sina,
            cosa_k=cosa,
            sina_k=sina,
        )

        return self.point_decode(feat, grids, grid_size)
