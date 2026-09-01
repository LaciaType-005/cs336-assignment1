import torch
from torch import nn
import math
from einops import rearrange, einsum
from jaxtyping import Bool, Float, Int
from torch import Tensor


class my_Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.d_in = in_features
        self.d_out = out_features
        sigma = math.sqrt(2 / (in_features + out_features))
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(
                torch.empty((out_features, in_features), dtype=dtype, device=device),
                0,
                sigma,
                -3 * sigma,
                3 * sigma,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... in, out in -> ... out")
        # return x @ rearrange(self.weight, "out in -> in out")


class my_embedding(nn.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        weight: Tensor | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.vocab_size = num_embeddings
        self.d_model = embedding_dim
        if weight == None:
            self.weight = nn.Parameter(
                nn.init.trunc_normal_(
                    torch.empty(
                        (num_embeddings, embedding_dim), device=device, dtype=dtype
                    ),
                    0,
                    1,
                    -3,
                    3,
                )
            )
        else:
            self.weight = nn.Parameter(weight)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        *,
        weight: Tensor | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        if weight == None:
            self.weight = nn.Parameter(torch.ones(d_model))
        else:
            self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt((torch.square(x).mean(dim=-1, keepdim=True)) + self.eps)
        result = x / rms * self.weight
        return result.to(in_dtype)


class SwiGLU(nn.Module):
    def __init__(
        self, w1_weight: torch.Tensor, w2_weight: torch.Tensor, w3_weight: torch.Tensor
    ):
        super().__init__()
        self.w1_weight = nn.Parameter(w1_weight)
        self.w2_weight = nn.Parameter(w2_weight)
        self.w3_weight = nn.Parameter(w3_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = einsum(x, self.w1_weight, "... d_model, d_ff d_model -> ... d_ff")
        SiLU = y * torch.sigmoid(y)
        return einsum(
            self.w2_weight,
            SiLU * einsum(x, self.w3_weight, "... d_model, d_ff d_model -> ... d_ff"),
            "d_model d_ff, ... d_ff -> ... d_model",
        )


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        theta_table = torch.arange(self.max_seq_len).unsqueeze(1) / self.theta ** (
            (2 * torch.arange(1, self.d_k // 2 + 1) - 2) / self.d_k
        )
        self.cos = torch.cos(theta_table)
        self.sin = torch.sin(theta_table)
        self.register_buffer("cos_table", self.cos, persistent=False)
        self.register_buffer("sin_table", self.sin, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor):
        # x = x.reshape(*x.shape[:-1], self.d_k // 2, 2)
        # theta_tensor = token_positions.unsqueeze(-1) / self.theta ** (
        #    (2 * torch.arange(1, self.d_k // 2 + 1) - 2) / self.d_k
        # )
        ## (seq_len, d_k / 2)
        # cos_theta = torch.cos(theta_tensor)
        # sin_theta = torch.sin(theta_tensor)
        # x[..., 0], x[..., 1] = (
        #    x[..., 0] * cos_theta - x[..., 1] * sin_theta,
        #    x[..., 0] * sin_theta + x[..., 1] * cos_theta,
        # )
        # return x.reshape(*x.shape[:-2], self.d_k)
        x = x.reshape(*x.shape[:-1], self.d_k // 2, 2)
        cos_theta = self.cos_table[token_positions]  # (..., seq_len, d_k // 2)
        sin_theta = self.sin_table[token_positions]
        x_rot = torch.stack(
            [
                x[..., 0] * cos_theta - x[..., 1] * sin_theta,
                x[..., 0] * sin_theta + x[..., 1] * cos_theta,
            ],
            -1,
        )
        return x_rot.reshape(*x.shape[:-2], self.d_k)


def softmax(x: torch.Tensor, dim: int):
    c, _ = torch.max(x, dim=dim, keepdim=True)
    x = torch.exp(x - c)
    denom = torch.sum(x, dim=dim, keepdim=True)
    result = x / denom
    return result


def scaled_dot_product_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None
):
    d_k = Q.shape[-1]
    attention = einsum(Q, K, "... q d, ... k d -> ... q k") / math.sqrt(d_k)
    if mask != None:
        # attention[..., 0 : mask.shape[-2], 0 : mask.shape[-1]][~mask] = -torch.inf
        # attention[...,0:mask.shape[-2],0:mask.shape[-1]]=torch.where(~mask,-torch.inf,attention[...,0:mask.shape[-2],0:mask.shape[-1]])
        attention = torch.where(mask, attention, -torch.inf)
    attention = softmax(attention, -1)
    return attention @ V


class multihead_attention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        q: Float[Tensor, " d_model d_model"],
        k: Float[Tensor, " d_model d_model"],
        v: Float[Tensor, " d_model d_model"],
        o: Float[Tensor, " d_model d_model"],
        theta: float | None = None,
        # token_positions: Int[Tensor, " ... sequence_length"] | None = None,
        max_seq_len: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.q = nn.Parameter(q)
        self.k = nn.Parameter(k)
        self.v = nn.Parameter(v)
        self.o = nn.Parameter(o)
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = self.d_model // self.num_heads
        self.theta = theta
        # self.token_positions = token_positions
        self.max_seq_len = max_seq_len

    def forward(
        self,
        in_features: Float[Tensor, " ... sequence_length d_model"],
        token_positions: Int[Tensor, " ... sequence_length"] | None = None,
    ):
        seq_len = in_features.shape[-2]
        multihead_q = in_features @ self.q.mT
        multihead_k = in_features @ self.k.mT
        multihead_v = in_features @ self.v.mT
        multihead_q = multihead_q.reshape(
            *multihead_q.shape[:-1], self.num_heads, self.d_k
        )
        multihead_k = multihead_k.reshape(
            *multihead_k.shape[:-1], self.num_heads, self.d_k
        )
        multihead_v = multihead_v.reshape(
            *multihead_v.shape[:-1], self.num_heads, self.d_k
        )
        # multihead_q.shape = (..., num_heads, seq_len, d_k)
        multihead_q = multihead_q.transpose(-2, -3)
        multihead_k = multihead_k.transpose(-2, -3)
        multihead_v = multihead_v.transpose(-2, -3)
        if self.theta != None:
            rope = RoPE(self.theta, self.d_k, self.max_seq_len)
            multihead_q = rope.forward(multihead_q, token_positions)
            multihead_k = rope.forward(multihead_k, token_positions)
        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=bool))
        # (..., num_heads, seq_len, d_v)
        scaled_dot_product_atten = scaled_dot_product_attention(
            multihead_q, multihead_k, multihead_v, mask
        )
        scaled_dot_product_atten = rearrange(
            scaled_dot_product_atten, "... heads seq_len d_k -> ... seq_len (heads d_k)"
        )
        return scaled_dot_product_atten @ self.o.mT


def multihead_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
):
    d_k = d_model // num_heads
    attention_rope = multihead_attention(
        d_model,
        num_heads,
        q_proj_weight,
        k_proj_weight,
        v_proj_weight,
        o_proj_weight,
        theta=theta,
        max_seq_len=max_seq_len,
    )
    return attention_rope.forward(in_features, token_positions)


class transformer_block(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        weights: dict[str, Tensor],
        layer_idx: int | None = None,
    ):
        super().__init__()
        if layer_idx != None:
            prefix = f"layers.{layer_idx}."
        else:
            prefix = ""
        self.weights = weights
        self.ffn = SwiGLU(
            self.weights[prefix + "ffn.w1.weight"],
            self.weights[prefix + "ffn.w2.weight"],
            self.weights[prefix + "ffn.w3.weight"],
        )

        self.MHA = multihead_attention(
            d_model,
            num_heads,
            self.weights[prefix + "attn.q_proj.weight"],
            self.weights[prefix + "attn.k_proj.weight"],
            self.weights[prefix + "attn.v_proj.weight"],
            self.weights[prefix + "attn.output_proj.weight"],
            theta,
            # self.token_positions,
            max_seq_len,
        )
        self.rmsnorm_first = RMSNorm(d_model, weight=weights[prefix + "ln1.weight"])
        self.rmsnorm_second = RMSNorm(d_model, weight=weights[prefix + "ln2.weight"])

    def forward(
        self,
        in_features: Float[Tensor, " batch sequence_length d_model"],
        token_positions: Tensor | None = None,
    ):
        seq_len = in_features.shape[-2]
        if token_positions == None:
            token_positions = torch.arange(seq_len).expand(in_features.shape[0], -1)
        y = in_features + self.MHA.forward(
            self.rmsnorm_first.forward(in_features), token_positions
        )
        z = y + self.ffn.forward(self.rmsnorm_second.forward(y))
        return z


class transformer_LM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        weights: dict[str, Tensor],
    ):
        super().__init__()
        self.num_layers = num_layers
        self.embedding = my_embedding(
            vocab_size, d_model, weights["token_embeddings.weight"]
        )
        self.transformer_blks = [
            transformer_block(
                d_model,
                num_heads,
                d_ff,
                context_length,
                rope_theta,
                weights,
                layer_idx=i,
            )
            for i in range(num_layers)
        ]
        self.rmsnorm_final = RMSNorm(d_model, weight=weights["ln_final.weight"])
        self.output_embedding = my_embedding(
            vocab_size, d_model, weights["lm_head.weight"]
        )

    def forward(self, in_indices: Int[Tensor, " batch_size sequence_length"]):
        out_features = self.embedding.forward(in_indices)
        for i in range(self.num_layers):
            out_features = self.transformer_blks[i].forward(out_features)
        return (
            self.rmsnorm_final.forward(out_features) @ self.output_embedding.weight.mT
        )


torch.Tensor()
