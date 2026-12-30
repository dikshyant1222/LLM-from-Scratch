import torch
import torch.nn as nn
import torch.nn.functional as F



class MultiHeadLatentAttention(nn.Module):
    """Simplified MLA: keys and values share one compressed (latent) cache.

    Unlike DeepSeek's version, the query is not compressed and there is
    no separate RoPE component.
    """

    def __init__(self, d_in, d_out, context_length, dropout,
                 num_heads, qkv_bias=False, latent_dim=None):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.context_length = context_length
        self.latent_dim = latent_dim if latent_dim is not None else max(16, d_out // 8)

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_DKV = nn.Linear(d_in, self.latent_dim, bias=qkv_bias)  # compress
        self.W_UK = nn.Linear(self.latent_dim, d_out, bias=False)     # key up-projection
        self.W_UV = nn.Linear(self.latent_dim, d_out, bias=False)     # value up-projection
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer("cache_storage", None, persistent=False)
        self.ptr_current_pos = 0

    def reset_cache(self):
        self.cache_storage = None
        self.ptr_current_pos = 0

    def _update_cache(self, c_kv_new):
        B, S, C = c_kv_new.shape
        cache = self.cache_storage

        if cache is None:
            cache = c_kv_new.new_empty(B, self.context_length, C)
            self.cache_storage = cache
        elif (cache.shape[0] != B or cache.device != c_kv_new.device
              or cache.dtype != c_kv_new.dtype):
            raise ValueError("Batch size, device or dtype changed. Call reset_cache() first.")

        start = self.ptr_current_pos
        end = start + S
        if end > self.context_length:
            raise ValueError("KV cache exceeds context length.")

        cache[:, start:end] = c_kv_new
        self.ptr_current_pos = end
        return cache[:, :end], start

    def forward(self, x, use_cache=False):
        B, S, _ = x.shape
        H, dh, C = self.num_heads, self.head_dim, self.latent_dim

        c_kv = self.W_DKV(x)                                   # [B, S, C]
        start = 0
        if use_cache:
            if torch.is_grad_enabled():
                raise RuntimeError("KV caching requires torch.no_grad() or inference_mode().")
            c_kv, start = self._update_cache(c_kv)
        elif S > self.context_length:
            raise ValueError("Input exceeds context length.")
        T = c_kv.shape[1]

        # Causal mask: a query cannot attend to later positions
        q_pos = torch.arange(start, start + S, device=x.device)
        k_pos = torch.arange(T, device=x.device)
        mask = q_pos[:, None] < k_pos[None, :]                 # [S, T]

        q = self.W_query(x).view(B, S, H, dh)
        W_uk = self.W_UK.weight.view(H, dh, C)
        W_uv = self.W_UV.weight.view(H, dh, C)

        q_latent = torch.einsum("bshk,hkc->bhsc", q, W_uk)     # [B, H, S, C]
        kv = c_kv.unsqueeze(1)                                 # [B, 1, T, C]

        scores = q_latent @ kv.transpose(-2, -1)               # [B, H, S, T]
        scores = scores.masked_fill(mask, float("-inf"))
        weights = self.dropout(F.softmax(scores / dh ** 0.5, dim=-1))

        context = weights @ kv                                 # [B, H, S, C]
        out = torch.einsum("bhsc,hkc->bshk", context, W_uv)
        return self.out_proj(out.reshape(B, S, self.d_out))

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)  # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec
