import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length ,dropout, num_heads, qkv_bias=False, latent_dim=None):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.latent_dim = latent_dim if latent_dim is not None else max(16, d_out // 8)

        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_DKV = nn.Linear(d_in, self.latent_dim, bias=False)
        self.W_UK = nn.Linear(self.latent_dim, d_out, bias=False)
        self.W_UV = nn.Linear(self.latent_dim, d_out, bias=False)
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer("cache_c_kv", None, persistent=False)
        self.ptr_current_pos = 0

    def reset_cache(self):
        self.cache_c_kv = None
        self.ptr_current_pos = 0

    def forward(self, x, use_cache=True):
        B, S, D = x.shape
        H, dh, C = self.num_heads, self.head_dim, self.latent_dim

        c_kv_new = self.W_DKV(x)

        if use_cache:
            if self.cache_c_kv is None:
                c_kv = c_kv_new
            else:
                c_kv = torch.cat([self.cache_c_kv, c_kv_new], dim=1)
            self.cache_c_kv = c_kv
        else:
            c_kv = c_kv_new

        num_tokens_Q = S
        num_tokens_K = c_kv.shape[1]
        if use_cache:
            q_pos = torch.arange(
                self.ptr_current_pos,
                self.ptr_current_pos + num_tokens_Q,
                device=x.device,
                dtype=torch.long,
            )
            self.ptr_current_pos += num_tokens_Q
        else:
            q_pos = torch.arange(num_tokens_Q, device=x.device, dtype=torch.long)
            self.ptr_current_pos = 0

        k_pos = torch.arange(num_tokens_K, device=x.device, dtype=torch.long)
        mask_bool = q_pos.unsqueeze(-1) < k_pos.unsqueeze(0)

        W_q_h = self.W_query.weight.view(H, dh, D)
        W_uk_h = self.W_UK.weight.view(H, dh, C)
        W_uv_h = self.W_UV.weight.view(H, dh, C)
        W_o_h = self.out_proj.weight.view(D, H, dh)

        head_outputs = []
        for h in range(H):
            W_qk_abs = W_q_h[h].T @ W_uk_h[h]
            scores = (x @ W_qk_abs) @ c_kv.transpose(-2, -1)
            scores.masked_fill_(mask_bool, -torch.inf)

            weights = F.softmax(scores / (dh ** 0.5), dim=-1)
            weights = self.dropout(weights)

            W_vo_abs = W_uv_h[h].T @ W_o_h[:, h, :].T
            head_out = (weights @ c_kv) @ W_vo_abs
            head_outputs.append(head_out)

        return sum(head_outputs)
