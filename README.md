# LLM from Scratch

Educational PyTorch implementations of GPT-2-style and Llama/TinyLlama-style language models. The repository focuses on model architecture and the reasoning behind each design choice rather than hiding the implementation behind a high-level model API.

## Model implementations

| File | Purpose |
| --- | --- |
| `GPT.ipynb` | GPT-2-style decoder-only model: causal multi-head attention, learned token and absolute position embeddings, LayerNorm, GELU feed-forward layers, training, generation, and loading official GPT-2 weights. |
| `LLama.ipynb` | TinyLlama/Llama-style decoder-only model: RMSNorm, RoPE, grouped-query attention (GQA), SwiGLU, custom weight mapping, Hugging Face tokenizer loading, and text generation. |
| `attention_mechanism.py` | Standard `MultiHeadAttention` for the GPT-2 path and the experimental `MultiHeadLatentAttention` (MLA) implementation. |
| `llm_architecture.py` | GPT-style building blocks, tokenization helpers, generation (including incremental caching), cross-entropy loss, training/evaluation loops, and GPT-2 weight-loading helpers. This branch wires `GPTModel` to simplified MLA attention. |
| `Building_LLM.py` | Next-token prediction dataset and `DataLoader` utilities using the GPT-2 `tiktoken` encoding and configurable context length/stride. |
| `gpt_download.py` | Downloads and loads OpenAI GPT-2 TensorFlow checkpoints, with fallback hosts, for the GPT-2 notebook. |
| `requirements.txt` | Python package requirements; `python_environment_check.py` checks the installation against them. |

## Architecture and component choices

Both notebooks use a decoder-only causal transformer: a causal mask prevents each token from attending to future tokens, and training minimizes next-token cross-entropy loss.

- **Why decoder-only:** one objective supports autoregressive generation and is the shared foundation of GPT and Llama.
- **Tradeoff:** encoder or encoder-decoder architectures can better fit some non-generative tasks, but add complexity that is unnecessary for these models.

### GPT-2 path (`GPT.ipynb`)

| Component | Choice | Why |
| --- | --- | --- |
| Tokenization | GPT-2 BPE via `tiktoken` | Matches GPT-2's 50,257-token vocabulary and official checkpoints. |
| Position information | Learned absolute position embeddings | Simple and directly compatible with GPT-2 weights; context length is fixed by the embedding table. |
| Normalization | LayerNorm | Matches GPT-2 and stabilizes activations. RMSNorm is cheaper but would not preserve GPT-2 parameter compatibility. |
| Feed-forward block | Linear -> GELU -> Linear, 4x expansion | Standard GPT-2 MLP with a smooth activation. SwiGLU is more modern but changes the checkpoint layout. |
| Attention | Full causal multi-head self-attention | Each query head has its own key/value projections. It is easy to inspect and matches GPT-2, though it stores more KV state than GQA or MLA. |
| Pretrained weights | Official GPT-2 checkpoints through `gpt_download.py` | Tests the hand-built architecture with real pretrained parameters instead of random initialization only. |
| Optimizer | AdamW | Standard transformer optimizer with decoupled weight decay. |

### TinyLlama/Llama path (`LLama.ipynb`)

Configuration: 32,000-token vocabulary, 2,048-token context, 2,048 embedding dimensions, 32 query heads, 4 KV heads, 22 layers, and 5,632 hidden width.

| Component | Choice | Why |
| --- | --- | --- |
| Tokenizer | Hugging Face `AutoTokenizer` for the TinyLlama checkpoint | Produces token IDs that match the pretrained embedding and output layers. |
| Normalization | RMSNorm | Avoids mean-centering and a learned shift, reducing operations versus LayerNorm while matching Llama checkpoints. |
| Position information | Rotary position embeddings (RoPE) | Encodes relative position through rotations and needs no learned position table. This is more flexible for relative ordering than absolute embeddings, with extra rotary computation. |
| Attention | Grouped-query attention with 32 query heads and 4 KV heads | Each KV head serves 8 query heads. This cuts KV projections/cache size by 8x versus full MHA at the same width and retains more capacity than multi-query attention with a single KV head. It also matches TinyLlama's checkpoint shape. |
| Feed-forward block | SwiGLU: `SiLU(gate(x)) * up(x)` followed by a down projection | Gated multiplication gives richer feature interaction and matches TinyLlama's `gate_proj`, `up_proj`, and `down_proj` weights. It uses three projections instead of the two in a basic GELU MLP. |
| Bias terms | Disabled in linear layers | Reduces parameters and matches the pretrained Llama layout. |
| Pretrained weights | `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` loaded from `model.safetensors` | Enables meaningful generation without pretraining 1.1B parameters from scratch. Safetensors avoids pickled checkpoints, and tensors are mapped into the custom modules manually. |
| Numeric type | `float32` in the notebook config | Prioritizes local compatibility over memory efficiency; it requires more RAM than fp16 or bf16. |
| Sampling | Top-k (`k=50`) plus temperature (`0.7`) | Filters the unlikely long tail while keeping some variation. Temperature `0` gives deterministic greedy decoding. |

The Llama notebook downloads about 4.4 GB of weights into `TinyLlama-1.1B/`, which is excluded from git.

### Latent-attention experiment

`MultiHeadLatentAttention` stores one compressed latent vector per token instead of separate full key and value vectors:

- `W_DKV` compresses the token representation, while `W_UK` and `W_UV` up-project it for attention.
- For the 768-dimensional GPT configuration, the default latent width is 96. A full MHA cache stores 768 key values and 768 value values per token, so the latent cache is 16x smaller in that configuration.
- **Why MLA:** it explores more aggressive KV-cache compression for long contexts. GQA is simpler and checkpoint-compatible for `LLama.ipynb`, so that path uses GQA; full MHA is retained for GPT-2 compatibility.
- **Limitation:** this is not the complete DeepSeek MLA. Queries are not compressed and there is no decoupled RoPE branch. It is an educational variant and is not parameter-compatible with standard GPT-2 checkpoints.

The incremental cache in `llm_architecture.py` is inference-only and requires `torch.no_grad()` or `torch.inference_mode()`.

## Getting started

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

`LLama.ipynb` also needs:

```powershell
pip install transformers huggingface_hub safetensors
```

Open `GPT.ipynb` first for the GPT-2 architecture, then `LLama.ipynb` for the TinyLlama-style architecture. The Llama notebook requires internet access for the first weight download, several gigabytes of disk space, and enough RAM for a 1.1B-parameter `float32` model; CUDA is strongly preferred.

Optional environment verification:

```powershell
python python_environment_check.py
```

## Ignored artifacts

Generated weights (`*.pth`, `*.pt`, `*.ckpt`, `*.safetensors`) and downloaded checkpoint directories (`gpt2/`, `TinyLlama-1.1B/`) are intentionally ignored. No API keys or credentials are required by the model code.
