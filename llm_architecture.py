#implementing parts of GPT Transformer
import torch
import torch.nn as nn
import tiktoken

device = 'cuda' if torch.cuda.is_available() else 'cpu'
device


GPT_CONFIG_124M = {
    "vocab_size": 50257,    # Vocabulary size
    "context_length":256, # Context length
    "emb_dim": 768,         # Embedding dimension
    "n_heads": 12,          # Number of attention heads
    "n_layers": 12,         # Number of layers
    "drop_rate": 0.1,       # Dropout rate
    "qkv_bias": False       # Query-Key-Value bias
}


class LayerNorm(nn.Module):
    def __init__(self,emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self,x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x-mean)/torch.sqrt(var+self.eps)
        return self.scale * norm_x + self.shift

class FeedForward(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.layers=  nn.Sequential(
            nn.Linear(cfg['emb_dim'], 4*cfg['emb_dim']), 
            nn.GELU(),
            nn.Linear(4*cfg['emb_dim'],cfg['emb_dim'])

        )

    def forward(self,x):
        return self.layers(x)


from attention_mechanism import  MultiHeadLatentAttention


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadLatentAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"], 
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim']) 
        self.dropout = nn.Dropout(cfg['drop_rate'])

    def forward(self, x, use_cache=False):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, use_cache=use_cache)
        x = self.dropout(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.dropout(x)
        x = x + shortcut
        return x
        
    


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_emb = nn.Embedding(cfg['context_length'], cfg['emb_dim'])
        self.drop_emb = nn.Dropout(cfg['drop_rate'])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg['n_layers']) ]
        )

        self.norm = LayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )  #maps emb dim to final vocabsize for probability softmax


    def forward(self, input, use_cache=False):
        batch_size, input_len = input.shape
    
        if use_cache:
            start_pos = self.trf_blocks[0].att.ptr_current_pos
        else:
            start_pos = 0
    
        tok_embeds = self.tok_emb(input)
    
        pos = torch.arange(
            start_pos,
            start_pos + input_len,
            device=input.device
        )
    
        pos_embeds = self.pos_emb(pos)
    
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
    
        for block in self.trf_blocks:
            x = block(x, use_cache=use_cache)
    
        x = self.norm(x)
        logits = self.out_head(x)
    
        return logits

    def reset_kv_cache(self):
        for blk in self.trf_blocks:
            blk.att.reset_cache()


import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")


import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")



def text_to_ids(text, tokenizer=tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded, device=device)
    encoded_tensor = encoded_tensor.unsqueeze(0) # added batch dimension
    return encoded_tensor 


def ids_to_text(token_ids, tokenizer=tokenizer):
    decoded = tokenizer.decode(token_ids.squeeze(0).tolist())
    return decoded


def generate_text(model, ids, max_new_tokens, context_size,use_cache=True, topK=None, temp=0.0):



    model.eval()
    model_limit = model.pos_emb.num_embeddings
    ctx_len = min(context_size or model_limit, model_limit)

    def sample_next(logits):
        if topK is not None:
            top_logits, _ = torch.topk(logits, topK)
            logits = torch.where(
                logits < top_logits[:, -1],
                torch.tensor(float('-inf'), device=logits.device),
                logits
            )
        if temp > 0.00:
            logits = logits / temp
            probas = torch.softmax(logits, dim=-1)
            return torch.multinomial(probas, num_samples=1)
        return torch.argmax(logits, dim=-1, keepdim=True)

    with torch.no_grad():
        if use_cache:
            model.reset_kv_cache()
            logits = model(ids[:, -ctx_len:], use_cache=True)

            for step in range(max_new_tokens):
                next_ids = sample_next(logits[:, -1, :])
                ids = torch.cat((ids, next_ids), dim=-1)

                if step + 1 < max_new_tokens:
                    if model.trf_blocks[0].att.ptr_current_pos < ctx_len:
                        logits = model(next_ids, use_cache=True)
                    else:
                        # Cache is full: rebuild it from the sliding context window.
                        model.reset_kv_cache()
                        logits = model(ids[:, -ctx_len:], use_cache=True)
        else:
            for _ in range(max_new_tokens):
                logits = model(ids[:, -ctx_len:])
                next_ids = sample_next(logits[:, -1, :])
                ids = torch.cat((ids, next_ids), dim=-1)

    return ids


#next implement a utility function to calculate the cross-entropy of a given batch



def calc_loss_batch(input_batch, target_batch, model, device):
     input_batch, target_batch = input_batch.to(device), target_batch.to(device)
     logits = model(input_batch)
     loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), target_batch.flatten())
     return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss= 0
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches= min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break

    return total_loss / num_batches


def train_model_simple(model, train_loader, val_loader,optimizer, device, num_epochs, eval_freq, eval_iter, start_context, tokenizer):


    train_losses, val_losses, track_tokens_seen= [], [], []
    tokens_seen, global_step = 0 , -1


    for epoch in range(num_epochs):
        model.train() #setting mode to training mode

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward() #calc loss gradients
            optimizer.step() #Update model weights using loss gradients
            tokens_seen += input_batch.numel()
            global_step +=1 


            if global_step % eval_freq == 0 :
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device , eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(
            model, tokenizer, device, start_context
        )
    return train_losses, val_losses, track_tokens_seen

def evaluate_model(model, train_loader, val_loader, device , eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss= calc_loss_loader(train_loader, model, device, num_batches = eval_iter)
        val_loss= calc_loss_loader(val_loader, model, device, num_batches = eval_iter)
    model.train()
    return train_loss, val_loss

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text(
            model, ids= encoded, max_new_tokens=50, context_size =context_size
        )
        decoded_text = ids_to_text(token_ids, tokenizer)
        print(decoded_text.replace('\n', " "))
    model.train()


model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

# Copy the base configuration and update with specific model settings
model_name = "gpt2-small (124M)"  # Example model name
NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(model_configs[model_name])
NEW_CONFIG.update({"context_length": 1024, "qkv_bias": True})


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


import numpy as np

def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params['wpe'])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params['wte'])
    
    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight, 
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias, 
            params["blocks"][b]["attn"]["c_proj"]["b"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight, 
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias, 
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight, 
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias, 
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale, 
            params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift, 
            params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale, 
            params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift, 
            params["blocks"][b]["ln_2"]["b"])

    gpt.norm.scale = assign(gpt.norm.scale, params["g"])
    gpt.norm.shift = assign(gpt.norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])


if __name__ == "__main__":
    #testing the config 


    x = torch.rand(2, 6, 768, device=device)
    transformer_block = TransformerBlock(GPT_CONFIG_124M).to(device)
    output = transformer_block(x)

    print(output.shape), x.shape


    batch = []

    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"

    batch.append(torch.tensor(tokenizer.encode(txt1), device=device))
    batch.append(torch.tensor(tokenizer.encode(txt2), device=device))
    batch = torch.stack(batch, dim=0)

    # Token IDs must go through GPTModel's embedding layer before LayerNorm.
    model = GPTModel(GPT_CONFIG_124M).to(device)
    out = model(batch)
    out.shape


    model.eval();


    import os
    import requests

    filepath="the-verdict.txt"
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"

    if not os.path.exists(filepath):
        response = requests.get(url)
        text_data = response.text
        with open(filepath, "w") as f:
            f.write(text_data)
    else:
        with open(filepath, "r") as f:
            text_data = f.read()

    print(text_data[:99])


    from Building_LLM import create_dataloader_v1


    train_ratio = 0.7

    split = int(train_ratio * len(text_data))
    train_data = text_data[:split]
    val_data = text_data[split:]


    train_loader = create_dataloader_v1(
        train_data,
        batch_size = 2,
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader_v1(
        val_data,
        batch_size=2,
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    total_tokens = len(tokenizer.encode(text_data))

    if total_tokens * split < GPT_CONFIG_124M['context_length']:
        print('NOT ENOUGH TOKENS< REDUCE CNTEXT LENGTH OR INCREASE TRAINING RATIO')

    if total_tokens * (1-train_ratio) < GPT_CONFIG_124M["context_length"]:
        print("Not enough tokens for the validation loader. "
              "Try to lower the `GPT_CONFIG_124M['context_length']` or "
              "decrease the `training_ratio`")


    for x, y in train_loader:
        print(x.shape, y.shape)

    print('\nVal loader:')
    for x, y in val_loader:
        print(x.shape, y.shape)


    model.to(device);


    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device)  
        val_loss = calc_loss_loader(val_loader,model, device)


    print("Training loss:", train_loss)
    print("Validation loss:", val_loss)


    #Actually training the model:
    model = GPTModel(GPT_CONFIG_124M).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

    train_losses, val_losses, tokens_seen =  train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=20, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", tokenizer=tokenizer
    )


    token_ids = generate_text(
        model = model,
        ids =text_to_ids("Kukur", tokenizer),
        max_new_tokens=20,
        context_size=GPT_CONFIG_124M["context_length"],
       
    )

    print("output: \n", ids_to_text(token_ids, tokenizer))


    model_v1 = GPTModel(GPT_CONFIG_124M)

    model_v1.load_state_dict(torch.load("model_v1.pth", map_location = device))


    from gpt_download import download_and_load_gpt2

    settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")



    gpt = GPTModel(NEW_CONFIG)
    gpt.eval();


        
    load_weights_into_gpt(gpt, params)
    gpt.to(device);


    torch.manual_seed(123)

    token_ids = generate_text(
        model=gpt,
        ids=text_to_ids("Every effort moves you", tokenizer).to(device),
        max_new_tokens=50,
        context_size=NEW_CONFIG["context_length"],
        topK=50,
        temp=2

    )

    print("Output text:\n", ids_to_text(token_ids, tokenizer))
