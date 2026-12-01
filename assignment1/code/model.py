"""Small decoder: pre-RMSNorm, RoPE, SwiGLU, tied embeddings and causal attention.

An educational PyTorch implementation, inspired by Karpathy's micro/nanoGPT and
CS336's component-based approach; not compatible with pretrained model weights.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from components import RMSNorm, rotate


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 128
    activation: str = "silu"

    def __post_init__(self):
        if min(self.vocab_size, self.context, self.layers, self.heads, self.width) < 1:
            raise ValueError("All model dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width must divide into heads with even head dimensions for RoPE")
        if self.activation not in ("silu", "gelu"):
            raise ValueError("Supported activations: silu, gelu")


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 1: causal attention. x is [B, T, C]; return [B, T, C].

        Project Q/K/V, split C into heads, apply rotate to Q and K,
        calculate scaled attention scores, mask future positions, normalize
        with softmax, combine values, merge heads and apply self.out.
        cos/sin contain positions up to the configured maximum context.
        See assignment.md for exact shapes, scaling and mask direction.
        """

        # B = batch size, T = sequence length (number of tokens), C = channel/embedding dimension, H = number of heads, D = head dimension
        B, T, C = x.shape # extract batch size, sequence length, and model width from input.
        qkv = self.qkv(x) # apply the provided linear projection (C->3C) at every token position.
        q, k, v = qkv.split(C, dim = -1) # split the last dimension (3C) into 3 tensors of width (C: query, key, value).

        D = C//self.heads
        q = q.view(B, T, self.heads, D).transpose(1, 2) # cimpute per-head channel width.
        k = k.view(B, T, self.heads, D).transpose(1, 2) # .view = split model width C into H heads each of width D.
        v = v.view(B, T, self.heads, D).transpose(1, 2) # .transpose = move heads before sequence length so attention math is easy: [B, T, H, D] -> [B, H, T, D]

        q = rotate(q, cos[:T], sin[:T])
        k = rotate(k, cos[:T], sin[:T])

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
        # k,transpose (12, -1): swaps key tensor's last two dims; [B, H, T, D] -> [B, H, D, T]
        # q@k.transpose(-2, -1): batched matrix multiply over last two dims; [B, H, T, D] @ [B, H, D, T] -> [B, H, T, T] and each [T, T] entry is a query-key dot product (tolen-to-token score).
        # /math.sqrt(D): scalde by head dimension to keep score magnitudes stable before softmax.

        future = torch.triu(torch.ones(T, T, device = x.device, dtype = torch.bool), diagonal = 1)
        # creates a [T, T] boolean mask where: True above main diagonal (j>i, future positions), False on and below diagonal (j<=i, allowed positions).
        scores = scores.masked_fill(future, float("-inf"))
        # broadcasts mask across [B, H, T, T] and replaces all forbitten future scores with -inf.

        weights = torch.softmax(scores.float(), dim = -1).to(v.dtype)
        # scores.float(): converts attention scores to float32 for numerically stable softmax.
        # torch.softmax(): normalises across key positions (T), turning each row into probabilities that sum to 1.
        # .to(v.dtype): casts attention weights back to same dtype as values tensor v (important for mixed precision consistency before matmul).

        y = weights @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        # y.transpose(1, 2):changes [B, H, T, D] -> [B, T, H, D] so sequence dimension is back in position 1.
        # .contiguous().view(B, T, C): flattens head and head-dim(H*D=C) to recover [B, T, C].
        y = self.out(y)
        # applies final output projection (C->C) across each token.
        return y

    def new_method(self, scores, future):
        scores = scores.masked_fill(future, float("-inf"))
        return scores
        # return attention output with same outer shape as input.

        


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = config.activation
        self.attn_norm, self.ffn_norm = RMSNorm(config.width), RMSNorm(config.width)
        self.attn = Attention(config)
        hidden = 64 * math.ceil((8 * config.width / 3) / 64)
        self.gate = nn.Linear(config.width, hidden, bias=False)
        self.up = nn.Linear(config.width, hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 2: connect the supplied layers into a transformer block.

        Normalize before each sublayer. Keep both residual connections.
        Use self.activation to select silu (baseline) or gelu (easy variant).
        See assignment.md for the gated feed-forward equation.
        """

        x = x + self.attn(self.attn_norm(x), cos, sin)
        h = self.ffn_norm(x)
        if self.activation == "silu":
            gated = F.silu(self.gate(h))
        else:
            gated = F.gelu(self.gate(h))
        x = x + self.down(gated * self.up(h))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        head_dim = config.width // config.heads
        angles = torch.outer(torch.arange(config.context).float(),
                             10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # Scale residual projections to keep initial residual updates small at depth.
        for block in self.blocks:
            for projection in (block.attn.out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))

    def forward(self, ids, targets=None):
        """TODO 3: token IDs -> logits and optional next-token loss.

        ids: integer [B, T], 1 <= T <= context.
        targets: optional integer [B, T]; -100 means ignore this target.
        Return (logits [B, T, vocab_size], scalar loss or None).
        Use the blocks, final RMSNorm and tied embedding/output weights.
        The caller already shifts the targets; do not shift them again.
        """
        
        if ids.ndim != 2:
            raise ValueError("ids must be a 2D tensor [B, T]")
        B, T = ids.shape
        if not (1 <= T <= self.config.context):
            raise ValueError ("Sequence length T must satisfy 1 <= T <= context")
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = self.norm(x)

        logits = F.linear(x, self.embedding.weight)
        if targets is None:
            return logits, None
        if targets.shape != (B, T):
            raise ValueError ("targets must have shape [B, T] matching ids")
        
        loss = F.cross_entropy(
            logits.float().reshape (B * T, self.config.vocab_size), targets.reshape(B *T), ignore_index = -100,)
        return logits, loss
            

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8, top_k=40, stop=None):
        if not ids or count < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Need a nonempty prompt and nonnegative sampling arguments")
        self.eval()
        tokens = torch.tensor([ids], device=self.embedding.weight.device)
        for _ in range(count):
            logits = self(tokens[:, -self.config.context:])[0][:, -1].float()
            if temperature == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    cutoff = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                next_id = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, next_id), dim=1)
            if next_id.item() == stop:
                break
        return tokens[0].tolist()
