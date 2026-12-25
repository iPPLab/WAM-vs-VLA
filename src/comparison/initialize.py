import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-06):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps


class WanAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        width = c.num_heads * c.attn_head_dim
        self.q, self.k, self.v = (nn.Linear(c.hidden_dim, width) for _ in range(3))
        self.o = nn.Linear(width, c.hidden_dim)
        self.norm_q, self.norm_k = (RMSNorm(width, c.eps), RMSNorm(width, c.eps))


class ActionBlock(nn.Module):
    def __init__(self, c, cross_attention=True):
        super().__init__()
        self.self_attn = WanAttention(c)
        if cross_attention:
            self.cross_attn = WanAttention(c)
        self.norm1 = nn.LayerNorm(c.hidden_dim, eps=c.eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(c.hidden_dim, eps=c.eps, elementwise_affine=False)
        if cross_attention:
            self.norm3 = nn.LayerNorm(c.hidden_dim, eps=c.eps)
        self.cross_attention = cross_attention
        self.ffn = nn.Sequential(
            nn.Linear(c.hidden_dim, c.ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(c.ffn_dim, c.hidden_dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, c.hidden_dim) / c.hidden_dim**0.5)


class ActionDiT(nn.Module):
    def __init__(self, c, action_dim, cross_attention=True):
        super().__init__()
        self.c = c
        self.action_encoder = nn.Linear(action_dim, c.hidden_dim)
        if cross_attention:
            self.text_embedding = nn.Sequential(
                nn.Linear(c.text_dim, c.hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(c.hidden_dim, c.hidden_dim),
            )
        self.time_embedding = nn.Sequential(
            nn.Linear(c.freq_dim, c.hidden_dim), nn.SiLU(), nn.Linear(c.hidden_dim, c.hidden_dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(c.hidden_dim, 6 * c.hidden_dim))
        self.blocks = nn.ModuleList([ActionBlock(c, cross_attention) for _ in range(c.num_layers)])
        self.head = nn.Linear(c.hidden_dim, action_dim)


def initialize_expert(action, action_dim, ca, state_dim, state_width, seed, head):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        expert = ActionDiT(action, action_dim, cross_attention=ca)
        state = nn.Linear(state_dim, state_width)
        with torch.no_grad():
            expert.head.weight.mul_(head["weight_scale"])
            if head["zero_bias"]:
                expert.head.bias.zero_()
        return (expert.state_dict(), state.state_dict())
