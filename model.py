import torch
from torch import nn


IMAGE_SIZE = 512
PATCH_SIZE = 32
MODEL_SIZES = {
    # Embedding width, attention heads, expert hidden width, number of experts.
    "tiny": (96, 4, 128, 4),
    "100m": (256, 8, 3008, 64),
}


class SparseMoE(nn.Module):
    def __init__(self, width: int, hidden_width: int, num_experts: int):
        super().__init__()
        self.router = nn.Linear(width, num_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, hidden_width), nn.GELU(),
                          nn.Linear(hidden_width, width))
            for _ in range(num_experts)
        )

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = tokens.flatten(0, 1)
        probabilities = self.router(flat).softmax(dim=-1, dtype=torch.float32)
        gates, routes = probabilities.max(dim=-1)
        counts = routes.new_zeros(len(self.experts))
        counts.scatter_add_(0, routes, torch.ones_like(routes))
        order = routes.argsort()
        grouped_tokens = flat.index_select(0, order).split(counts.tolist())
        grouped_output = torch.cat([
            expert(group) for expert, group in zip(self.experts, grouped_tokens)
            if group.size(0) > 0
        ])
        grouped_gates = gates.index_select(0, order).unsqueeze(-1)
        output = torch.empty_like(flat).index_copy(
            0, order, (grouped_output * grouped_gates).to(flat.dtype)
        )

        # Switch-style balancing: hard assignment frequencies, soft gradient.
        fractions = counts / flat.size(0)
        balance_loss = len(self.experts) * (fractions * probabilities.mean(dim=0)).sum()
        return output.reshape_as(tokens), balance_loss


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, hidden_width: int, num_experts: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.moe_norm = nn.LayerNorm(width)
        self.moe = SparseMoE(width, hidden_width, num_experts)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self.attention_norm(tokens)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + attended
        expert_output, balance_loss = self.moe(self.moe_norm(tokens))
        return tokens + expert_output, balance_loss


class VisionLoopedMoETransformer(nn.Module):
    def __init__(self, num_classes: int, loops: int = 3, model_size: str = "tiny"):
        super().__init__()
        if num_classes < 1 or loops < 1:
            raise ValueError("num_classes and loops must be positive")
        width, heads, hidden_width, num_experts = MODEL_SIZES[model_size]
        stem_stride = 4
        patch_stride = PATCH_SIZE // stem_stride
        self.loops = loops
        self.patch_embedding = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=stem_stride, stride=stem_stride),
            nn.GELU(),
            nn.Conv2d(16, width, kernel_size=patch_stride, stride=patch_stride),
        )
        num_tokens = (IMAGE_SIZE // PATCH_SIZE) ** 2 + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.empty(1, num_tokens, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.block = TransformerBlock(width, heads, hidden_width, num_experts)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, num_classes)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if images.ndim != 4 or images.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Expected image shape [batch, 3, {IMAGE_SIZE}, {IMAGE_SIZE}]")
        patches = self.patch_embedding(images).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls_token.expand(images.size(0), -1, -1), patches), dim=1)
        tokens = tokens + self.position
        balance_losses = []
        for _ in range(self.loops):
            tokens, balance_loss = self.block(tokens)
            balance_losses.append(balance_loss)
        logits = self.head(self.norm(tokens[:, 0]))
        return logits, torch.stack(balance_losses).mean()
