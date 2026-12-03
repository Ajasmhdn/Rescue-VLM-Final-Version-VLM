import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_TOKENS = 64     # more visual tokens = richer grounding
LLM_DIM    = 1536   # Qwen2-1.5B hidden size
CLIP_DIM   = 1536   # 512 pre + 512 post + 512 diff


class MultimodalProjectorV3(nn.Module):

    def __init__(
        self,
        input_dim:  int = CLIP_DIM,
        hidden_dim: int = 2560,
        output_dim: int = LLM_DIM,
        num_tokens: int = NUM_TOKENS,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.output_dim = output_dim

        # Input norm BEFORE any linear (critical for training stability)
        self.input_norm = nn.LayerNorm(input_dim)

        # Two-layer MLP with mid-point norm
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_tokens * output_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 1536)  — cat([pre_feat, post_feat, post_feat - pre_feat])
        Returns:
            (B, 64, 1536)  — visual token sequence for LLM input
        """
        if x.dim() != 2 or x.shape[1] != CLIP_DIM:
            raise ValueError(
                f"Expected (B, {CLIP_DIM}), got {tuple(x.shape)}. "
                f"Fuse as torch.cat([pre, post, post-pre], dim=1) before calling."
            )
        B = x.shape[0]
        x = self.input_norm(x)                          # normalise before first linear
        x = self.net(x)                                 # (B, 64 * 1536)
        x = x.reshape(B, self.num_tokens, self.output_dim)
        return x




FEAT_DIM = 512   # OpenCLIP ViT-B/16 image embedding size


class ModalityAdapter(nn.Module):
    """A(h) = W h + b,   R^512 -> R^512,   identity-initialised."""

    def __init__(self, dim: int = FEAT_DIM):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h)


class CrossSensorAlignment(nn.Module):
    """
    Holds the optical adapter A_opt and the SAR adapter A_sar.

    forward(h_pre, h_post, is_sar) -> (F~pre, F~post), each (B, 512),
    L2-normalised.
      h_pre  : (B, 512)  CLIP feature of the pre-disaster optical image
      h_post : (B, 512)  CLIP feature of the post-disaster image
      is_sar : BoolTensor (B,)  True where the post image is SAR
    """

    def __init__(self, dim: int = FEAT_DIM):
        super().__init__()
        self.opt_adapter = ModalityAdapter(dim)   # A_opt
        self.sar_adapter = ModalityAdapter(dim)   # A_sar

    def forward(self, h_pre: torch.Tensor, h_post: torch.Tensor,
                is_sar: torch.Tensor):
        is_sar = torch.as_tensor(is_sar, dtype=torch.bool,
                                 device=h_post.device).view(-1)
        if is_sar.shape[0] != h_post.shape[0]:
            raise ValueError(f"is_sar has {is_sar.shape[0]} entries, "
                             f"batch has {h_post.shape[0]}")


        f_pre = self.opt_adapter(h_pre)

   
        f_post_opt = self.opt_adapter(h_post)
        f_post_sar = self.sar_adapter(h_post)
        f_post = torch.where(is_sar.unsqueeze(1), f_post_sar, f_post_opt)

        f_pre  = F.normalize(f_pre,  p=2, dim=-1)
        f_post = F.normalize(f_post, p=2, dim=-1)
        return f_pre, f_post


def fuse_features(f_pre: torch.Tensor, f_post: torch.Tensor) -> torch.Tensor:
    return torch.cat([f_pre, f_post, f_post - f_pre], dim=1)
