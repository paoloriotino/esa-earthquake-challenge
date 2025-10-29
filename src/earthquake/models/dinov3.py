import os
import torch
import torch.nn as nn
from typing import List
from transformers import DINOv3ConvNextModel

class DinoV3ConvNeXtEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/dinov3-convnext-small-pretrain-lvd1689m",
        hf_token: str | None = None,
    ):
        super().__init__()

        hf_token = hf_token or os.getenv("HF_TOKEN", None)

        self.backbone = DINOv3ConvNextModel.from_pretrained(
            model_name, token=hf_token
        )

        # Record stage channel sizes (e.g. [96, 192, 384, 768])
        self._out_channels: List[int] = list(self.backbone.config.hidden_sizes)

    @property
    def out_channels(self) -> List[int]:
        """Channel dimensions for [C2, C3, C4, C5]."""
        return self._out_channels
    
    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Returns 4 feature maps ordered low→high resolution channels,
        matching self._out_channels == backbone.config.hidden_sizes.
        """
        out = self.backbone(pixel_values=x, output_hidden_states=True, return_dict=True)
        hs = list(out.hidden_states)

        expected = list(self._out_channels)  # e.g. [192, 384, 768, 1536]

        # Keep only stage maps whose C matches expected hidden sizes
        selected = {}
        for t in hs:
            if t.dim() == 4:
                c = t.shape[1]
                if c in expected and c not in selected:
                    selected[c] = t

        # Assemble in the exact expected (low→high) order
        feats = [selected[c] for c in expected]
        # Sanity check
        assert [f.shape[1] for f in feats] == expected, \
            f"DINOv3 feature channels {[f.shape[1] for f in feats]} != expected {expected}"

        return feats  # [C2, C3, C4, C5] low→high