"""Compatibility patch for correct padded-batch attention in upstream BERT."""

from __future__ import annotations


def apply_padding_mask_patch() -> None:
    """Apply the upstream padding fix once, without editing the checkout."""
    import torch
    from nucleicbert.models.bert import TransformerBlock

    current = TransformerBlock.attention_forward
    if getattr(current, "_nucleicbert_padding_patch", False):
        return

    def attention_forward(self, x, attention_mask, need_weights=None):
        need_weights = bool(need_weights)
        if attention_mask is None:
            query = x
            key_padding_mask = None
        else:
            mask = attention_mask
            if mask.dim() == 2:
                mask = mask.unsqueeze(-1)
            mask = mask.to(dtype=x.dtype)
            query = x + mask
            key_padding_mask = mask.squeeze(-1).eq(0)

        attn_output, attn_output_weights = self.attention(
            query,
            query,
            query,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        feed_forward_output = self.ffn(x)
        x = x + self.dropout(feed_forward_output)
        x = self.norm2(x)
        return x, attn_output_weights

    attention_forward._nucleicbert_padding_patch = True
    TransformerBlock.attention_forward = attention_forward
