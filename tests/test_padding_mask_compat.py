import torch

from nucleicbert.models.bert import TransformerBlock


def test_padded_batch_matches_single_after_padding_mask_patch():
    from lib.padding_mask_compat import apply_padding_mask_patch

    torch.manual_seed(0)
    block = TransformerBlock(
        hidden_size=32,
        num_attention_heads=4,
        ff_dim=64,
        dropout=0.0,
    ).eval()
    short = torch.randn(1, 7, 32)
    long = torch.randn(1, 10, 32)
    short_padded = torch.nn.functional.pad(short, (0, 0, 0, 3))
    batch = torch.cat([short_padded, long], dim=0)
    batch_mask = torch.zeros(2, 10, 1)
    batch_mask[0, :7] = 1
    batch_mask[1, :] = 1

    apply_padding_mask_patch()
    with torch.no_grad():
        single_output, _ = block(short, torch.ones(1, 7, 1))
        batch_output, _ = block(batch, batch_mask)

    assert torch.allclose(
        single_output[0, :7],
        batch_output[0, :7],
        rtol=1e-3,
        atol=1e-3,
    )
