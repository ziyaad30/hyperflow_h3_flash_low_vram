import torch

from runtime.h3_video_decoder_minimax import _minimax_rope_tables, _minimax_token_ids


def test_minimax_rope_uses_temporal_and_spatial_axes():
    t, h, w = 5, 3, 4
    ids = _minimax_token_ids(t, h, w, torch.device("cpu"))

    assert ids.shape == (1, t * h * w, 3)
    assert torch.unique(ids[0, :, 0]).numel() == t
    assert torch.unique(ids[0, :, 1]).numel() == h
    assert torch.unique(ids[0, :, 2]).numel() == w

    cos, sin = _minimax_rope_tables(ids)
    assert cos.shape == (1, t * h * w, 1, 48)
    assert sin.shape == cos.shape
    assert torch.isfinite(cos).all()
    assert torch.isfinite(sin).all()


def test_minimax_rope_sequence_matches_video_tokens_plus_five_suffix_tokens():
    t, h, w = 7, 8, 12
    ids = _minimax_token_ids(t, h, w, torch.device("cpu"))
    ids = torch.cat((ids, torch.zeros((1, 5, 3))), dim=1)

    assert ids.shape[1] == t * h * w + 5
    cos, sin = _minimax_rope_tables(ids)
    assert cos.shape[1] == sin.shape[1] == t * h * w + 5
