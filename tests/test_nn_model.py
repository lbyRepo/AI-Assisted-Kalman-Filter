import inspect
import math

import pytest
import torch

from dlkf.nn.model import (
    CNNLSTMPolicy,
    PolicyConfig,
    count_parameters,
    require_paper_architecture,
)

D = torch.float64


def _model(mode: str = "31", seed: int = 0) -> CNNLSTMPolicy:
    torch.manual_seed(seed)
    return CNNLSTMPolicy(PolicyConfig(input_mode=mode)).double()


def _inputs(B: int, M: int = 50, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    cnn = torch.randn(B, M, 15, dtype=D, generator=g)
    f30 = torch.randn(B, 30, dtype=D, generator=g)
    return cnn, f30


def test_policy_config_defaults_match_paper_architecture():
    cfg = PolicyConfig()
    assert cfg.input_mode == "31"
    assert cfg.window_samples == 50
    assert cfg.cnn_channels == (32, 1)
    assert cfg.lstm_layers == 4 and cfg.lstm_hidden == 256
    assert cfg.fc_sizes == (512, 256)
    assert cfg.dropout == 0.5
    assert cfg.lstm_dropout == 0.0
    require_paper_architecture(cfg)
    require_paper_architecture(PolicyConfig(input_mode="30"), allow_ablation=True)
    with pytest.raises(ValueError):
        require_paper_architecture(PolicyConfig(input_mode="30"), allow_ablation=False)
    assert PolicyConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()
    with pytest.raises(ValueError):
        PolicyConfig.from_dict({**cfg.to_dict(), "not_a_field": 1})


def test_paper_architecture_guard_rejects_deviations():
    bad_settings = [
        {"lstm_hidden": 128},
        {"lstm_layers": 2},
        {"fc_sizes": (256, 128)},
        {"dropout": 0.2},
        {"window_samples": 32},
        {"cnn_channels": (16, 1)},
        {"lstm_dropout": 0.1},
    ]
    for kw in bad_settings:
        with pytest.raises(ValueError):
            require_paper_architecture(PolicyConfig(**kw))


def test_parameter_counts_are_frozen():
    # Frozen paper architecture parameter counts (float64 model).
    assert count_parameters(_model("31")) == 2_154_845
    assert count_parameters(_model("30")) == 2_152_252


def test_forward_shapes_primary_31d():
    m = _model("31").eval()
    for B in (1, 3):
        cnn, f30 = _inputs(B, seed=10 + B)
        gain, corr, hidden = m(cnn, f30, None)
        assert gain.shape == (B, 9, 6)
        assert corr.shape == (B, 6)
        assert isinstance(hidden, (tuple, list)) and len(hidden) == 2
        for x in hidden:
            assert x.shape == (B, 4, 256)
        assert torch.isfinite(gain).all() and torch.isfinite(corr).all()
        assert gain.requires_grad and corr.requires_grad
        gain2, corr2, hidden2 = m(cnn, f30, hidden)
        assert gain2.shape == (B, 9, 6) and corr2.shape == (B, 6)
        assert all(x.shape == (B, 4, 256) for x in hidden2)
        # hidden is carried (changes across calls)
        assert any(not torch.equal(a, b) for a, b in zip(hidden, hidden2))


def test_forward_shapes_30d_ablation_bypasses_cnn():
    m = _model("30").eval()
    assert m.cnn is None
    assert not any(k.startswith("cnn.") for k in m.state_dict())
    assert m.config.lstm_input_dim == 30
    cnn_a, f30 = _inputs(2, seed=31)
    cnn_b = torch.randn_like(cnn_a)
    gain_a, corr_a, hidden_a = m(cnn_a, f30, None)
    gain_b, corr_b, hidden_b = m(cnn_b, f30, None)
    assert gain_a.shape == (2, 9, 6) and corr_a.shape == (2, 6)
    assert all(x.shape == (2, 4, 256) for x in hidden_a)
    assert torch.equal(gain_a, gain_b)
    assert torch.equal(corr_a, corr_b)
    assert all(torch.equal(a, b) for a, b in zip(hidden_a, hidden_b))
    # window is optional in the ablation path
    gain_none, corr_none, _ = m(None, f30, None)
    assert torch.equal(gain_a, gain_none) and torch.equal(corr_a, corr_none)


def test_invalid_shapes_raise():
    m31 = _model("31").eval()
    m30 = _model("30").eval()
    cnn, f30 = _inputs(2)
    with pytest.raises(ValueError):
        m31(cnn, f30[:, :29], None)
    with pytest.raises(ValueError):
        m31(cnn[:1], f30, None)
    with pytest.raises(ValueError):
        m31(None, f30, None)
    with pytest.raises(ValueError):
        m31(cnn, f30, (torch.zeros(2, 4, 255, dtype=D), torch.zeros(2, 4, 256, dtype=D)))
    with pytest.raises(ValueError):
        m30(cnn, f30[:, :29], None)
    with pytest.raises(ValueError):
        m30(cnn, f30, torch.zeros(2, 4, 256, dtype=D))


def test_zero_hidden_layout_and_validation():
    m = _model("31").eval()
    h, c = m.zero_hidden(4)
    assert h.shape == (4, 4, 256) and c.shape == (4, 4, 256)
    assert torch.count_nonzero(h) == 0 and torch.count_nonzero(c) == 0
    cnn, f30 = _inputs(4)
    _, _, (h2, c2) = m(cnn, f30, None)
    assert h2.shape == (4, 4, 256) and c2.shape == (4, 4, 256)


def test_eval_determinism_train_eval_parity_and_dropout_semantics():
    m = _model("31")
    cnn, f30 = _inputs(4, seed=44)
    m.eval()
    with torch.no_grad():
        a_gain, a_corr, a_hidden = m(cnn, f30, None)
        b_gain, b_corr, b_hidden = m(cnn, f30, None)
    assert torch.equal(a_gain, b_gain) and torch.equal(a_corr, b_corr)
    assert all(torch.equal(x, y) for x, y in zip(a_hidden, b_hidden))

    # train() with dropout disabled must be the same code path (no BatchNorm)
    m.train()
    m.dropout1.p = 0.0
    m.dropout2.p = 0.0
    with torch.no_grad():
        c_gain, c_corr, c_hidden = m(cnn, f30, None)
    assert torch.allclose(a_gain, c_gain, atol=1e-12, rtol=0.0)
    assert torch.allclose(a_corr, c_corr, atol=1e-12, rtol=0.0)
    assert all(torch.allclose(x, y, atol=1e-12, rtol=0.0) for x, y in zip(a_hidden, c_hidden))

    # dropout is active in train() mode with p=0.5 and disabled in eval()
    m.dropout1.p = 0.5
    m.dropout2.p = 0.5
    torch.manual_seed(11)
    with torch.no_grad():
        d_gain, d_corr, _ = m(cnn, f30, None)
    assert not torch.allclose(a_gain, d_gain) or not torch.allclose(a_corr, d_corr)
    m.eval()
    with torch.no_grad():
        e_gain, e_corr, _ = m(cnn, f30, None)
    assert torch.equal(a_gain, e_gain) and torch.equal(a_corr, e_corr)


def test_no_batch_dependent_state_or_batch_norm():
    m = _model("31").eval()
    cnn, f30 = _inputs(4, seed=55)
    with torch.no_grad():
        batch_gain, batch_corr, _ = m(cnn, f30, None)
        one_gain, one_corr, _ = m(cnn[:1], f30[:1], None)
    assert torch.allclose(batch_gain[0], one_gain[0], atol=1e-12, rtol=0.0)
    assert torch.allclose(batch_corr[0], one_corr[0], atol=1e-12, rtol=0.0)
    assert not any(isinstance(mod, torch.nn.BatchNorm1d) for mod in m.modules())


def test_head_initialisation_zero_weights_gives_constant_gain_and_zero_correction():
    m = _model("31").eval()
    K0 = torch.arange(54, dtype=D).reshape(9, 6) * 0.001
    m.initialize_heads(gain_bias=K0, zero_weights=True)
    cnn, f30 = _inputs(3, seed=66)
    with torch.no_grad():
        gain, corr, _ = m(cnn, f30, None)
    assert torch.allclose(gain, K0.expand(3, 9, 6))
    assert torch.count_nonzero(corr) == 0
    assert torch.count_nonzero(m.gain_head.weight) == 0
    assert torch.count_nonzero(m.accel_head.weight) == 0
    assert torch.count_nonzero(m.gyro_head.weight) == 0


def test_normalisation_buffers_affect_forward_and_roundtrip_in_state_dict():
    m = _model("31").eval()
    cnn, f30 = _inputs(2, seed=77)
    with torch.no_grad():
        base_gain, base_corr, _ = m(cnn, f30, None)
    assert "cnn_mean" in m.state_dict() and "features_std" in m.state_dict()

    m2 = _model("31").eval()
    m2.load_state_dict(m.state_dict())
    m2.set_normalization(
        cnn_mean=torch.full((15,), 0.5, dtype=D),
        cnn_std=torch.full((15,), 2.0, dtype=D),
        features_mean=torch.full((30,), 3.0, dtype=D),
        features_std=torch.full((30,), 0.25, dtype=D),
    )
    with torch.no_grad():
        norm_gain, norm_corr, _ = m2(cnn, f30, None)
    assert not torch.allclose(base_gain, norm_gain)
    assert not torch.allclose(base_corr, norm_corr)
    sd = m2.state_dict()
    assert torch.allclose(sd["features_mean"], torch.full((30,), 3.0, dtype=D))
    assert torch.allclose(sd["cnn_std"], torch.full((15,), 2.0, dtype=D))
    # std is clamped to a positive floor
    m2.set_normalization(features_std=torch.zeros(30, dtype=D))
    assert torch.all(m2.features_std >= m2.config.norm_eps)


def test_forward_signature_has_no_reference_or_truth_arguments():
    params = list(inspect.signature(CNNLSTMPolicy.forward).parameters)
    assert params == ["self", "cnn_window", "features30", "hidden"]
    for name in params:
        assert "truth" not in name and "reference" not in name and "ref" not in name
