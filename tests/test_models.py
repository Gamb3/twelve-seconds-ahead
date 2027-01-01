import importlib
import os
import sys
import types

import pytest
import torch

from lob.models import MODELS, build, compile_if_useful
from lob.models.spectral import GateLSTM

PARAMS = {"mlp": 260_499, "lstm": 27_411, "lstm2": 60_691, "slstm": 186_387, "slstm2": 384_787, "deeplob": 143_907}


@pytest.mark.parametrize("name,expected", PARAMS.items())
def test_parameter_counts(name, expected):
    assert sum(p.numel() for p in build(name).parameters()) == expected


def test_paper_deeplob_is_about_60k():
    assert 58_000 < sum(p.numel() for p in build("deeplob_paper").parameters()) < 62_000


def test_ablations_match_spectral_size():
    for name in ("lstm_wide", "lstm_mlpgate"):
        n = sum(p.numel() for p in build(name).parameters())
        assert abs(n / PARAMS["slstm"] - 1) < 0.03, (name, n)


def test_spectral_starts_as_layernorm_lstm():
    torch.manual_seed(0)
    s, l = GateLSTM(40, 64, "spectral"), GateLSTM(40, 64, "linear")
    with torch.no_grad():
        l.w_in.copy_(s.w_out @ s.w_in)
    x = torch.randn(8, 30, 40)
    torch.testing.assert_close(s(x), l(x), atol=1e-5, rtol=1e-4)


def test_linear_gate_without_norm_is_a_standard_lstm():
    torch.manual_seed(0)
    ref, ours = torch.nn.LSTM(5, 7, batch_first=True), GateLSTM(5, 7, "linear", layer_norm=False)
    with torch.no_grad():  # both use the gate order input, forget, cell, output
        ours.w_in.copy_(torch.cat([ref.weight_ih_l0, ref.weight_hh_l0, (ref.bias_ih_l0 + ref.bias_hh_l0)[:, None]], 1))
    x = torch.randn(3, 20, 5)
    torch.testing.assert_close(ours(x), ref(x)[0])


@pytest.mark.parametrize("name", MODELS)
def test_overfits_one_batch(name):
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model, x, y = build(name), torch.randn(16, 100, 40), torch.randint(0, 3, (16,))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(80):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        if loss < 0.1:
            return
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss < 0.3


@pytest.mark.skipif(not (torch.version.cuda and torch.cuda.is_available()), reason="needs an NVIDIA GPU")
@pytest.mark.parametrize("name", ["slstm2", "lstm_mlpgate", "lstm_ln"])
def test_compiled_training_step_matches_uncompiled(name):
    torch.manual_seed(0)
    model, x, y = build(name).cuda(), torch.randn(64, 100, 40).cuda(), torch.randint(0, 3, (64,)).cuda()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))  # away from l2 = 0
    results = []
    for _ in range(2):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        results.append((loss.detach(), torch.autograd.grad(loss, list(model.parameters()))))
        assert compile_if_useful(model)
    torch.testing.assert_close(results[1], results[0], atol=1e-5, rtol=1e-3)


# The authors' files have no license, so they are not in this repo. Point LOB_REFERENCE_DIR at a folder holding
# models.py and spectral_lstms.py from github.com/gianluca-peri/lstm-nas-on-financial-ts to run these.
REF = os.environ.get("LOB_REFERENCE_DIR")


@pytest.fixture(scope="module")
def reference():
    if not REF:
        pytest.skip("LOB_REFERENCE_DIR not set")
    package = types.ModuleType("refpkg")
    package.__path__ = [REF]
    sys.modules["refpkg"] = package
    return importlib.import_module("refpkg.models")


def test_deeplob_matches_authors(reference):
    torch.manual_seed(0)
    ref, ours = reference.Deeplob(3), build("deeplob")
    a, b = list(ref.state_dict().values()), ours.state_dict()
    assert [t.shape for t in a] == [t.shape for t in b.values()]
    ours.load_state_dict(dict(zip(b, a)))
    x = torch.randn(4, 100, 40)
    torch.testing.assert_close(ours(x), ref(x[:, None]))


@pytest.mark.parametrize("layers", [1, 2])
def test_slstm_matches_authors_including_gradients(reference, layers):
    torch.manual_seed(0)
    ref = reference.SpectralLSTMClassifier(40, 64, 3) if layers == 1 else reference.MultilayerSpectralLSTMClassifier(40, 64, 3)
    ours = build("slstm" if layers == 1 else "slstm2")
    cells = [ref.lstm.cell] if layers == 1 else list(ref.lstm.cells)
    pairs = []
    with torch.no_grad():
        for cell, layer in zip(cells, ours.layers):
            cell.l2_diag.normal_()  # away from the linear starting point
            cell.l3_diag.normal_()
            pairs += [(cell.varphi1, layer.w_in), (cell.varphi2, layer.w_out), (cell.l2_diag, layer.l2),
                      (cell.l3_diag, layer.l3), (cell.layer_norm.weight, layer.norm.weight), (cell.layer_norm.bias, layer.norm.bias)]
        pairs += [(ref.fc.weight, ours.fc.weight), (ref.fc.bias, ours.fc.bias)]
        for r, o in pairs:
            o.copy_(r)
    ref, ours = ref.double(), ours.double()
    x = torch.randn(4, 100, 40, dtype=torch.float64)
    a, b = ref(x[:, None]), ours(x)
    torch.testing.assert_close(b, a)
    (a**2).sum().backward()
    (b**2).sum().backward()
    for r, o in pairs:
        torch.testing.assert_close(o.grad, r.grad)
