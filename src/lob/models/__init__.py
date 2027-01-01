import torch

from .binctabl import BiNCTABL
from .deeplob import DeepLOB
from .inputs import WithInputs
from .lstm import LSTM, MLP, GatedClassifier
from .spectral import GateLSTM, run_steps

MODELS = {
    "mlp": lambda **k: MLP(**k),
    "lstm": lambda **k: LSTM(**k),
    "lstm2": lambda **k: LSTM(layers=2, **k),
    "slstm": lambda **k: GatedClassifier(**k),
    "slstm2": lambda **k: GatedClassifier(layers=2, **k),
    "deeplob": lambda **k: DeepLOB(**k),
    "deeplob_paper": lambda **k: DeepLOB(variant="paper", **k),
    # Phase 3 ablations of the spectral LSTM
    "lstm_ln": lambda **k: GatedClassifier(gate="linear", **k),
    "lstm_wide": lambda **k: LSTM(**{"hidden": 196, **k}),
    "lstm_mlpgate": lambda **k: GatedClassifier(gate="mlp", **k),
    # Phase 4
    "binctabl": lambda **k: BiNCTABL(**k),
    "deeplob_norm": lambda **k: DeepLOB(input_norm=True, **k),
    "hybrid": lambda **k: DeepLOB(input_norm=True, cell="spectral", **k),
}


def build(name, inputs="raw", **kwargs):
    """`inputs` names a transform of the raw book, see inputs.py."""
    if inputs == "raw":
        return MODELS[name](**kwargs)
    return WithInputs(inputs, lambda features: MODELS[name](features=features, **kwargs))


def compile_if_useful(model):
    """Compile the time loop of GateLSTM layers for training, where that works: NVIDIA only, as AMD ships no
    Triton for Windows. Returns whether anything was compiled."""
    layers = [m for m in model.modules() if isinstance(m, GateLSTM)]
    if not torch.version.cuda or not layers:
        return False
    compiled = torch.compile(run_steps)
    for layer in layers:
        layer.compiled_steps = compiled
    return True
