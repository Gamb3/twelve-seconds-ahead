import os
from pathlib import Path

# On Windows with an RX 6900 XT, nn.LSTM fails on the GPU because a runtime-compiled kernel includes a C++ header
# that is not shipped. Point the compiler at our stub. scripts/check_gpu.py verifies results against the CPU.
_flag = f'-I{(Path(__file__).parent / "hiprtc_include").as_posix()}'
if _flag not in os.environ.get("HIPRTC_COMPILE_OPTIONS_APPEND", ""):
    os.environ["HIPRTC_COMPILE_OPTIONS_APPEND"] = (os.environ.get("HIPRTC_COMPILE_OPTIONS_APPEND", "") + " " + _flag).strip()
