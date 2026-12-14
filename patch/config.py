"""Paths, fixed experimental settings and the list of correction sites."""
import os
from pathlib import Path


def _path(env: str, default: str) -> Path:
    return Path(os.environ.get(env, default)).expanduser()


CHECKPOINTS = _path("PATCH_CHECKPOINTS", "./checkpoints")   # quantized, fitted and packed
OUTPUTS = _path("PATCH_OUTPUTS", "./outputs")               # evaluation results
C4_FILE = _path("PATCH_C4", "./data/c4/en/c4-train.00000-of-01024.json.gz")

# Calibration: 128 random 2048-token windows from one C4 training shard,
# sampled the way the GPTQ reference implementation does.
CALIB_SAMPLES = 128
CALIB_SEQLEN = 2048
CALIB_SEED = 0
HELDOUT_SEED_OFFSET = 10_000     # held-out stream: different seed, disjoint documents

# Correction sites: every linear layer of a decoder block, grouped into the four
# stages in which they are executed. Sites inside a stage share their input.
STAGES = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
          ["self_attn.o_proj"],
          ["mlp.gate_proj", "mlp.up_proj"],
          ["mlp.down_proj"]]
SITES = [s for stage in STAGES for s in stage]

# Stage 1
RIDGE = 1e-6                     # stabiliser on the per-channel normal equations
DEAD_GROUP_REL = 1e-6            # groups contributing less than this are left uncorrected

# Stage 2
GATE_INIT = 0.5                  # starting gate, shared by every site
GATE_STEPS = 60
GATE_LR = 0.05
GATE_PATIENCE = 10
GATE_N_SEL = 4                   # held-out sequences the gates are fitted on
GATE_N_REP = 32                  # further held-out sequences, used only to report

STAGE1_DIR = "stage1"            # <checkpoint>/stage1/state.pt
STAGE2_DIR = "stage2"            # <checkpoint>/stage2/state.pt


def quant_dir(model_name: str, bits: int, group: int) -> Path:
    return CHECKPOINTS / f"{model_name}-gptq-w{bits}g{group}"


def packed_dir(model_name: str, bits: int, group: int) -> Path:
    return CHECKPOINTS / "packed" / f"{model_name}-gptq-w{bits}g{group}"
