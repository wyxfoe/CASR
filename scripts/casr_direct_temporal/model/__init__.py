"""Checks for the two Direct sampling contracts. No alternative policy factory."""
from __future__ import annotations

from os import PathLike

from scripts.casr_st.spec import DIRECT_TEMPORAL, PARENT, SAMPLING, TASK, PARAMETERS


def check_modes(bank, mode, device="cpu", seed=0):
    """Single-variant counterpart to adaptive_check.check_modes.

    Pass an existing selective Bank, its parent directory, or None for the
    synthetic route fixture. No optimizer or persisted model is constructed.
    Use adaptive_check.check_modes(TASK, device, casr_st=True) for both fixtures.
    """
    import torch
    from adaptive_check import check_modes as check
    from adaptive_plan import require
    from adaptive_policy import fields

    require(DIRECT_TEMPORAL and PARENT.get(mode) == "D", "outside Direct temporal plan")
    device = torch.device(device)
    if isinstance(bank, (str, PathLike)):
        from adaptive_bank import Bank
        bank = Bank(bank, TASK, device, mode=mode)
    if bank is not None:
        require(bank.task == TASK and set(bank.features) == set(fields(mode)),
                "use a mode-specific Recog 07 bank")
        require(bank.manifest["format"] == ("casr-st-short-v1" if SAMPLING[mode] == "short"
                                            else "adaptive-recog07-r1"), "wrong visual bank")
    result = check(TASK, device, bank, casr_st=(mode,), seed=seed)
    paths = result["modes"][mode]
    require(paths["n_total"] == paths["n_trainable"] == paths["stage2"]["n_active"] == PARAMETERS["D"]
            and set(paths["routes"]) == {"a", "f", "gf", "gh", "z"}, "inactive Direct model")
    return result
