#!/usr/bin/env python3
"""Eight-channel CALPHAD CEF phase taxonomy with interstitial carbide/nitride routing."""


PHASE_CHANNELS = [
    "LIQUID",           # 0
    "FCC",              # 1
    "BCC",              # 2
    "HCP",              # 3
    "ORDERED_IM",       # 4
    "CARBIDE_NITRIDE",  # 5
    "TCP_LAVES_SIGMA",  # 6
    "OTHER_PPT",        # 7
]

CH_LIQUID = 0
CH_FCC = 1
CH_BCC = 2
CH_HCP = 3
CH_ORDERED_IM = 4
CH_CARBIDE_NITRIDE = 5
CH_TCP_LAVES_SIGMA = 6
CH_OTHER_PPT = 7

CHANNEL_INDEX = {name: i for i, name in enumerate(PHASE_CHANNELS)}

CHANNEL_SHORT_LABELS = {
    0: "Liquid",
    1: "FCC matrix",
    2: "BCC matrix",
    3: "HCP matrix",
    4: "Ordered IM (γ'/L1₂/B2)",
    5: "Carbide / nitride",
    6: "TCP / Laves / σ",
    7: "Other ppt (θ/S/Q/Mg₂Si)",
}


def classify_phase_channel(pname: str, metal_class: str = "", x_interstitial: float = 0.0) -> int:
    """
    Physically exact phase-channel classifier (V11):
    Uses actual phase interstitial mole fraction x_interstitial = X(C) + X(N) + X(B)
    from PyCalphad equilibrium `eq['X']` to separate rocksalt MC/MN carbides/nitrides
    (FCC_A1 / FCC_A1#2 with x_CNB >= 0.15) and hexagonal M2C/M2N carbides/nitrides
    (HCP_A3 / HCP_A3#2 with x_CNB >= 0.12) from metallic FCC/HCP solid-solution matrices.
    """
    p = str(pname).upper().split("#")[0].strip()
    if "LIQUID" in p:
        return CH_LIQUID
    if p in {"FCC_A1", "FCCAL", "FCCMG", "FCCSI", "FCC_L12"} or p.startswith("FCC_A1"):
        if x_interstitial >= 0.15:
            return CH_CARBIDE_NITRIDE
        return CH_FCC
    if p in {"BCC_A2", "H_BCC", "BCC_DISL"} or p.startswith("BCC_A2"):
        if x_interstitial >= 0.15:
            return CH_CARBIDE_NITRIDE
        return CH_BCC
    if p in {"HCP_A3", "HCP_ZN", "HCP_A3_B"} or p.startswith("HCP_A3"):
        if x_interstitial >= 0.12:
            return CH_CARBIDE_NITRIDE
        return CH_HCP
    if any(w in p for w in (
        "GAMMA_PRIME", "GAMMA_DP", "BCC_B2", "L12", "D022", "D019", "AL3SC", "AL3ZR",
        "AL3TI", "TI3AL", "NIAL", "ORDER", "B2_",
    )):
        return CH_ORDERED_IM
    if any(w in p for w in (
        "CEMENTITE", "CARB", "M23C6", "M7C3", "M6C", "M3C2", "M12C", "WC", "VC",
        "TIC", "NBC", "ALN", "FE4N", "MN6N", "SI3N4", "TAN_EPS", "NITR", "BOR", "M2B", "CRB", "FEB", "TIB",
        "MOC_ETA", "V3C2", "CR2VC2", "FE24C10", "FE5C2",
    )):
        return CH_CARBIDE_NITRIDE
    if any(w in p for w in (
        "SIGMA", "LAVES", "MU_PHASE", "CHI_A12", "DELTA", "G_PHASE", "R_PHASE", "PI_PHASE",
        "C14", "C15", "C36", "LC14", "LC15", "LC16", "LC36",
    )) or (p == "ETA" and metal_class in ("nickel_superalloy", "steel", "hea")):
        return CH_TCP_LAVES_SIGMA
    return CH_OTHER_PPT


def verify_channel_mapping():
    """Unit test preventing any index confusion between TCP_LAVES_SIGMA (6) and OTHER_PPT (7)."""
    import numpy as np
    assert PHASE_CHANNELS[CH_TCP_LAVES_SIGMA] == "TCP_LAVES_SIGMA"
    assert PHASE_CHANNELS[CH_OTHER_PPT] == "OTHER_PPT"
    assert CH_TCP_LAVES_SIGMA == 6 and CH_OTHER_PPT == 7

    v_tcp = np.zeros(8); v_tcp[CH_TCP_LAVES_SIGMA] = 1.0
    v_oth = np.zeros(8); v_oth[CH_OTHER_PPT] = 1.0
    assert v_tcp[6] == 1.0 and v_tcp[7] == 0.0
    assert v_oth[6] == 0.0 and v_oth[7] == 1.0

    # Cross-check against generate_calphad_pretrain.py directly!
    try:
        from generate_calphad_pretrain import classify_phase_channel as orig_cls, PHASE_CHANNELS as orig_chs
        assert orig_chs == PHASE_CHANNELS, "PHASE_CHANNELS diverged from pretraining!"
    except ImportError:
        orig_cls = None

    # V11 interstitial carbide/nitride separation unit tests (P0-1 regression guard!)
    tests_int = [
        ("FCC_A1", "steel", 0.01, CH_FCC),
        ("FCC_A1#2", "steel", 0.45, CH_CARBIDE_NITRIDE),
        ("FCC_A1", "steel", 0.45, CH_CARBIDE_NITRIDE),  # standalone MC carbide without #2!
        ("HCP_A3", "titanium", 0.00, CH_HCP),
        ("HCP_A3#2", "steel", 0.33, CH_CARBIDE_NITRIDE),
        ("HCP_A3", "steel", 0.30, CH_CARBIDE_NITRIDE),  # standalone M2C carbide without #2!
    ]
    for pname, mc, x_int, expected in tests_int:
        got = classify_phase_channel(pname, mc, x_interstitial=x_int)
        assert got == expected, f"Interstitial mismatch {pname} (x_int={x_int}): got {got}, expected {expected}"

    tests = [
        ("LIQUID", "steel", CH_LIQUID),
        ("FCC_A1", "nickel_superalloy", CH_FCC),
        ("BCC_A2", "steel", CH_BCC),
        ("HCP_A3", "titanium", CH_HCP),
        ("GAMMA_PRIME", "nickel_superalloy", CH_ORDERED_IM),
        ("BCC_B2", "hea", CH_ORDERED_IM),
        ("AL3ZR", "aluminum", CH_ORDERED_IM),
        ("M23C6", "steel", CH_CARBIDE_NITRIDE),
        ("CEMENTITE", "steel", CH_CARBIDE_NITRIDE),
        ("SIGMA", "nickel_superalloy", CH_TCP_LAVES_SIGMA),
        ("LAVES_C14", "steel", CH_TCP_LAVES_SIGMA),
        ("MU_PHASE", "nickel_superalloy", CH_TCP_LAVES_SIGMA),
        ("CHI_A12", "steel", CH_TCP_LAVES_SIGMA),
        ("DELTA", "nickel_superalloy", CH_TCP_LAVES_SIGMA),
        ("ETA", "nickel_superalloy", CH_TCP_LAVES_SIGMA),
        ("ETA", "aluminum", CH_OTHER_PPT),
        ("AL2CU_C16", "aluminum", CH_OTHER_PPT),
        ("MG2SI", "aluminum", CH_OTHER_PPT),
        ("S_PHASE", "aluminum", CH_OTHER_PPT),
        ("THETA", "aluminum", CH_OTHER_PPT),
    ]
    for pname, mc, exp in tests:
        got = classify_phase_channel(pname, mc)
        assert got == exp, f"{pname}/{mc}: got {got}, expected {exp}"
        if orig_cls is not None:
            assert orig_cls(pname, mc) == got, f"Diverged from orig_cls on {pname}/{mc}!"
    print(f"[PASS] phase_channels.py verified ({len(tests)} phases; TCP=6, OTHER_PPT=7)")


if __name__ == "__main__":
    verify_channel_mapping()
