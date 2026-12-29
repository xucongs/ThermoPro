"""ThermoPro: neural CALPHAD equilibrium encoding coupled with alloy process graphs."""

from .phase_channels import (
    PHASE_CHANNELS,
    CHANNEL_INDEX,
    CHANNEL_SHORT_LABELS,
    CH_LIQUID,
    CH_FCC,
    CH_BCC,
    CH_HCP,
    CH_ORDERED_IM,
    CH_CARBIDE_NITRIDE,
    CH_TCP_LAVES_SIGMA,
    CH_OTHER_PPT,
    classify_phase_channel,
)
from .models import ThermoProEq, ThermoPro

__all__ = [
    "PHASE_CHANNELS",
    "CHANNEL_INDEX",
    "CHANNEL_SHORT_LABELS",
    "CH_LIQUID",
    "CH_FCC",
    "CH_BCC",
    "CH_HCP",
    "CH_ORDERED_IM",
    "CH_CARBIDE_NITRIDE",
    "CH_TCP_LAVES_SIGMA",
    "CH_OTHER_PPT",
    "classify_phase_channel",
    "ThermoProEq",
    "ThermoPro",
]
