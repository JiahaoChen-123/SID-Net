# Copyright (c) 2026 SID-Net authors. MIT License.
"""SID-Net: structure-aware, instance-decoupled SAR ship detector."""

from .modules.abs import ABSBlock, ABSStage, DifficultyGate, OrientedStructureBranch
from .modules.ecid import ECIDStage, EdgeCentreHead, build_centre_targets, ecid_loss, sobel_magnitude
from .targets import abs_aux_loss, density_ambiguity_targets

__version__ = "1.0.0"
__all__ = [
    "ABSBlock", "ABSStage", "DifficultyGate", "OrientedStructureBranch",
    "ECIDStage", "EdgeCentreHead", "build_centre_targets", "ecid_loss", "sobel_magnitude",
    "abs_aux_loss", "density_ambiguity_targets",
]
