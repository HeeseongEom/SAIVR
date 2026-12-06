# SPDX-License-Identifier: Apache-2.0
# SAIVR release refactoring, December 2026; see NOTICE.
"""SAIVR model and composable PAVR access restriction."""
__version__ = '0.1.0'
from .model import SAIVRModel, CHEST_ANATOMIES, AMOS_ANATOMIES
from .visual import CTMemory, BiomedCLIPPatchEncoder
from .perceiver import Perceiver
from .pavr import PAVR, VisualBlock
__all__ = ['SAIVRModel', 'CTMemory', 'BiomedCLIPPatchEncoder', 'Perceiver', 'PAVR', 'VisualBlock', 'CHEST_ANATOMIES', 'AMOS_ANATOMIES']
