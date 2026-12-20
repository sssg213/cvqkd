# qosst-bob - Bob module of the Quantum Open Software for Secure Transmissions.
# Copyright (C) 2021-2024 Yoann Piétri
# Copyright (C) 2021-2024 Ilektra Karakosta-Amarantidou

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Module for equalization.
"""
import logging
from typing import Tuple, Optional

import numpy as np

import matplotlib.pyplot as plt
import random
import scipy as sc
logger = logging.getLogger(__name__)

def complex_to_real(input_data: np.ndarray) -> np.ndarray:
    """
    Transform the input data of a complex np array of size n
    to a real np array of size 2n such that if the input data is
    [a_1+i*b_1, a_2+i*b_2, ..., a_n+i*b_n] then the output array
    is [a_1, b_1, a_2, b_2, ..., a_n, b_n].

    Args:
        input_data (np.ndarray): the input complex array of size n.

    Returns:
        np.ndarray: the output real array of size 2n.
    """
    out = np.zeros(2 * len(input_data))
    out[::2] = input_data.real
    out[1::2] = input_data.imag
    return out
class Equivalence:

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        VarianceM: float,
        VarianceDSP: float,
        DSP_symbols:np.ndarray,
    ) -> None:
        """Initialize the CMA equalizer.

        Args:
            VarianceM (float): The modulation variance of practical modulator.
            VarianceDSP (float): The modulation variance of Alice DSP.
            DSP_symbols(np.ndarray): The modulated quantum symbol after Alice DSP.
        """
        self.VarianceM = VarianceM
        self.VarianceDSP = VarianceDSP
        self.DSP_symbols = DSP_symbols

    def DSPtoEB(
        self
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """ Map the data after Alice DSP to the Alice on the EB model.

        Returns:
            Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]: a tuple containing the sending data in the EB model.
        """
        logger.info("Start mapping of from DSP to EB model.")
        # DSP_symbols = complex_to_real(self.DSP_symbols)
        DSP_symbols=self.DSP_symbols
        OpticaltoDSP_ratio=self.VarianceM/np.var(DSP_symbols)
        OpticaltoDSP_data=np.sqrt(OpticaltoDSP_ratio)*DSP_symbols
        VarianceAlice=self.VarianceM+1
        EB_Alice_symbols=(OpticaltoDSP_data)/np.sqrt(((VarianceAlice-1)/(VarianceAlice+1)))
        bb=np.var(EB_Alice_symbols)
        cc=np.var(OpticaltoDSP_data)
        return OpticaltoDSP_data
