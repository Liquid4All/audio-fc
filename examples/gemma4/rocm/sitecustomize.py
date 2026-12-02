"""Initialize AMD-SMI before Torch in the ROCm server processes."""

import amdsmi

amdsmi.amdsmi_init()
amdsmi.amdsmi_shut_down()
