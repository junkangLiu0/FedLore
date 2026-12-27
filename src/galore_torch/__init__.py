try:
    from .adafactor import Adafactor as GaLoreAdafactor
except ModuleNotFoundError:
    # Adafactor's tensor-decomposition helper is optional for GaLoreAdamW.
    GaLoreAdafactor = None
from .adamw import AdamW as GaLoreAdamW
from .sgd import SGD as GaLoreSGD
try:
    from .adamw8bit import AdamW8bit as GaLoreAdamW8bit
except ModuleNotFoundError:
    # The regular GaLoreAdamW implementation does not require bitsandbytes.
    GaLoreAdamW8bit = None
try:
    from .adamw_share import AdamW as GaLoreAdamW_share
except ModuleNotFoundError:
    # The shared-projector variant optionally depends on tensorly.  It is not
    # needed by FedGalore, which uses the regular GaLoreAdamW above.
    GaLoreAdamW_share = None
