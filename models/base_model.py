from abc import abstractmethod
from typing import Any
import lightning as L
import torch.nn as nn


class BaseModel(L.LightningModule):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        