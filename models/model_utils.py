import torch.nn as nn
from munch import munchify

models_list = {}

def register(name):
    def decorator(cls):
        models_list[name] = cls
        return cls
    return decorator


class ModelWithIntermediateReps(nn.Module):
    """
    Wraps a model to return intermediate layer outputs along with the final output.
    """
    def __init__(self, model: nn.Module, return_layers: list):
        super().__init__()
        self.OUTPUT_KEY = "output"
        self.model = model
        self.return_layers = set(return_layers)
        self.activations = {}

        # Register hooks
        for name, module in model.named_modules():
            if name in self.return_layers:
                module.register_forward_hook(self._get_activation(name))

    def _get_activation(self, name):
        def hook(module, input, output):
            self.activations[name] = output
        return hook

    def forward(self, x):
        out = self.model(x)
        # Collect the activations alongside the standard output
        self.activations[self.OUTPUT_KEY] = out
        return self.activations


def get_model_with_intermediate_reps(model: nn.Module, layer_names: list) -> nn.Module:
    """
    Given a model and list of layer names, return a model that
    outputs a dict with final output and intermediate activations.

    Args:
        model (nn.Module): The input PyTorch model
        layer_names (list): List of layer names as found in model.named_modules()

    Returns:
        nn.Module: A wrapped model instance that returns a dict with
                   {"output": final_out, "intermediates": {layer_name: tensor}}
    """
    return ModelWithIntermediateReps(model, layer_names)


def get_intermediate_layer_names(model):
    """
    Prints all layer (module) names in the given PyTorch model.
    
    Args:
        model (nn.Module): The input PyTorch model
    """
    names = []
    for name, module in model.named_modules():
        if name:  # Exclude the top-level model itself (which has name '')
            names.append(name)
    
    return names