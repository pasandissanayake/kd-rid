from .model_utils import register
import torch.nn as nn
import torchvision.models as models

MODEL_NAME = "resnet"

@register(MODEL_NAME)
class ResNet(nn.Module):
    def __init__(self, model_size: int, imagenet_pretrained:bool, n_classes:int) -> None:
        super().__init__()
        self.model_name = MODEL_NAME

        if imagenet_pretrained:
            weights = 'DEFAULT'
        else:
            weights = None
        if model_size == 18:
            self.resnet_model = models.resnet18(weights=weights)
        elif model_size == 34:
            self.resnet_model = models.resnet34(weights=weights)
        else:
            print(f"ResNet{model_size} is not a valid ResNet model")

        # self.resnet_model = modify_resnet_fc(self.resnet_model, n_classes=n_classes)

    def forward(self, x):
        return self.resnet_model(x)
    

def modify_resnet_fc(model:nn.Module, n_classes:int):
    """
    Modifies the fully connected layer of a ResNet model to match the desired number of output classes.
    
    Args:
        model (nn.Module): The ResNet model instance
        num_classes (int): Number of output classes required
    
    Returns:
        nn.Module: The modified ResNet model with adjusted fc layer
    """
    # Get the number of input features to the original fc layer
    in_features = model.fc.in_features
    
    # Replace the fully connected layer
    model.fc = nn.Linear(in_features, n_classes)
    
    return model