from typing import Any
from munch import Munch
import torch
import torch.nn as nn
import lightning as L
from models import ModelWithIntermediateReps

class VanillaSystem(L.LightningModule):
    def __init__(self, cfg:Munch, student:ModelWithIntermediateReps, teacher:ModelWithIntermediateReps) -> None:
        self.cfg = cfg
        self.debug = cfg.debug or cfg.debug_trainers
        self.student = student
        self.student_softmaxT = SoftmaxT(temperature=cfg.studnet_trainer.args.temperature)
        self.teacher_softmaxT = SoftmaxT(temperature=cfg.studnet_trainer.args.temperature)
        self.teacher = teacher
        self.teacher.eval()

    def forward(self, inputs) -> Any:
        return self.student(inputs)
            
    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        student_logits = self(inputs)[self.student.OUTPUT_KEY]
        student_softmaxT = self.student_softmaxT(student_logits)
        with torch.no_grad():
            teacher_logits = self.teacher(inputs)[self.teacher.OUTPUT_KEY]
            teacher_softmaxT = self.teacher_softmaxT(teacher_logits)
        alpha = self.cfg.student_trainer.args.alpha
        loss = alpha * nn.functional.cross_entropy(student_logits, targets) \
                + (1-alpha) * nn.functional.kl_div(student_softmaxT, teacher_softmaxT)
        return loss
    
    def on_train_epoch_end(self) -> None:
        return super().on_train_epoch_end()
    
    def validation_step(self, *args: Any, **kwargs: Any) -> torch.Tensor | Mapping[str, Any] | None:
        return super().validation_step(*args, **kwargs)
    
    def on_validation_epoch_end(self) -> None:
        return super().on_validation_epoch_end()

    def configure_optimizers(self):
        def lr_lambda(epoch):
            lr = self.cfg.student_trainer.lr
            if self.current_epoch >= 150 * self.data_size_factor: lr = lr * 0.2
            if self.current_epoch >= 200 * self.data_size_factor: lr = lr * 0.2
            return lr

        optimizer = torch.optim.SGD(self.student.parameters(), 
                                    lr=self.cfg.student_trainer.lr, 
                                    weight_decay=0.0005, 
                                    momentum=0.9,
                                    nesterov=True)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        return [optimizer], [scheduler] 
    
    def predict_step(self, inputs):
        return self.student(inputs)[self.student.OUTPUT_KEY]
    
        
        

class SoftmaxT(nn.Module):
    def __init__(self, temperature, dim = 1) -> None:
        super(SoftmaxT, self).__init__()
        self.temperature = temperature
        self.dim = dim

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, 'dim'):
            self.dim = None

    def forward(self, input):
        return torch.nn.functional.softmax(input / self.temperature, self.dim, _stacklevel=5)

    def extra_repr(self) -> str:
        return 'dim={dim}'.format(dim=self.dim)

class VanillaTrainer():
    def __init__(self) -> None:
        pass  

        