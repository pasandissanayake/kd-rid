import torch
import torch.nn as nn
from models.base_model import BaseModel
from teachers.teacher import Teacher, REDTeacherFilter


class BaselineStudent(BaseModel):
    def __init__(self, 
                 num_classes:int,
                 is_logging:bool,
                 lr:float,
                 init_method:str,
                 teacher:Teacher,
                 save_reps_path:str,
                 save_interval:int):
        super().__init__(num_classes=num_classes, 
                         is_logging=is_logging, 
                         save_reps_path=save_reps_path,
                         save_interval=save_interval)

        self.ordinary_loss = tm.MeanMetric()
        
        self.lr = lr

        self.model = WideResNet(depth=16, widen_factor=1, num_classes=num_classes, temperature=1)

        init_model_weights(self, method=init_method)

        self.teacher = teacher
        self.teacher.eval()
        self.teacher.freeze()
    
    def get_loss_fn(self, batch, batch_idx, expand=None):
        def loss_fn(y, labels):
            ord_loss = F.cross_entropy(y['preds'], labels)
            dist_loss = 0

            if expand:
                return ord_loss, ord_loss, dist_loss
            else:
                return ord_loss
        
        return loss_fn

    def forward(self, x):
        y, z, inter_layers = self.model(x)
        out_m0, out_l1, out_l2, out_l3, out_fc = inter_layers
        t_out = self.teacher(x)['reps']
        return {
            'preds': y,
            'reps': [out_l1, out_l2, out_l3],  
            't_reps': t_out
        }
    
    def configure_optimizers(self):
        def lr_lambda(epoch):
            lr = self.lr
            if self.current_epoch >= 60: lr = lr * 0.2
            if self.current_epoch >= 120: lr = lr * 0.2
            if self.current_epoch >= 160: lr = lr * 0.2
            return lr

        optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, weight_decay=0.0005, momentum=0.9,
                                    nesterov=True)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return [optimizer], [scheduler]
        
    def predict_step(self, batch, batch_idx):
        y = self.forward(batch)

        t_reps, s_reps, sf_reps = None, None, None
        if self.save_reps:
            t_reps = [r.cpu() for r in y['t_reps']]
            s_reps = [r.cpu() for r in y['reps']]
            sf_reps = ['none']
        
        return {
            'preds':y['preds'],
            't_reps': t_reps,
            's_reps': s_reps,
            'sf_reps': sf_reps
        } 