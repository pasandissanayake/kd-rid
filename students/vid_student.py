import torch
import torch.nn as nn
from models.base_model import BaseModel
from teachers.teacher import Teacher

class VIDStudent(BaseModel):
    def __init__(self, 
                 num_classes:float,
                 is_logging:bool,
                 temperature:float, 
                 lr:float,
                 init_method:str,
                 teacher:Teacher,
                 noise_fraction:float,
                 noise_std:float,
                 noise_is_replace:bool,
                 alpha:list,
                 save_reps_path:str,
                 save_interval:int):
        super().__init__(num_classes=num_classes, is_logging=is_logging, save_reps_path=save_reps_path,
                         save_interval=save_interval)

        self.ordinary_loss = tm.MeanMetric()
        self.distillation_loss = tm.MeanMetric()
        
        self.temp = temperature
        self.lr = lr
        self.alpha = alpha
        self.noise_fraction = noise_fraction
        self.noise_std = noise_std
        self.noise_is_replace = noise_is_replace

        self.model = WideResNet(depth=16, widen_factor=1, num_classes=num_classes, temperature=self.temp)

        self.filter1 = nn.Sequential(*[
            nn.Conv2d(16, 64, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1, stride=1, padding=0, bias=False)
        ])
        self.hsvaralpha1 = nn.Parameter(5* torch.ones((1,32,1,1)).cuda())

        self.filter2 = nn.Sequential(*[
            nn.Conv2d(32, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=1, stride=1, padding=0, bias=False),
        ])
        self.hsvaralpha2 = nn.Parameter(5* torch.ones((1,64,1,1)).cuda())
        
        self.filter3 = nn.Sequential(*[
            nn.Conv2d(64, 256, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=1, stride=1, padding=0, bias=False)
        ])
        self.hsvaralpha3 = nn.Parameter(5* torch.ones((1,128,1,1)).cuda())

        init_model_weights(self, method=init_method)
        self.teacher = teacher
        self.teacher.eval()
        self.teacher.freeze()
    
    def get_loss_fn(self, batch, batch_idx, expand=None):                
        def loss_fn(y, labels):
            ordinary_loss = F.cross_entropy(y['preds'], labels)

            hsvar1 = torch.log(1+torch.exp(self.hsvaralpha1)) + 1e-3
            hsvar2 = torch.log(1+torch.exp(self.hsvaralpha2)) + 1e-3
            hsvar3 = torch.log(1+torch.exp(self.hsvaralpha3)) + 1e-3
                        
            distill_loss = 0.5 * torch.mean(torch.log(hsvar1) + torch.square(y['t_reps'][0] - y['sf_reps'][0]) / hsvar1) \
               + 0.5 * torch.mean(torch.log(hsvar2) + torch.square(y['t_reps'][1] - y['sf_reps'][1]) / hsvar2) \
               + 0.5 * torch.mean(torch.log(hsvar3) + torch.square(y['t_reps'][2] - y['sf_reps'][2]) / hsvar3)
            
            loss = self.alpha[0] * ordinary_loss + self.alpha[1] * distill_loss
            if expand:
                return loss, ordinary_loss, distill_loss
            else:
                return loss
        
        return loss_fn

    def forward(self, x):
        y, z, inter_layers = self.model(x)
        out_m0, out_l1, out_l2, out_l3, out_fc = inter_layers
        
        # teacher outputs
        t_out = self.teacher(x)['reps']
        t_out[0] = corrupt_output(t_out[0], self.noise_fraction, self.noise_std, self.noise_is_replace)
        t_out[1] = corrupt_output(t_out[1], self.noise_fraction, self.noise_std, self.noise_is_replace)
        t_out[2] = corrupt_output(t_out[2], self.noise_fraction, self.noise_std, self.noise_is_replace)

        # mean(t|s)
        sf1 = self.filter1(out_l1)
        sf2 = self.filter2(out_l2)
        sf3 = self.filter3(out_l3)
        
        return {
            'preds': y,
            'logits': z, 
            'reps': [out_l1, out_l2, out_l3], 
            'sf_reps': [sf1, sf2, sf3], 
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
            sf_reps = [r.cpu() for r in y['sf_reps']]

        return {
            'preds':y['preds'],
            't_reps': t_reps,
            's_reps': s_reps,
            'sf_reps': sf_reps
        }
    
    
    def validation_step(self, batch, batch_idx):
        loss = super().validation_step(batch, batch_idx)
        x, labels = batch
        y = self.forward(x)
        expanded_loss_fn = self.get_loss_fn(batch, batch_idx, expand=True)
        loss, ordinary_loss, distill_loss = expanded_loss_fn(y, labels)
        self.ordinary_loss.update(ordinary_loss)
        self.distillation_loss.update(distill_loss)
        
    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        ordinary_loss_avg = self.ordinary_loss.compute()
        distillation_loss_avg = self.distillation_loss.compute()
        self.ordinary_loss.reset()
        self.distillation_loss.reset()
        if self.is_logging:
            wandb.log({
                'epoch': self.current_epoch + 1,
                'ordinary_loss': ordinary_loss_avg,
                'distill_loss': distillation_loss_avg
            })