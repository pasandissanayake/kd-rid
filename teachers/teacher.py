import torch
import torch.nn as nn
from models.wideresnet import WideResNet
from models.base_model import BaseModel
from models.base_model import corrupt_output, init_model_weights


class Teacher(BaseModel):
    def __init__(self, 
                num_classes:float,
                is_logging:bool,
                temperature:float,
                lr:float,
                ) -> None:
        super().__init__(num_classes=num_classes, is_logging=is_logging, save_reps_path=None, 
                         save_interval=0
                        )
        self.is_logging = is_logging
        self.temp = temperature
        self.lr = lr
        
        self.model = WideResNet(depth=40, widen_factor=2, num_classes=num_classes, temperature=self.temp)
        # init_model_weights(self, method='kaiming')
        init_model_weights(self, method='kaiming')
        

    def get_loss_fn(self, batch, expand):
        def loss_fn(out, labels):
            loss = F.cross_entropy(out['preds'], labels)
            return loss
        return loss_fn
        

    def forward(self, x):
        y, z, inter_layers = self.model(x)
        out_m0, out_l1, out_l2, out_l3, out_fc = inter_layers
        return {'preds': y, 
                'logits': z,
                'reps': [out_l1, out_l2, out_l3]
        }
    

    def configure_optimizers(self):
        def lr_lambda(epoch):
                lr = self.lr
                if self.current_epoch >=  60: lr = lr * 0.2
                if self.current_epoch >= 120: lr = lr * 0.2
                if self.current_epoch >= 160: lr = lr * 0.2
                # if self.current_epoch >= 60: lr = lr * 0.5
                # if self.current_epoch >= 120: lr = lr * 0.5
                return lr

        optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, weight_decay=0.0005, momentum=0.9, nesterov=True)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        return[optimizer], [scheduler]
        

    def predict_step(self, batch, batch_idx):
        out = self.forward(batch)
        return {'preds': out['preds']}
    



class REDTeacherFilter(BaseModel):
    def __init__(self, 
                 num_classes:int,
                 is_logging:bool,
                 lr:float,
                 init_method:str,
                 teacher:Teacher,
                 noise_fraction:float, 
                 noise_std:float,
                 noise_is_replace:bool,
                 with_classification_head:bool):
        super().__init__(num_classes=num_classes, 
                         is_logging=is_logging, 
                         save_reps_path=None, 
                         save_interval=0)
        self.is_logging = is_logging
        self.lr = lr
        self.noise_fraction = noise_fraction
        self.noise_std = noise_std
        self.noise_is_replace = noise_is_replace
        self.with_classification_head = with_classification_head

        self.filter1t = nn.Sequential(*[
            nn.Conv2d(32, 32, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0, bias=False)
        ])

        self.filter2t = nn.Sequential(*[
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1, stride=1, padding=0, bias=False)
        ])

        self.filter3t = nn.Sequential(*[
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=1, stride=1, padding=0, bias=False)
        ])

        if self.with_classification_head:
            self.filterhead1 = nn.Sequential(*[
                                    nn.Flatten(),
                                    nn.ReLU(),
                                    nn.Linear(16*32*32, num_classes),
                                ])
            self.filterhead2 = nn.Sequential(*[
                                    nn.Flatten(),
                                    nn.ReLU(),
                                    nn.Linear(32*16*16, num_classes),
                                ])
            self.filterhead3 = nn.Sequential(*[
                                    nn.Flatten(),
                                    nn.ReLU(),
                                    nn.Linear(64*8*8, num_classes),
                                ])
        init_model_weights(self, method=init_method)

        self.teacher = teacher
        self.teacher.eval()
        self.teacher.freeze()


    def forward(self, x):
        t_out = self.teacher(x)['reps']
        t_out[0] = corrupt_output(t_out[0], self.noise_fraction, self.noise_std, self.noise_is_replace)
        t_out[1] = corrupt_output(t_out[1], self.noise_fraction, self.noise_std, self.noise_is_replace)
        t_out[2] = corrupt_output(t_out[2], self.noise_fraction, self.noise_std, self.noise_is_replace)

        t1 = self.filter1t(t_out[0])
        t2 = self.filter2t(t_out[1])
        t3 = self.filter3t(t_out[2])

        if self.with_classification_head:
            p1 = self.filterhead1(t1)
            p2 = self.filterhead2(t2)
            p3 = self.filterhead3(t3)
        else:
            p1, p2, p3 = None, None, None

        return {
            'raw': t_out,
            'filter': [t1, t2, t3],
            'classifier': [p1, p2, p3]
        }
    

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.lr)
    

    def get_loss_fn(self, batch, batch_idx):
        def loss_fn(out, labels):
            p1, p2, p3 = out['classifier']
            loss = F.cross_entropy(p1, labels) + F.cross_entropy(p2, labels) + F.cross_entropy(p3, labels)
            return loss
        return loss_fn
    

    def predict_step(self, batch, batch_idx):
        out = self.forward(batch)
        return torch.sum(torch.stack(out['classifier']), dim=0)
    

    def train_model(self,
                    epochs:int,
                    gradient_clip:int,
                    train_dataloader:torch.utils.data.DataLoader,
                    val_dataloader:torch.utils.data.DataLoader
                    )->None:
        
        if self.with_classification_head:
            super().train_model(epochs=epochs,
                              gradient_clip=gradient_clip,
                              train_dataloader=train_dataloader,
                              val_dataloader=val_dataloader)
        else:
            print(f'REDTeacherFilter attempt to train with with_classification_head={self.with_classification_head}')