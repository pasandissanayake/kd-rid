import torch
import lightning as L
import torch.nn.functional as F

class REDTrainer:
    def __init__(self, model, optimizer, scheduler=None, gradient_clip=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.gradient_clip = gradient_clip

    def training_step(self, batch, batch_idx):
        if self.model.pretrained_red_tf:
            super(type(self.model), self.model).training_step(batch=batch, batch_idx=batch_idx)
        else:
            x, labels = batch
            opt_s, opt_t = self.model.optimizers()

            # train teacher filter
            self.model.toggle_optimizer(opt_t)
            var1 = torch.log(1+torch.exp(self.model.varalpha1)) + 1e-3
            var2 = torch.log(1+torch.exp(self.model.varalpha2)) + 1e-3
            var3 = torch.log(1+torch.exp(self.model.varalpha3)) + 1e-3
            sy = self.model.forward(x)
            sf_reps = sy['sf_reps']
            tf_reps = sy['tf_reps']
            tf_preds = sy['tf_preds']
            
            cce_loss = F.cross_entropy(tf_preds[0], labels) + F.cross_entropy(tf_preds[1], labels) \
                        + F.cross_entropy(tf_preds[2], labels)
            dis_loss = torch.mean(torch.log(var1) + torch.square(sf_reps[0]-tf_reps[0]) / var1) \
                    + torch.mean(torch.log(var2) + torch.square(sf_reps[1]-tf_reps[1]) / var2) \
                    + torch.mean(torch.log(var3) + torch.square(sf_reps[2]-tf_reps[2]) / var3)
            tf_loss = cce_loss + dis_loss
    
            self.model.manual_backward(tf_loss)
            self.model.clip_gradients(opt_t, gradient_clip_val=self.gradient_clip)
            opt_t.step()
            opt_t.zero_grad()
            self.model.untoggle_optimizer(opt_t)

            # train student + student filter
            self.model.toggle_optimizer(opt_s)    
            var1 = torch.log(1+torch.exp(self.model.varalpha1)) + 1e-3
            var2 = torch.log(1+torch.exp(self.model.varalpha2)) + 1e-3
            var3 = torch.log(1+torch.exp(self.model.varalpha3)) + 1e-3    
            sy = self.model.forward(x)
            sf_reps = sy['sf_reps']
            tf_reps = sy['tf_reps']
            ord_loss = F.cross_entropy(sy['preds'], labels)
            dis_loss = torch.mean(var1**2 + torch.square(sf_reps[0]-tf_reps[0]) / var1) \
                    + torch.mean(var2**2 + torch.square(sf_reps[1]-tf_reps[1]) / var2) \
                    + torch.mean(var3**2 + torch.square(sf_reps[2]-tf_reps[2]) / var3)
            s_loss = self.model.alpha[0]*ord_loss + self.model.alpha[1]*dis_loss
            self.model.manual_backward(s_loss)
            self.model.clip_gradients(opt_s, gradient_clip_val=self.gradient_clip)
            opt_s.step()
            opt_s.zero_grad()
            self.model.untoggle_optimizer(opt_s)

    def train_model(self,
                    epochs:int,
                    gradient_clip,
                    train_dataloader,
                    val_dataloader):
        self.gradient_clip = gradient_clip
        # You may want to implement a custom loop here if not using Lightning's Trainer
        trainer = L.Trainer(min_epochs=epochs, max_epochs=epochs, gradient_clip_val=self.gradient_clip)
        trainer.fit(model=self.model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader) 

        