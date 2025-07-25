import torch
import lightning as L
import torch.nn.functional as F

class TEDTrainer:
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
            opt_s1_tf, opt_s1_sf, opt_s2 = self.model.optimizers()

            if self.model.current_epoch % self.model.steps_per_round < self.model.tf_steps_per_round:
                # train teacher filter
                self.model.toggle_optimizer(opt_s1_tf)
                sy = self.model.forward(x)
                tf_preds = sy['tf_preds']
                cce_loss_tf = F.cross_entropy(tf_preds[0], labels) + F.cross_entropy(tf_preds[1], labels) \
                            + F.cross_entropy(tf_preds[2], labels)
                self.model.manual_backward(cce_loss_tf)
                self.model.clip_gradients(opt_s1_tf, gradient_clip_val=self.gradient_clip)
                opt_s1_tf.step()
                opt_s1_tf.zero_grad()
                self.model.untoggle_optimizer(opt_s1_tf)

                self.model.toggle_optimizer(opt_s1_sf)
                sy = self.model.forward(x)
                sf_preds = sy['sf_preds']
                cce_loss_sf = F.cross_entropy(sf_preds[0], labels) + F.cross_entropy(sf_preds[1], labels) \
                            + F.cross_entropy(sf_preds[2], labels)
                self.model.manual_backward(cce_loss_sf)
                self.model.clip_gradients(opt_s1_sf, gradient_clip_val=self.gradient_clip)
                opt_s1_sf.step()
                opt_s1_sf.zero_grad()
                self.model.untoggle_optimizer(opt_s1_sf)
            else:
                # train student + student filter
                self.model.toggle_optimizer(opt_s2)    
                sy = self.model.forward(x)
                sf_reps = sy['sf_reps']
                tf_reps = sy['tf_reps']
                ord_loss = F.cross_entropy(sy['preds'], labels)
                dis_loss = torch.mean(torch.square(sf_reps[0]-tf_reps[0])) \
                         + torch.mean(torch.square(sf_reps[1]-tf_reps[1])) \
                         + torch.mean(torch.square(sf_reps[2]-tf_reps[2]))
                s_loss = self.model.alpha[0]*ord_loss + self.model.alpha[1]*dis_loss
                self.model.manual_backward(s_loss)
                self.model.clip_gradients(opt_s2, gradient_clip_val=self.gradient_clip)
                opt_s2.step()
                opt_s2.zero_grad()
                self.model.untoggle_optimizer(opt_s2)

    def train_model(self,
                    epochs:int,
                    gradient_clip,
                    train_dataloader,
                    val_dataloader,
                    n_rounds:int,
                    tf_step_ratio:float):
        self.gradient_clip = gradient_clip
        self.model.steps_per_round = int(epochs/n_rounds)
        self.model.tf_steps_per_round = tf_step_ratio * self.model.steps_per_round
        trainer = L.Trainer(min_epochs=epochs, max_epochs=epochs, gradient_clip_val=self.gradient_clip)
        trainer.fit(model=self.model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader) 