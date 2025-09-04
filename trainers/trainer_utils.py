import lightning as L
import torch
import wandb
import torchmetrics as tm
from munch import Munch

trainers_list = {}

def register(name):
    def decorator(cls):
        trainers_list[name] = cls
        return cls
    return decorator


class BaseSystem(L.LightningModule):
    def __init__(self, cfg:Munch):
        super().__init__()
        self.cfg = cfg

        self.wandb_log = self.cfg.wandb_log
        self.debug = self.cfg.debug or self.cfg.debug_trainers
        self.n_classes = self.cfg.student.n_classes
        self.save_reps_interval = self.cfg.student_trainer.save_reps_interval
        self.save_model_interval = self.cfg.student_trainer.save_model_interval
        
        self.metrics = {
            "train_loss": tm.MeanMetric(),
            "valid_loss": tm.MeanMetric(),
            "train_acc": tm.classification.Accuracy(task='multiclass', num_classes=self.n_classes),
            "valid_acc": tm.classification.Accuracy(task='multiclass', num_classes=self.n_classes)
        }

        
        self.t_reps = []
        self.s_reps = []
        self.sf_reps = []
        self.labels = []

        self.save_interval = save_interval
        self.save_reps_path = save_reps_path if save_reps_path != '' else None
        self.save_reps = False
        if self.save_reps_path is not None:
            self.save_reps = True
            self.save_reps_path = create_dir(self.save_reps_path, safe_create=True)
            
    @abstractmethod
    def get_loss_fn(self, batch):
        pass
    
    def training_step(self, batch, batch_idx):
        x, labels = batch
        y = self.forward(x)
        loss_fn = self.get_loss_fn(batch, batch_idx)
        loss = loss_fn(y, labels)
        self.train_loss.update(loss)
        self.train_acc(self.predict_step(x, batch_idx)['preds'], labels)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, labels = batch
        y = self.forward(x)
        loss_fn = self.get_loss_fn(batch, batch_idx)
        loss = loss_fn(y, labels)
        self.valid_loss.update(loss)
        preds = self.predict_step(x, batch_idx)
        self.valid_acc(preds['preds'], labels)

        if self.save_reps:
            self.t_reps.extend(preds['t_reps'])
            self.s_reps.extend(preds['s_reps'])
            self.sf_reps.extend(preds['sf_reps'])
            self.labels.extend(labels.tolist())
        return loss

    def on_train_epoch_end(self):
        self.train_loss.compute()
        self.train_acc.compute()
        self.train_loss.reset()
        self.train_acc.reset()
        
    def on_validation_epoch_end(self):
        valid_loss = self.valid_loss.compute()
        valid_acc = self.valid_acc.compute()

        self.valid_loss.reset()
        self.valid_acc.reset()

        if self.save_reps and self.current_epoch % self.save_interval == 0:
            filename = f'{self.save_reps_path}/reps_{self.current_epoch}'
            with open(filename, 'wb') as file:
                pickle.dump(self.t_reps, file)
                pickle.dump(self.s_reps, file)
                pickle.dump(self.labels, file)

        self.t_reps = []
        self.s_reps = []
        self.sf_reps = []
        self.labels = []

        if self.is_logging:
            wandb.log({
                'epoch': self.current_epoch + 1,
                'valid_loss': valid_loss,
                'valid_acc': valid_acc
            })

    def train_model(self,
                    epochs:int,
                    gradient_clip:Union[float, None],
                    train_dataloader:torch.utils.data.DataLoader,
                    val_dataloader:torch.utils.data.DataLoader
                    )->None:
        trainer = L.Trainer(min_epochs=epochs, max_epochs=epochs, gradient_clip_val=gradient_clip)
        
        trainer.fit(model=self, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)