import torch
import lightning as L

class VIDTrainer:
    def __init__(self, model, optimizer, scheduler=None, gradient_clip=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.gradient_clip = gradient_clip

    def train(self, train_dataloader, val_dataloader, epochs):
        trainer = L.Trainer(min_epochs=epochs, max_epochs=epochs, gradient_clip_val=self.gradient_clip)
        trainer.fit(model=self.model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader) 