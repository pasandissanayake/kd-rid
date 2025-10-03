import torch
import torch.nn.functional as F
from typing import Dict, Any
from .base_trainer import BaseTrainer


class VIDTrainer(BaseTrainer):
    """
    VID (Variational Information Distillation) trainer.
    Implements VID-specific distillation loss with heteroscedastic uncertainty.
    """
    
    def __init__(self, model, config, log_dir: str = "./logs"):
        super().__init__(model, config, log_dir)
        
        # Initialize heteroscedastic variance parameters for each layer pair
        self.hsvaralphas = torch.nn.ParameterList([
            torch.nn.Parameter(5.0 * torch.ones(1, 1, 1, 1).to(self.device))
            for _ in range(len(self.layer_pairs))
        ])
        
        # Add hsvaralphas to model parameters
        for i, hsvaralpha in enumerate(self.hsvaralphas):
            setattr(self.model, f'hsvaralpha{i}', hsvaralpha)
    
    def compute_distill_term(self, student_rep: torch.Tensor, 
                           teacher_rep: torch.Tensor, 
                           layer_idx: int, 
                           pair_config: Dict[str, Any]) -> torch.Tensor:
        """
        Compute VID distillation term with heteroscedastic uncertainty.
        Note: VID uses t_reps (teacher raw) vs sf_reps (student filter).
        """
        if layer_idx >= len(self.hsvaralphas):
            return torch.tensor(0.0, device=self.device)
        
        hsvaralpha = self.hsvaralphas[layer_idx]
        hsvar = torch.log(1 + torch.exp(hsvaralpha)) + 1e-3
        
        # VID loss: 0.5 * (log(variance) + squared_error / variance)
        squared_error = torch.square(teacher_rep - student_rep)  # t_reps - sf_reps
        vid_term = 0.5 * torch.mean(torch.log(hsvar) + squared_error / hsvar)
        
        return vid_term
    
    def training_step(self, batch, batch_idx):
        """VID-specific training step."""
        x, labels = batch
        x, labels = x.to(self.device), labels.to(self.device)
        
        # Forward pass
        outputs = self.model(x)
        predictions = outputs['preds']
        
        # Task loss
        task_loss = F.cross_entropy(predictions, labels)
        
        # Distillation loss (VID uses t_reps vs sf_reps)
        distill_loss = 0.0
        if 't_reps' in outputs and 'sf_reps' in outputs:
            distill_loss = self.compute_distillation_loss(
                outputs['sf_reps'], outputs['t_reps']  # sf_reps vs t_reps
            )
        
        # Weighted total loss
        alpha = getattr(self.model, 'alpha', [1.0, 1.0])
        total_loss = alpha[0] * task_loss + alpha[1] * distill_loss
        
        # Log metrics
        self.train_loss.update(total_loss)
        self.train_acc(predictions, labels)
        
        # Log step metrics
        if batch_idx % 100 == 0:  # Log every 100 steps
            self.log_metrics({
                'train_loss': total_loss.item(),
                'task_loss': task_loss.item(),
                'distill_loss': distill_loss.item() if isinstance(distill_loss, torch.Tensor) else distill_loss,
                'train_acc': self.train_acc.compute().item()
            })
        
        return total_loss