import torch
import torch.nn.functional as F
from typing import Dict, Any
from .base_trainer import BaseTrainer


class RIDTrainer(BaseTrainer):
    """
    RID (Robust Information Distillation) trainer.
    Implements RID-specific distillation loss with learnable variance parameters.
    """
    
    def __init__(self, model, config, log_dir: str = "./logs"):
        super().__init__(model, config, log_dir)
        
        # Initialize learnable variance parameters for each layer pair
        self.varalphas = torch.nn.ParameterList([
            torch.nn.Parameter(5.0 * torch.ones(1, 1, 1, 1).to(self.device))
            for _ in range(len(self.layer_pairs))
        ])
        
        # Add varalphas to model parameters
        for i, varalpha in enumerate(self.varalphas):
            setattr(self.model, f'varalpha{i}', varalpha)
    
    def compute_distill_term(self, student_rep: torch.Tensor, 
                           teacher_rep: torch.Tensor, 
                           layer_idx: int, 
                           pair_config: Dict[str, Any]) -> torch.Tensor:
        """
        Compute RID distillation term with learnable variance.
        Note: This is for student training phase. Teacher filter phase uses different loss.
        """
        if layer_idx >= len(self.varalphas):
            return torch.tensor(0.0, device=self.device)
        
        varalpha = self.varalphas[layer_idx]
        var = torch.log(1 + torch.exp(varalpha)) + 1e-3
        
        # RID loss for student training: var^2 + squared_error / var
        squared_error = torch.square(student_rep - teacher_rep)
        rid_term = torch.mean(var**2 + squared_error / var)
        
        return rid_term
    
    def training_step(self, batch, batch_idx):
        """RID-specific training step with teacher filter training."""
        x, labels = batch
        x, labels = x.to(self.device), labels.to(self.device)
        
        # Check if we need to train teacher filter (for RID with filters)
        if hasattr(self.model, 'pretrained_red_tf') and not self.model.pretrained_red_tf:
            # Train teacher filter first
            self._train_teacher_filter(x, labels)
            
            # Train student + student filter
            self._train_student_and_filter(x, labels)
        else:
            # Standard training
            super().training_step(batch, batch_idx)
    
    def _train_teacher_filter(self, x, labels):
        """Train teacher filter component."""
        if not hasattr(self.model, 'optimizers'):
            return
            
        opt_s, opt_t = self.model.optimizers()
        
        # Train teacher filter
        self.model.toggle_optimizer(opt_t)
        
        outputs = self.model(x)
        sf_reps = outputs['sf_reps']
        tf_reps = outputs['tf_reps']
        tf_preds = outputs['tf_preds']
        
        # Classification loss for teacher filter
        cce_loss = sum(F.cross_entropy(pred, labels) for pred in tf_preds)
        
        # Distillation loss for teacher filter (different from student training)
        distill_loss = 0.0
        for i, pair in enumerate(self.layer_pairs):
            if i < len(sf_reps) and i < len(tf_reps):
                varalpha = self.varalphas[i]
                var = torch.log(1 + torch.exp(varalpha)) + 1e-3
                
                squared_error = torch.square(sf_reps[i] - tf_reps[i])
                # Teacher filter phase: log(var) + squared_error / var
                rid_term = torch.mean(torch.log(var) + squared_error / var)
                distill_loss += rid_term
        
        tf_loss = cce_loss + distill_loss
        
        self.model.manual_backward(tf_loss)
        if hasattr(self.model, 'clip_gradients'):
            self.model.clip_gradients(opt_t, gradient_clip_val=self.config.student_trainer.gradient_clip)
        opt_t.step()
        opt_t.zero_grad()
        self.model.untoggle_optimizer(opt_t)
    
    def _train_student_and_filter(self, x, labels):
        """Train student and student filter components."""
        if not hasattr(self.model, 'optimizers'):
            return
            
        opt_s, opt_t = self.model.optimizers()
        
        # Train student + student filter
        self.model.toggle_optimizer(opt_s)
        
        outputs = self.model(x)
        predictions = outputs['preds']
        sf_reps = outputs['sf_reps']
        tf_reps = outputs['tf_reps']
        
        # Task loss
        task_loss = F.cross_entropy(predictions, labels)
        
        # Distillation loss for student training (uses compute_distill_term)
        distill_loss = self.compute_distillation_loss(sf_reps, tf_reps)
        
        # Weighted loss
        alpha = getattr(self.model, 'alpha', [1.0, 1.0])
        total_loss = alpha[0] * task_loss + alpha[1] * distill_loss
        
        self.model.manual_backward(total_loss)
        if hasattr(self.model, 'clip_gradients'):
            self.model.clip_gradients(opt_s, gradient_clip_val=self.config.student_trainer.gradient_clip)
        opt_s.step()
        opt_s.zero_grad()
        self.model.untoggle_optimizer(opt_s)