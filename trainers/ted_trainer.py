import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional
from .base_trainer import BaseTrainer


class TEDTrainer(BaseTrainer):
    """
    TED (Teacher-Student Distillation) trainer.
    Implements TED-specific training with alternating teacher filter and student training phases.
    """
    
    def __init__(self, model, config, log_dir: str = "./logs"):
        super().__init__(model, config, log_dir)
        
        # TED-specific parameters
        self.n_rounds = getattr(config.student_trainer, 'n_rounds', 1)
        self.tf_step_ratio = getattr(config.student_trainer, 'tf_step_ratio', 0.125)
        self.steps_per_round = 0
        self.tf_steps_per_round = 0
        
    def compute_distill_term(self, student_rep: torch.Tensor, 
                           teacher_rep: torch.Tensor, 
                           layer_idx: int, 
                           pair_config: Dict[str, Any]) -> torch.Tensor:
        """
        Compute TED distillation term using L2 loss.
        Note: TED uses sf_reps (student filter) vs tf_reps (teacher filter).
        """
        # TED uses simple L2 loss between student filter and teacher filter representations
        l2_loss = torch.mean(torch.square(student_rep - teacher_rep))
        return l2_loss
    
    def training_step(self, batch, batch_idx):
        """TED-specific training step with alternating phases."""
        x, labels = batch
        x, labels = x.to(self.device), labels.to(self.device)
        
        # Check if we need to train teacher filter (for TED with filters)
        if hasattr(self.model, 'pretrained_red_tf') and not self.model.pretrained_red_tf:
            # TED alternating training
            self._ted_alternating_training(x, labels)
        else:
            # Standard training
            super().training_step(batch, batch_idx)
    
    def _ted_alternating_training(self, x, labels):
        """TED alternating training between teacher filter and student phases."""
        if not hasattr(self.model, 'optimizers'):
            return
            
        opt_s1_tf, opt_s1_sf, opt_s2 = self.model.optimizers()
        
        # Check if we're in teacher filter training phase
        if self.current_epoch % self.steps_per_round < self.tf_steps_per_round:
            # Phase 1: Train teacher filter
            self._train_teacher_filter(x, labels, opt_s1_tf)
            
            # Phase 2: Train student filter
            self._train_student_filter(x, labels, opt_s1_sf)
        else:
            # Phase 3: Train student + student filter
            self._train_student_and_filter(x, labels, opt_s2)
    
    def _train_teacher_filter(self, x, labels, optimizer):
        """Train teacher filter component."""
        self.model.toggle_optimizer(optimizer)
        
        outputs = self.model(x)
        tf_preds = outputs['tf_preds']
        
        # Classification loss for teacher filter
        cce_loss = sum(F.cross_entropy(pred, labels) for pred in tf_preds)
        
        self.model.manual_backward(cce_loss)
        if hasattr(self.model, 'clip_gradients'):
            self.model.clip_gradients(optimizer, gradient_clip_val=self.config.student_trainer.gradient_clip)
        optimizer.step()
        optimizer.zero_grad()
        self.model.untoggle_optimizer(optimizer)
    
    def _train_student_filter(self, x, labels, optimizer):
        """Train student filter component."""
        self.model.toggle_optimizer(optimizer)
        
        outputs = self.model(x)
        sf_preds = outputs['sf_preds']
        
        # Classification loss for student filter
        cce_loss = sum(F.cross_entropy(pred, labels) for pred in sf_preds)
        
        self.model.manual_backward(cce_loss)
        if hasattr(self.model, 'clip_gradients'):
            self.model.clip_gradients(optimizer, gradient_clip_val=self.config.student_trainer.gradient_clip)
        optimizer.step()
        optimizer.zero_grad()
        self.model.untoggle_optimizer(optimizer)
    
    def _train_student_and_filter(self, x, labels, optimizer):
        """Train student and student filter components together."""
        self.model.toggle_optimizer(optimizer)
        
        outputs = self.model(x)
        predictions = outputs['preds']
        sf_reps = outputs['sf_reps']
        tf_reps = outputs['tf_reps']
        
        # Task loss
        task_loss = F.cross_entropy(predictions, labels)
        
        # Distillation loss (TED uses sf_reps vs tf_reps)
        distill_loss = self.compute_distillation_loss(sf_reps, tf_reps)
        
        # Weighted total loss
        alpha = getattr(self.model, 'alpha', [1.0, 1.0])
        total_loss = alpha[0] * task_loss + alpha[1] * distill_loss
        
        self.model.manual_backward(total_loss)
        if hasattr(self.model, 'clip_gradients'):
            self.model.clip_gradients(optimizer, gradient_clip_val=self.config.student_trainer.gradient_clip)
        optimizer.step()
        optimizer.zero_grad()
        self.model.untoggle_optimizer(optimizer)
    
    def train_model(self, train_dataloader, val_dataloader, epochs: int, 
                   gradient_clip: Optional[float] = None, n_rounds: int = 1, 
                   tf_step_ratio: float = 0.125):
        """TED-specific training with round-based scheduling."""
        # Set TED-specific parameters
        self.n_rounds = n_rounds
        self.tf_step_ratio = tf_step_ratio
        self.steps_per_round = epochs // n_rounds
        self.tf_steps_per_round = int(tf_step_ratio * self.steps_per_round)
        
        # Call parent training method
        super().train_model(train_dataloader, val_dataloader, epochs, gradient_clip)