import torch
import torch.nn.functional as F
import lightning as L
import wandb
import os
import json
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union
import torchmetrics as tm
from datetime import datetime


class BaseTrainer(ABC):
    """
    Base trainer class that handles logging to both local file and W&B based on config.
    Provides dynamic layer pair distillation loss computation.
    """
    
    def __init__(self, model, config, log_dir: str = "./logs"):
        self.model = model
        self.config = config
        self.log_dir = log_dir
        self.device = next(model.parameters()).device
        
        # Setup logging
        self.setup_logging()
        
        # Extract layer pairs from config
        self.layer_pairs = self._extract_layer_pairs()
        
        # Metrics
        self.train_loss = tm.MeanMetric()
        self.val_loss = tm.MeanMetric()
        self.train_acc = tm.classification.Accuracy(task='multiclass', num_classes=config.student.n_classes)
        self.val_acc = tm.classification.Accuracy(task='multiclass', num_classes=config.student.n_classes)
        
        # Logging state
        self.current_epoch = 0
        self.global_step = 0
        
    def setup_logging(self):
        """Setup logging directories and W&B if enabled."""
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Local file logging
        self.log_file = os.path.join(self.log_dir, "training.log")
        
        # W&B logging
        if hasattr(self.config, 'wandb_log') and self.config.wandb_log:
            wandb.init(
                project=getattr(self.config, 'project_name', 'kd-experiments'),
                name=getattr(self.config, 'experiment_name', f'exp_{datetime.now().strftime("%Y%m%d_%H%M%S")}'),
                config=dict(self.config)
            )
            self.use_wandb = True
        else:
            self.use_wandb = False
            
    def _extract_layer_pairs(self) -> List[Dict[str, Any]]:
        """Extract layer pairs from config for dynamic distillation."""
        layer_pairs = []
        
        # Try to get layer pairs directly from config
        if hasattr(self.config, 'layer_pairs'):
            layer_pairs = self.config.layer_pairs
        # Otherwise, extract from teacher and student hooks
        elif hasattr(self.config, 'teacher') and hasattr(self.config, 'student'):
            teacher_hooks = getattr(self.config.teacher, 'hooks', [])
            student_hooks = getattr(self.config.student, 'hooks', [])
            
            if len(teacher_hooks) == len(student_hooks):
                for i, (t_hook, s_hook) in enumerate(zip(teacher_hooks, student_hooks)):
                    layer_pairs.append({
                        'teacher_hook': t_hook,
                        'student_hook': s_hook,
                        'layer_idx': i
                    })
        
        # Default to 3 layers if nothing specified
        if not layer_pairs:
            layer_pairs = [{'layer_idx': i} for i in range(3)]
            
        return layer_pairs
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to both local file and W&B."""
        if step is None:
            step = self.global_step
            
        # Local file logging
        log_entry = {
            'step': step,
            'epoch': self.current_epoch,
            'timestamp': datetime.now().isoformat(),
            **metrics
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
        
        # W&B logging
        if self.use_wandb:
            wandb.log(metrics, step=step)
    
    def compute_distillation_loss(self, student_reps: List[torch.Tensor], 
                                teacher_reps: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute distillation loss using dynamic layer pairs.
        Subclasses should implement compute_distill_term for specific loss types.
        
        Note: The actual representation types depend on the distillation method:
        - RID: sf_reps (student filter) vs tf_reps (teacher filter)
        - VID: sf_reps (student filter) vs t_reps (teacher raw)
        - TED: sf_reps (student filter) vs tf_reps (teacher filter)
        """
        total_loss = 0.0
        
        for pair in self.layer_pairs:
            layer_idx = pair['layer_idx']
            
            if layer_idx < len(student_reps) and layer_idx < len(teacher_reps):
                student_rep = student_reps[layer_idx]
                teacher_rep = teacher_reps[layer_idx]
                
                distill_term = self.compute_distill_term(
                    student_rep, teacher_rep, layer_idx, pair
                )
                total_loss += distill_term
        
        return total_loss
    
    @abstractmethod
    def compute_distill_term(self, student_rep: torch.Tensor, 
                           teacher_rep: torch.Tensor, 
                           layer_idx: int, 
                           pair_config: Dict[str, Any]) -> torch.Tensor:
        """
        Compute distillation term for a specific layer pair.
        Must be implemented by subclasses for specific distillation types.
        """
        pass
    
    def training_step(self, batch, batch_idx):
        """Standard training step with logging."""
        x, labels = batch
        x, labels = x.to(self.device), labels.to(self.device)
        
        # Forward pass
        outputs = self.model(x)
        predictions = outputs['preds']
        
        # Compute losses
        task_loss = F.cross_entropy(predictions, labels)
        
        # Compute distillation loss if teacher reps available
        distill_loss = 0.0
        if 'student_reps' in outputs and 'teacher_reps' in outputs:
            distill_loss = self.compute_distillation_loss(
                outputs['student_reps'], outputs['teacher_reps']
            )
        
        # Total loss
        total_loss = task_loss + distill_loss
        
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
    
    def validation_step(self, batch, batch_idx):
        """Standard validation step with logging."""
        x, labels = batch
        x, labels = x.to(self.device), labels.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(x)
            predictions = outputs['preds']
            
            # Compute losses
            task_loss = F.cross_entropy(predictions, labels)
            
            # Compute distillation loss if teacher reps available
            distill_loss = 0.0
            if 'student_reps' in outputs and 'teacher_reps' in outputs:
                distill_loss = self.compute_distillation_loss(
                    outputs['student_reps'], outputs['teacher_reps']
                )
            
            total_loss = task_loss + distill_loss
            
            # Update metrics
            self.val_loss.update(total_loss)
            self.val_acc(predictions, labels)
    
    def on_epoch_end(self):
        """Called at the end of each epoch."""
        # Compute epoch metrics
        train_loss = self.train_loss.compute()
        val_loss = self.val_loss.compute()
        train_acc = self.train_acc.compute()
        val_acc = self.val_acc.compute()
        
        # Log epoch metrics
        self.log_metrics({
            'epoch_train_loss': train_loss.item(),
            'epoch_val_loss': val_loss.item(),
            'epoch_train_acc': train_acc.item(),
            'epoch_val_acc': val_acc.item()
        })
        
        # Reset metrics
        self.train_loss.reset()
        self.val_loss.reset()
        self.train_acc.reset()
        self.val_acc.reset()
        
        self.current_epoch += 1
    
    def train_model(self, train_dataloader, val_dataloader, epochs: int, 
                   gradient_clip: Optional[float] = None):
        """Main training loop."""
        self.model.train()
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Training
            for batch_idx, batch in enumerate(train_dataloader):
                self.training_step(batch, batch_idx)
                self.global_step += 1
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_dataloader):
                    self.validation_step(batch, batch_idx)
            
            self.model.train()
            self.on_epoch_end()
        
        # Close W&B if used
        if self.use_wandb:
            wandb.finish()
