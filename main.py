import argparse
import torch
import os
from pathlib import Path
from models.wideresnet import WideResNet
from models.resnet import ResNet
from models.model_utils import get_model_with_intermediate_reps
from models.model_utils import get_intermediate_layer_names



def get_dataloaders(config):
    """Create dataloaders based on config."""
    data = CIFAR100DataHandler('./data/cifar100')
    
    # Create subset dataset if specified
    if hasattr(config, 'samples_per_class') and config.samples_per_class > 0:
        s_train_data = SubsetDataset(data.train_data, samples_per_class=config.samples_per_class)
    else:
        s_train_data = data.train_data
    
    # Create dataloaders
    s_train_dl = torch.utils.data.DataLoader(
        s_train_data, 
        batch_size=config.batch_size, 
        shuffle=True,
        num_workers=2
    )
    t_train_dl = torch.utils.data.DataLoader(
        data.train_data, 
        batch_size=config.batch_size, 
        shuffle=False,
        num_workers=2
    )
    test_dl = torch.utils.data.DataLoader(
        data.test_data, 
        batch_size=config.test_batch_size, 
        shuffle=False, 
        num_workers=2
    )
    
    return t_train_dl, s_train_dl, test_dl, data


def create_teacher(config):
    """Create teacher model based on config."""
    teacher = Teacher(
        num_classes=config.student.n_classes,
        is_logging=config.wandb_log,
        temperature=config.teacher_trainer.args.get('temperature', 1.0),
        lr=config.teacher_trainer.lr
    )
    return teacher


def create_student(config, teacher, student_type='rid'):
    """Create student model based on config and type."""
    common_args = {
        'num_classes': config.student.n_classes,
        'is_logging': config.wandb_log,
        'temperature': config.student_trainer.args.get('temperature', 5.0),
        'lr': config.student_trainer.lr,
        'init_method': config.student_trainer.init_method,
        'teacher': teacher,
        'noise_fraction': config.student_trainer.args.get('noise_fraction', 0.0),
        'noise_std': config.student_trainer.args.get('noise_std', 10.0),
        'noise_is_replace': config.student_trainer.args.get('noise_is_replace', False),
        'alpha': config.student_trainer.args.get('alpha', [1.0, 10.0]),
        'late_kd_epoch': config.student_trainer.args.get('late_kd_epoch', None),
        'save_reps_path': f'{config.exp_save_dir}/reps_{student_type}',
        'save_interval': config.student_trainer.save_reps_interval
    }
    
    if student_type == 'rid':
        return REDStudentNormalized(
            red_tf=None,
            **common_args
        )
    elif student_type == 'vid':
        return VIDStudent(**common_args)
    elif student_type == 'ted':
        # For TED, we need a baseline student first
        bas_student = BaselineStudent(
            num_classes=config.student.n_classes,
            is_logging=config.wandb_log,
            lr=config.student_trainer.lr,
            init_method=config.student_trainer.init_method,
            teacher=teacher,
            save_reps_path=f'{config.exp_save_dir}/reps_bas',
            save_interval=config.student_trainer.save_reps_interval
        )
        
        return TEDStudent(
            trained_student=bas_student,
            red_tf=None,
            **common_args
        )
    else:
        raise ValueError(f"Unknown student type: {student_type}")


def create_trainer(config, student, student_type='rid'):
    """Create trainer based on config and student type."""
    log_dir = f'{config.exp_save_dir}/logs_{student_type}'
    
    if student_type == 'rid':
        return RIDTrainer(student, config, log_dir)
    elif student_type == 'vid':
        return VIDTrainer(student, config, log_dir)
    elif student_type == 'ted':
        return TEDTrainer(student, config, log_dir)
    else:
        raise ValueError(f"Unknown student type: {student_type}")


def train_teacher(config, teacher, t_train_dl, test_dl):
    """Train teacher model."""
    print("Training teacher...")
    
    # Use a simple trainer for teacher (or could use Lightning Trainer directly)
    from systems.system_utils import SystemModel
    
    # Create a simple trainer for teacher
    class TeacherTrainer:
        def __init__(self, model, config):
            self.model = model
            self.config = config
            
        def train_model(self, train_dl, val_dl, epochs, gradient_clip):
            trainer = torch.optim.SGD(self.model.parameters(), lr=self.config.teacher_trainer.lr)
            scheduler = torch.optim.lr_scheduler.StepLR(trainer, step_size=60, gamma=0.2)
            
            for epoch in range(epochs):
                self.model.train()
                for batch_idx, (x, labels) in enumerate(train_dl):
                    trainer.zero_grad()
                    outputs = self.model(x)
                    loss = torch.nn.functional.cross_entropy(outputs['preds'], labels)
                    loss.backward()
                    if gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                    trainer.step()
                
                scheduler.step()
                
                # Validation
                if epoch % 10 == 0:
                    self.model.eval()
                    with torch.no_grad():
                        val_loss = 0
                        correct = 0
                        total = 0
                        for x, labels in val_dl:
                            outputs = self.model(x)
                            val_loss += torch.nn.functional.cross_entropy(outputs['preds'], labels).item()
                            _, predicted = outputs['preds'].max(1)
                            total += labels.size(0)
                            correct += predicted.eq(labels).sum().item()
                        
                        print(f'Epoch {epoch}: Val Loss: {val_loss/len(val_dl):.4f}, Val Acc: {100.*correct/total:.2f}%')
    
    teacher_trainer = TeacherTrainer(teacher, config)
    teacher_trainer.train_model(t_train_dl, test_dl, config.teacher_trainer.epochs, config.teacher_trainer.gradient_clip)
    
    # Save teacher
    os.makedirs(f'{config.exp_save_dir}/models', exist_ok=True)
    torch.save(teacher.state_dict(), f'{config.exp_save_dir}/models/teacher.pt')
    print("Teacher saved!")


def train_student(config, student, student_type, s_train_dl, test_dl):
    """Train student model using the new trainer architecture."""
    print(f"Training {student_type.upper()} student...")
    
    # Create trainer
    trainer = create_trainer(config, student, student_type)
    
    # Train using the new trainer architecture
    if student_type == 'ted':
        trainer.train_model(
            s_train_dl, 
            test_dl, 
            config.student_trainer.epochs,
            config.student_trainer.gradient_clip,
            config.student_trainer.n_rounds,
            config.student_trainer.tf_step_ratio
        )
    else:
        trainer.train_model(
            s_train_dl, 
            test_dl, 
            config.student_trainer.epochs,
            config.student_trainer.gradient_clip
        )
    
    # Save student
    os.makedirs(f'{config.exp_save_dir}/models', exist_ok=True)
    torch.save(student.state_dict(), f'{config.exp_save_dir}/models/{student_type}_student.pt')
    print(f"{student_type.upper()} student saved!")


def main():
    parser = argparse.ArgumentParser(description='Run KD experiments with config-driven training')
    parser.add_argument('--config', type=str, default='configs/test_cfg.yaml', help='Path to config file')
    parser.add_argument('--exp', type=str, required=True, choices=['rid', 'vid', 'ted', 'all'], help='Experiment to run')
    parser.add_argument('--samples_per_class', type=int, default=500, help='Samples per class for subset dataset')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--test_batch_size', type=int, default=100, help='Test batch size')
    args = parser.parse_args()

    # Load config
    config = parse_config(args.config)
    
    # Override config with command line args
    config.samples_per_class = args.samples_per_class
    config.batch_size = args.batch_size
    config.test_batch_size = args.test_batch_size
    
    # Create experiment directory
    os.makedirs(config.exp_save_dir, exist_ok=True)
    
    # Get dataloaders
    t_train_dl, s_train_dl, test_dl, data = get_dataloaders(config)
    print(f"Data loaded: {len(s_train_dl.dataset)} train samples, {len(test_dl.dataset)} test samples")
    
    # Create and train teacher
    teacher = create_teacher(config)
    train_teacher(config, teacher, t_train_dl, test_dl)
    
    # Train students based on experiment type
    experiments = ['rid', 'vid', 'ted'] if args.exp == 'all' else [args.exp]
    
    for exp_type in experiments:
        print(f"\n{'='*50}")
        print(f"Starting {exp_type.upper()} experiment")
        print(f"{'='*50}")
        
        # Create student
        student = create_student(config, teacher, exp_type)
        
        # Train student
        train_student(config, student, exp_type, s_train_dl, test_dl)
        
        print(f"{exp_type.upper()} experiment completed!")
    
    print("\nAll experiments completed!")


if __name__ == '__main__':
    main()