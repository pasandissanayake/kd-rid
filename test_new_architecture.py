#!/usr/bin/env python3
"""
Test script to verify the new trainer architecture works correctly.
This script tests the config parsing, model creation, and trainer instantiation.
"""

import torch
from configs.cfg_utils import parse_config
from systems.wrncifar100 import Teacher, REDStudentNormalized, VIDStudent, TEDStudent, BaselineStudent
from trainers import RIDTrainer, VIDTrainer, TEDTrainer


def test_config_parsing():
    """Test that config parsing works correctly."""
    print("Testing config parsing...")
    try:
        config = parse_config('configs/test_cfg.yaml')
        print(f"✅ Config loaded successfully")
        print(f"   - Wandb logging: {config.wandb_log}")
        print(f"   - Batch size: {config.batch_size}")
        print(f"   - Layer pairs: {len(config.layer_pairs)}")
        print(f"   - Student trainer: {config.student_trainer.name}")
        return config
    except Exception as e:
        print(f"❌ Config parsing failed: {e}")
        return None


def test_model_creation(config):
    """Test that models can be created correctly."""
    print("\nTesting model creation...")
    
    try:
        # Test teacher creation
        teacher = Teacher(
            num_classes=config.student.n_classes,
            is_logging=False,  # Disable logging for test
            temperature=1.0,
            lr=0.1
        )
        print("✅ Teacher created successfully")
        
        # Test student creation
        students = {}
        for student_type in ['rid', 'vid', 'ted']:
            if student_type == 'rid':
                student = REDStudentNormalized(
                    num_classes=config.student.n_classes,
                    is_logging=False,
                    temperature=5.0,
                    lr=0.1,
                    init_method='kaiming_new',
                    teacher=teacher,
                    red_tf=None,
                    noise_fraction=0.0,
                    noise_std=10.0,
                    noise_is_replace=False,
                    alpha=[1.0, 10.0],
                    late_kd_epoch=None,
                    save_reps_path='./test_reps',
                    save_interval=50
                )
            elif student_type == 'vid':
                student = VIDStudent(
                    num_classes=config.student.n_classes,
                    is_logging=False,
                    temperature=5.0,
                    lr=0.1,
                    init_method='kaiming_new',
                    teacher=teacher,
                    noise_fraction=0.0,
                    noise_std=10.0,
                    noise_is_replace=False,
                    alpha=[1.0, 100.0],
                    save_reps_path='./test_reps',
                    save_interval=50
                )
            elif student_type == 'ted':
                bas_student = BaselineStudent(
                    num_classes=config.student.n_classes,
                    is_logging=False,
                    lr=0.1,
                    init_method='kaiming_new',
                    teacher=teacher,
                    save_reps_path='./test_reps',
                    save_interval=50
                )
                student = TEDStudent(
                    num_classes=config.student.n_classes,
                    is_logging=False,
                    temperature=5.0,
                    lr=0.1,
                    init_method='kaiming_new',
                    teacher=teacher,
                    trained_student=bas_student,
                    red_tf=None,
                    noise_fraction=0.0,
                    noise_std=10.0,
                    noise_is_replace=False,
                    alpha=[1.0, 10.0],
                    late_kd_epoch=None,
                    save_reps_path='./test_reps',
                    save_interval=50
                )
            
            students[student_type] = student
            print(f"✅ {student_type.upper()} student created successfully")
        
        return teacher, students
        
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return None, None


def test_trainer_creation(config, students):
    """Test that trainers can be created correctly."""
    print("\nTesting trainer creation...")
    
    try:
        trainers = {}
        for student_type, student in students.items():
            if student_type == 'rid':
                trainer = RIDTrainer(student, config, f'./test_logs_{student_type}')
            elif student_type == 'vid':
                trainer = VIDTrainer(student, config, f'./test_logs_{student_type}')
            elif student_type == 'ted':
                trainer = TEDTrainer(student, config, f'./test_logs_{student_type}')
            
            trainers[student_type] = trainer
            print(f"✅ {student_type.upper()} trainer created successfully")
        
        return trainers
        
    except Exception as e:
        print(f"❌ Trainer creation failed: {e}")
        return None


def test_forward_pass(students):
    """Test that models can perform forward passes."""
    print("\nTesting forward pass...")
    
    try:
        # Create dummy input
        dummy_input = torch.randn(2, 3, 32, 32)  # Batch of 2 CIFAR-100 images
        
        for student_type, student in students.items():
            student.eval()
            with torch.no_grad():
                outputs = student(dummy_input)
                
            # Check that outputs contain expected keys
            expected_keys = ['preds']
            if student_type in ['rid', 'ted']:
                expected_keys.extend(['sf_reps', 'tf_reps'])
            elif student_type == 'vid':
                expected_keys.extend(['sf_reps', 't_reps'])
            
            for key in expected_keys:
                if key not in outputs:
                    raise ValueError(f"Missing key '{key}' in {student_type} outputs")
            
            print(f"✅ {student_type.upper()} forward pass successful")
            print(f"   - Output shape: {outputs['preds'].shape}")
            print(f"   - Available keys: {list(outputs.keys())}")
        
        return True
        
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        return False


def main():
    """Run all tests."""
    print("🧪 Testing New Trainer Architecture")
    print("=" * 50)
    
    # Test 1: Config parsing
    config = test_config_parsing()
    if config is None:
        return
    
    # Test 2: Model creation
    teacher, students = test_model_creation(config)
    if students is None:
        return
    
    # Test 3: Trainer creation
    trainers = test_trainer_creation(config, students)
    if trainers is None:
        return
    
    # Test 4: Forward pass
    forward_success = test_forward_pass(students)
    if not forward_success:
        return
    
    print("\n🎉 All tests passed! The new architecture is working correctly.")
    print("\nTo run experiments, use:")
    print("  python main.py --exp rid --config configs/test_cfg.yaml")
    print("  python main.py --exp vid --config configs/test_cfg.yaml")
    print("  python main.py --exp ted --config configs/test_cfg.yaml")
    print("  python main.py --exp all --config configs/test_cfg.yaml")


if __name__ == '__main__':
    main()
