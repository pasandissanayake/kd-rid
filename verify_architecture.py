#!/usr/bin/env python3
"""
Architecture verification script that doesn't require torch to be installed.
This script checks file structure, imports, and configuration consistency.
"""

import os
import sys
from pathlib import Path


def check_file_structure():
    """Check that the file structure is correct."""
    print("🔍 Checking file structure...")
    
    required_files = [
        'main.py',
        'configs/test_cfg.yaml',
        'configs/cfg_utils.py',
        'trainers/__init__.py',
        'trainers/base_trainer.py',
        'trainers/rid_trainer.py',
        'trainers/vid_trainer.py',
        'trainers/ted_trainer.py',
        'systems/wrncifar100.py',
        'systems/system_utils.py',
        'data/cifar100_data_handler.py',
        'data/data_utils.py'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    else:
        print("✅ All required files present")
        return True


def check_redundant_folders():
    """Check that redundant folders have been removed."""
    print("\n🔍 Checking for redundant folders...")
    
    redundant_folders = ['teachers', 'students']
    found_redundant = []
    
    for folder in redundant_folders:
        if os.path.exists(folder):
            found_redundant.append(folder)
    
    if found_redundant:
        print(f"❌ Found redundant folders: {found_redundant}")
        return False
    else:
        print("✅ No redundant folders found")
        return True


def check_old_trainer_files():
    """Check that old trainer files have been removed."""
    print("\n🔍 Checking for old trainer files...")
    
    old_files = [
        'trainers/vanilla_trainer.py',
        'trainers/trainer_utils.py'
    ]
    
    found_old = []
    for file_path in old_files:
        if os.path.exists(file_path):
            found_old.append(file_path)
    
    if found_old:
        print(f"❌ Found old trainer files: {found_old}")
        return False
    else:
        print("✅ No old trainer files found")
        return True


def check_imports():
    """Check that imports work correctly (without executing)."""
    print("\n🔍 Checking import structure...")
    
    try:
        # Check main.py imports
        with open('main.py', 'r') as f:
            main_content = f.read()
        
        required_imports = [
            'from data.cifar100_data_handler import CIFAR100DataHandler',
            'from data.data_utils import SubsetDataset',
            'from systems.wrncifar100 import Teacher, REDStudentNormalized, VIDStudent, TEDStudent, BaselineStudent',
            'from trainers import RIDTrainer, VIDTrainer, TEDTrainer',
            'from configs.cfg_utils import parse_config'
        ]
        
        missing_imports = []
        for import_line in required_imports:
            if import_line not in main_content:
                missing_imports.append(import_line)
        
        if missing_imports:
            print(f"❌ Missing imports in main.py: {missing_imports}")
            return False
        
        # Check trainer __init__.py
        with open('trainers/__init__.py', 'r') as f:
            init_content = f.read()
        
        required_exports = ['BaseTrainer', 'RIDTrainer', 'VIDTrainer', 'TEDTrainer']
        missing_exports = []
        for export in required_exports:
            if export not in init_content:
                missing_exports.append(export)
        
        if missing_exports:
            print(f"❌ Missing exports in trainers/__init__.py: {missing_exports}")
            return False
        
        print("✅ Import structure looks correct")
        return True
        
    except Exception as e:
        print(f"❌ Error checking imports: {e}")
        return False


def check_config_consistency():
    """Check that config file is consistent."""
    print("\n🔍 Checking config consistency...")
    
    try:
        with open('configs/test_cfg.yaml', 'r') as f:
            config_content = f.read()
        
        # Check for n_classes consistency
        if 'n_classes: 100' not in config_content:
            print("❌ Config file doesn't have consistent n_classes: 100")
            return False
        
        # Check for required sections
        required_sections = [
            'layer_pairs:',
            'wandb_log: True',
            'student_trainer:',
            'teacher_trainer:'
        ]
        
        missing_sections = []
        for section in required_sections:
            if section not in config_content:
                missing_sections.append(section)
        
        if missing_sections:
            print(f"❌ Missing config sections: {missing_sections}")
            return False
        
        print("✅ Config file looks consistent")
        return True
        
    except Exception as e:
        print(f"❌ Error checking config: {e}")
        return False


def check_syntax():
    """Check that Python files have correct syntax."""
    print("\n🔍 Checking Python syntax...")
    
    python_files = [
        'main.py',
        'trainers/base_trainer.py',
        'trainers/rid_trainer.py',
        'trainers/vid_trainer.py',
        'trainers/ted_trainer.py',
        'configs/cfg_utils.py'
    ]
    
    syntax_errors = []
    for file_path in python_files:
        try:
            with open(file_path, 'r') as f:
                compile(f.read(), file_path, 'exec')
        except SyntaxError as e:
            syntax_errors.append(f"{file_path}: {e}")
        except Exception as e:
            syntax_errors.append(f"{file_path}: {e}")
    
    if syntax_errors:
        print(f"❌ Syntax errors found: {syntax_errors}")
        return False
    else:
        print("✅ All Python files have correct syntax")
        return True


def main():
    """Run all verification checks."""
    print("🔧 Verifying New Trainer Architecture")
    print("=" * 50)
    
    checks = [
        check_file_structure,
        check_redundant_folders,
        check_old_trainer_files,
        check_imports,
        check_config_consistency,
        check_syntax
    ]
    
    all_passed = True
    for check in checks:
        if not check():
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 All checks passed! Architecture is correctly restored.")
        print("\nThe new trainer architecture is ready to use:")
        print("  - Redundant folders removed ✅")
        print("  - Old trainer files removed ✅")
        print("  - Config-driven main.py ✅")
        print("  - New BaseTrainer + RID/VID/TED trainers ✅")
        print("  - Dynamic layer pairs ✅")
        print("  - W&B logging support ✅")
    else:
        print("❌ Some checks failed. Please review the issues above.")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
