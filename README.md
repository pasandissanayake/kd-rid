# KD-RID Modular Codebase

## Structure

- `data/`: Data handlers (e.g., CIFAR100DataHandler)
- `models/`: Model architectures (ResNet, WideResNet, base classes)
- `teachers/`: Teacher model logic
- `students/`: Student model logic (RID, VID, etc.)
- `trainers/`: Training logic for each student type
- `configs/`: Experiment configuration files
- `main.py`: Main script to run experiments
- `utils.py`: Shared utilities

## Setup

```bash
pip install -r requirements.txt
```

## Running an Experiment

```bash
python main.py
```

Edit `configs/exp_config.yaml` to change experiment settings.

## Extending
- Add new models to `models/`
- Add new students/teachers/trainers to their respective folders
- Update `main.py` and config as needed

## Requirements
See `requirements.txt` for dependencies. 