import yaml
from data.cifar100_data_handler import CIFAR100DataHandler
from models.wideresnet import WideResNet
from teachers.teacher import Teacher
from students.rid_student import REDStudentNormalized
from trainers.rid_trainer import RIDTrainer

# Load config (example: configs/exp_config.yaml)
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    config = load_config('configs/exp_config.yaml')

    # Data
    data_handler = CIFAR100DataHandler(config['data_path'])
    train_data = data_handler.train_data
    test_data = data_handler.test_data

    # Model
    model = WideResNet(**config['model'])

    # Teacher
    teacher = Teacher(**config['teacher'])

    # Student
    student = REDStudentNormalized(**config['student'])

    # Trainer
    trainer = RIDTrainer(student=student, teacher=teacher, train_data=train_data, test_data=test_data, **config['trainer'])

    # Train
    trainer.train()

if __name__ == '__main__':
    main() 