import argparse
import random
import torch
import wandb
import lightning as L

from data.cifar100 import Data
from data.data_utils import SubsetDataset
from teachers.teacher import Teacher
from students.rid_student import REDStudentNormalized
from students.vid_student import VIDStudent
from students.ted_student import TEDStudent
from students.basstudent_student import BaselineStudent
from trainers.rid_trainer import REDTrainer
from trainers.vid_trainer import VIDTrainer
from trainers.ted_trainer import TEDTrainer
# Add other imports as needed

def get_dataloaders(samples_pc=500, batch_size=128):
    data = Data('./data/cifar100')
    s_train_data = SubsetDataset(data.train_data, samples_per_class=samples_pc)
    s_train_dl = torch.utils.data.DataLoader(s_train_data, batch_size=batch_size, shuffle=True)
    t_train_dl = torch.utils.data.DataLoader(data.train_data, batch_size=batch_size, shuffle=False)
    test_dl = torch.utils.data.DataLoader(data.test_data, batch_size=100, shuffle=False, num_workers=1)
    return t_train_dl, s_train_dl, test_dl, data

def run_red(args, teacher, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace):
    alpha = [1, 10]
    rnds_ratio = [20, 1/5]
    red_student = REDStudentNormalized(num_classes=100,
                                       is_logging=True,
                                       temperature=5,
                                       lr=learning_rate,
                                       init_method=init_method,
                                       teacher=teacher,
                                       red_tf=None,
                                       noise_fraction=noise_fraction,
                                       noise_std=noise_std,
                                       noise_is_replace=noise_is_replace,
                                       alpha=alpha,
                                       late_kd_epoch=None,
                                       save_reps_path=f'{save_reps_path}/reps_red_{tags[i%2]}',
                                       save_interval=save_interval)
    optimizer, scheduler = red_student.configure_optimizers()
    trainer = REDTrainer(red_student, optimizer, scheduler, gradient_clip=100)
    trainer.train(s_train_dl, test_dl, epochs)
    torch.save(red_student.state_dict(), f'./trained_models/red_student_{tags[i//2]}{i//2}.pt')

def run_vid(args, teacher, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace):
    alpha = [1.0, 100.0]
    vid_student = VIDStudent(num_classes=100,
                             is_logging=True,
                             temperature=5,
                             lr=learning_rate,
                             init_method=init_method,
                             teacher=teacher,
                             noise_fraction=noise_fraction,
                             noise_std=noise_std,
                             noise_is_replace=noise_is_replace,
                             alpha=alpha,
                             save_reps_path=f'{save_reps_path}/reps_vid_{tags[i%2]}',
                             save_interval=save_interval)
    optimizer, scheduler = vid_student.configure_optimizers()
    trainer = VIDTrainer(vid_student, optimizer, scheduler, gradient_clip=100)
    trainer.train(s_train_dl, test_dl, epochs)
    torch.save(vid_student.state_dict(), f'./trained_models/vid_student_{tags[i//2]}{i//2}.pt')

def run_ted(args, teacher, bas_student, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace):
    alpha = [1.0, 10.0]
    rnds_ratio = [1, 1/8]
    ted_student = TEDStudent(num_classes=100,
                             is_logging=True,
                             temperature=5,
                             lr=learning_rate,
                             init_method=init_method,
                             teacher=teacher,
                             trained_student=bas_student,
                             red_tf=None,
                             noise_fraction=noise_fraction,
                             noise_std=noise_std,
                             noise_is_replace=noise_is_replace,
                             alpha=alpha,
                             late_kd_epoch=None,
                             save_reps_path=f'{save_reps_path}/reps_ted_{tags[i%2]}',
                             save_interval=save_interval)
    optimizer, scheduler = ted_student.configure_optimizers()
    trainer = TEDTrainer(ted_student, optimizer, scheduler, gradient_clip=100)
    trainer.train_model(
        epochs=epochs, 
        gradient_clip=100, 
        train_dataloader=s_train_dl, 
        val_dataloader=test_dl,
        n_rounds=rnds_ratio[0],
        tf_step_ratio=rnds_ratio[1]
    )
    torch.save(ted_student.state_dict(), f'./trained_models/ted_student_{tags[i//2]}{i//2}.pt')

def main():
    parser = argparse.ArgumentParser(description='Run KD experiments')
    parser.add_argument('--exp', type=str, required=True, choices=['red', 'vid', 'ted', 'all'], help='Experiment to run')
    args = parser.parse_args()

    # Hyperparameters
    samples_pc = 500
    batch_size = 128
    temperature = 5
    num_classes = 100
    is_logging = True
    init_method = 'kaiming_new'
    noise_fraction, noise_std, noise_is_replace = 0, 10, False
    learning_rate = 0.1
    epochs = 251
    save_reps_path = './reps'
    save_interval = 50
    tags = ['tt', 'ut']

    t_train_dl, s_train_dl, test_dl, data = get_dataloaders(samples_pc, batch_size)

    # Teacher model (for all)
    teacher = Teacher(num_classes=num_classes,
                      is_logging=is_logging,
                      temperature=temperature,
                      lr=learning_rate)
    teacher.train_model(epochs=epochs, gradient_clip=-1, train_dataloader=t_train_dl, val_dataloader=test_dl)
    torch.save(teacher.state_dict(), './trained_models/teacher.pt')

    # Baseline student (for TED)
    bas_student = BaselineStudent(num_classes=num_classes,
                                  is_logging=is_logging,
                                  lr=learning_rate,
                                  init_method=init_method,
                                  teacher=teacher,
                                  save_reps_path=f'{save_reps_path}/reps_bas_tt',
                                  save_interval=save_interval)
    # You can train the baseline student here if needed

    for i in range(2):
        if args.exp == 'red':
            run_red(args, teacher, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace)
        elif args.exp == 'vid':
            run_vid(args, teacher, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace)
        elif args.exp == 'ted':
            run_ted(args, teacher, bas_student, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace)
        elif args.exp == 'all':
            run_red(args, teacher, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace)
            run_vid(args, teacher, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace)
            run_ted(args, teacher, bas_student, s_train_dl, test_dl, tags, i, save_reps_path, save_interval, epochs, learning_rate, init_method, noise_fraction, noise_std, noise_is_replace)

if __name__ == '__main__':
    main() 