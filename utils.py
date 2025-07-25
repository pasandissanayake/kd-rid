"""
utils.py: Shared utility functions for the kd-rid project.
"""

import torch
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os
from datetime import datetime

def clustering(X, pca=False, n_components=5, n_clusters=20):
    X = np.nan_to_num(X)
    if pca:
        X = normalize(X)
        X = PCA(n_components=n_components).fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters).fit(X)
    return kmeans.labels_, X 


def init_system(**kwargs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('using device:', device)
    return device
    


def accuracy(predictions, true_labels):
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    incorrect = np.count_nonzero(predictions - true_labels)
    correct = len(true_labels) - incorrect
    count = len(true_labels)
    
    return correct / count

def init_model_weights(model, method:str):
    if method == 'kaiming_new':
        def conv_init(m):
            classname = m.__class__.__name__
            if classname.find('Conv') != -1:
                torch.nn.init.xavier_uniform_(m.weight, gain=np.sqrt(2))
                # torch.nn.init.constant_(m.bias, 0)
            elif classname.find('BatchNorm') != -1:
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)
        model.apply(conv_init)
    
    else:
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.Linear):
                if method == 'kaiming':
                    # torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') # before AISTATS rebuttal
                    torch.nn.init.kaiming_uniform_(m.weight, mode='fan_out', nonlinearity='relu')
                elif method == 'uniform':
                    torch.nn.init.xavier_uniform_(m.weight)
                else:
                    print(f'init_model_weights invalid method:{method}')
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)



def corrupt_output(output:torch.tensor, noise_fraction:float, noise_std:float, is_replace:bool):
    # Get the height and width of the output
    _, _, h, w = output.shape
    
    # Define the lower fraction region
    lower_fraction_start = int((1 - noise_fraction) * h)
    
    # Generate random noise for the lower fraction
    noise = torch.randn_like(output[:, :, lower_fraction_start:, :]) * noise_std
    
    # Add noise to the lower fraction of the output
    noisy_output = output.detach()
    if is_replace:
        noisy_output[:, :, lower_fraction_start:, :] = noise
    else:
        noisy_output[:, :, lower_fraction_start:, :] += noise

    return noisy_output

def store_model(model, dir, filename):
    torch.save(model, os.path.join(dir, filename))
    print(f'model saved to {dir} {filename}')


def read_model(dir, filename):
    print(f'reading file {dir} {filename}')
    model = torch.load(os.path.join(dir, filename))
    return model


def create_dir(path, safe_create:bool):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f'directory {path} created.')
    elif safe_create:
        print(f'{path} already exists. creating a separate directory')
        now = datetime.now()
        now_str = now.strftime('%y%m%d%H%M')
        path = f'{path}_{now_str}'
        os.makedirs(path)
        print(f'created {path} instead')
    else:
        os.makedirs(path)
        print(f'directory {path} already exists.')
    return path


