import torch
import torch.nn as nn
from models.base_model import BaseModel
from teachers.teacher import Teacher
from utils import *

class REDStudentFilter(nn.Module):
    def __init__(self,
                 init_method:str,
                 num_classes:int,
                 with_classification_head:bool):
        super().__init__()
        self.with_classification_head = with_classification_head

        self.filter1s = nn.Sequential(*[
            nn.Conv2d(16, 32, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0, bias=False)
        ])

        self.filter2s = nn.Sequential(*[
            nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1, stride=1, padding=0, bias=False)
        ])

        self.filter3s = nn.Sequential(*[
            nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=1, stride=1, padding=0, bias=False)
        ])
        if self.with_classification_head:
            self.filterhead1 = nn.Sequential(*[
                                    nn.Flatten(),
                                    nn.ReLU(),
                                    nn.Linear(16*32*32, num_classes),
                                ])
            self.filterhead2 = nn.Sequential(*[
                                    nn.Flatten(),
                                    nn.ReLU(),
                                    nn.Linear(32*16*16, num_classes),
                                ])
            self.filterhead3 = nn.Sequential(*[
                                    nn.Flatten(),
                                    nn.ReLU(),
                                    nn.Linear(64*8*8, num_classes),
                                ])
        init_model_weights(self, method=init_method)


    def forward(self, x):
        s1 = self.filter1s(x[0])
        s2 = self.filter2s(x[1])
        s3 = self.filter3s(x[2])

        if self.with_classification_head:
            p1 = self.filterhead1(s1)
            p2 = self.filterhead2(s2)
            p3 = self.filterhead3(s3)
        else:
            p1, p2, p3 = None, None, None

        return {
            'filter': [s1, s2, s3],
            'classifier': [p1, p2, p3]
        }
