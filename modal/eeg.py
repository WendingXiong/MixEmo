from argparse import Namespace
from copy import copy
from helper.dataset import BaseDataset
from helper.trainer import Trainer

import torch
from torch import nn
from torch.utils.data import DataLoader
from torcheeg import transforms
from torcheeg.datasets import SEEDFeatureDataset, DEAPDataset
from torcheeg.datasets.constants import SEED_CHANNEL_LOCATION_DICT, DEAP_CHANNEL_LOCATION_DICT
from torcheeg.model_selection import KFoldCrossSubject

from method.config import DataModal
from modal.processor import Processor


class EEGDataset:
    _DATASET = {
        DataModal.DEAP: {
            'temp_path': '../_ShareInput/DEAP/temp/',
            'data_path': '../_ShareInput/DEAP/data_preprocessed_python/',
            'label': ['valence', 'arousal'],
            'band_dict': {
                'delta': [1, 4],
                'theta': [4, 8],
                'alpha': [8, 13],
                'beta': [13, 30],
                'gamma': [30, 45],
            },
        },

        DataModal.SEED: {
            'temp_path': '../_ShareInput/SEED/temp/',
            'data_path': '../_ShareInput/SEED/ExtractedFeatures/',
            'label': 'emotion',
        },
    }

    @staticmethod
    def read_dataset(data_name):
        if data_name == DataModal.DEAP:
            config = EEGDataset._DATASET[data_name]
            dataset = DEAPDataset(
                io_path=config['temp_path'],
                root_path=config['data_path'],
                offline_transform=transforms.Compose([
                    transforms.BandDifferentialEntropy(band_dict=config['band_dict'], apply_to_baseline=True),
                    transforms.BaselineRemoval(),
                    transforms.ToInterpolatedGrid(DEAP_CHANNEL_LOCATION_DICT)
                ]),
                online_transform=transforms.Compose([
                    transforms.ToTensor(),
                ]),
                label_transform=transforms.Compose([
                    transforms.Select(config['label']),
                    transforms.Binary(5.0),
                    transforms.BinariesToCategory()
                ]),
            )
        elif data_name == DataModal.SEED:
            config = EEGDataset._DATASET[data_name]
            dataset = SEEDFeatureDataset(
                io_path=config['temp_path'],
                root_path=config['data_path'],
                feature=['de_movingAve'],
                offline_transform=transforms.Compose([
                    transforms.MinMaxNormalize(axis=-1),
                    transforms.ToInterpolatedGrid(SEED_CHANNEL_LOCATION_DICT),
                ]),
                online_transform=transforms.Compose([
                    transforms.ToTensor(),
                ]),
                label_transform=transforms.Compose([
                    transforms.Select(config['label']),
                    transforms.Lambda(lambda x: x + 1),
                ])
            )
        else:
            raise NotImplementedError

        return dataset

    @staticmethod
    def balance(dataset, target_len=0):
        target_len = max(0, target_len)
        dataset_ex = copy(dataset)

        ret_samples = list()
        ret_labels = list()

        subject_ids = set(dataset.info['subject_id'])
        for subject_id in subject_ids:
            samples = list()
            labels = list()

            dataset_ex.info = dataset.info[dataset.info['subject_id'] == subject_id]
            dataloader = DataLoader(dataset_ex, batch_size=1024, shuffle=True)
            for batch_x, batch_y in dataloader:
                samples.append(batch_x)
                labels.append(batch_y)

            samples = torch.cat(samples, dim=0)
            labels = torch.cat(labels, dim=0)

            label_set = torch.unique(labels)
            for cur_label in label_set:
                lab_samples = samples[labels == cur_label]
                lab_labels = labels[labels == cur_label]

                if 0 < target_len < len(lab_samples):
                    ret_samples.append(lab_samples[:target_len])
                    ret_labels.append(lab_labels[:target_len])
                else:
                    ret_samples.append(lab_samples)
                    ret_labels.append(lab_labels)

        ret_samples = torch.cat(ret_samples, dim=0)
        ret_labels = torch.cat(ret_labels, dim=0)

        return BaseDataset(ret_samples, ret_labels)


class EEGModel(nn.Module):
    def __init__(self, args: Namespace):
        super(EEGModel, self).__init__()

        self.args = args

        conv1 = [nn.Conv2d(self.args.in_channels, self.args.hid_channels, kernel_size=(3, 3), stride=1, padding=1), nn.SELU()]
        conv2 = [nn.Conv2d(self.args.hid_channels, self.args.hid_channels * 2, kernel_size=(3, 3), stride=2, padding=1), nn.SELU()]
        conv3 = [nn.Conv2d(self.args.hid_channels * 2, self.args.hid_channels * 2, kernel_size=(3, 3), stride=1, padding=1), nn.SELU()]
        conv4 = [nn.Conv2d(self.args.hid_channels * 2, self.args.hid_channels * 4, kernel_size=(3, 3), stride=2, padding=1), nn.SELU()]

        if self.args.with_bn:
            conv1.insert(1, nn.BatchNorm2d(self.args.hid_channels))
            conv2.insert(1, nn.BatchNorm2d(self.args.hid_channels * 2))
            conv3.insert(1, nn.BatchNorm2d(self.args.hid_channels * 2))
            conv4.insert(1, nn.BatchNorm2d(self.args.hid_channels * 4))

        self.conv1 = nn.Sequential(*conv1)
        self.conv2 = nn.Sequential(*conv2)
        self.conv3 = nn.Sequential(*conv3)
        self.conv4 = nn.Sequential(*conv4)

        self.proj = nn.Sequential(
            nn.Linear(self.feature_dim, self.args.hid_channels * 8), nn.SELU(), nn.Dropout(p=0.3),
            nn.Linear(self.args.hid_channels * 8, self.args.n_feature), nn.SELU(), nn.Dropout(p=0.3),
        )

        self.pred = nn.Sequential(
            nn.Linear(self.args.n_feature, self.args.n_classes)
        )

        self.init()

    def init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)

    @property
    def feature_dim(self):
        with torch.no_grad():
            mock_eeg = torch.zeros(1, self.args.in_channels, *self.args.grid_size)
            mock_eeg = self.conv1(mock_eeg)
            mock_eeg = self.conv2(mock_eeg)
            mock_eeg = self.conv3(mock_eeg)
            mock_eeg = self.conv4(mock_eeg)

            return mock_eeg.flatten(start_dim=1).shape[-1]

    def extract(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.flatten(start_dim=1)
        x = self.proj(x)

        return x

    def forward(self, x):
        x = self.extract(x)
        x = self.pred(x)

        return x


class EEGProcessor(Processor):
    def __init__(self, args: Namespace):
        super(EEGProcessor, self).__init__()

        self.args = args
        self.model = EEGModel(args)

        dataset = EEGDataset.read_dataset(self.args.data_name)

        k_fold = KFoldCrossSubject(n_splits=self.args.K, split_path=self.args.split_path)

        self.trainer = Trainer(args.device)

        for fold_id, (train_dataset, test_dataset) in enumerate(k_fold.split(dataset)):
            if fold_id == self.args.fold_id:
                # train_dataset = EEGDataset.balance(train_dataset, 300 // self.args.K * (self.args.K - 1))
                # test_dataset = EEGDataset.balance(test_dataset, 300 // self.args.K)
                self.train_loader = DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True)
                self.test_loader = DataLoader(test_dataset, batch_size=self.args.batch_size, shuffle=False)
                break

        self.train()
