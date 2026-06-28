import os
import random
from argparse import Namespace
from helper.dataset import BaseDataset
from helper.trainer import Trainer

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from method.config import DataModal
from modal.processor import Processor


class EventDataset:
    _DATASET = {
        DataModal.SE_R1510: {
            'data_path': '../_ShareInput/SE-R1510/',
        },

        DataModal.SE_F1530: {
            'data_path': '../_ShareInput/SE-F1530/',
        },
    }

    def __init__(self, data_name):
        self.dataset = list()

        data_path = EventDataset._DATASET[data_name]['data_path']
        subjects = os.listdir(data_path)
        for subject in subjects:
            file_path = os.path.join(data_path, subject)
            if os.path.isdir(file_path):
                self.read_subject(data_path, subject)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def __iter__(self):
        for item in self.dataset:
            yield item

    def read_subject(self, data_path, subject):
        features = list()
        labels = list()

        data_files = os.listdir(data_path + subject)
        for data_file in data_files:
            file_name = os.path.splitext(data_file)[0]
            file_info = file_name.split('-')
            segment = int(file_info[3])
            emotion = int(file_info[4])

            sequence = list()
            with open(data_path + subject + '/' + data_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                for line in lines:
                    info = line[:-1].split(',')
                    latitude = float(info[0]) - int(float(info[0]))
                    longitude = float(info[1]) - int(float(info[1]))
                    poi_type = int(info[2])
                    sequence.append([int(subject) / 10, latitude, longitude, poi_type / 10, segment / 10])    # PSF
                    # sequence.append([int(subject) / 10, 0, 0, poi_type / 10, segment / 10])       # PF
                    # sequence.append([int(subject) / 10, latitude, longitude, 0, segment / 10])      # SF

            features.append(sequence)
            labels.append(emotion - 1)

        features = np.array(features, dtype=np.float32)
        labels = np.array(labels, dtype=np.int32)

        self.dataset.append(BaseDataset(features, labels))


class KFoldGroupByTrial:
    def __init__(self, n_splits, split_path, shuffle=True, random_state=None):
        assert n_splits > 1

        self.shuffle = shuffle
        self.n_splits = n_splits
        self.split_path = split_path

        if random_state is not None:
            random.seed(random_state)
            np.random.seed(random_state)
            torch.manual_seed(random_state)

    def split(self, data_name):
        os.makedirs(self.split_path, exist_ok=True)

        fold_data = dict()
        files = os.listdir(self.split_path)
        if len(files) > 0:
            for file in files:
                info = os.path.splitext(file)[0].split('_')
                fold_id = int(info[0])
                data_type = str(info[1])
                if fold_id not in fold_data.keys():
                    fold_data[fold_id] = dict()

                split_data = torch.load(self.split_path + file, weights_only=True)
                fold_data[fold_id][data_type] = BaseDataset(split_data['features'], split_data['labels'])
        else:
            dataset = EventDataset(data_name)

            split_data = list()
            for subject_data in dataset:
                for label in subject_data.unique():
                    label_data = subject_data.mask(label, False)
                    if self.shuffle:
                        label_data.shuffle(True)

                    sub_set_len = len(label_data) // self.n_splits
                    for fold_id in range(self.n_splits):
                        slice_data = label_data.range(sub_set_len * fold_id, sub_set_len * (fold_id + 1))
                        if fold_id < len(split_data):
                            split_data[fold_id] += slice_data
                        else:
                            split_data.append(slice_data)

                    if sub_set_len * self.n_splits < len(label_data):
                        split_data[random.randint(0, self.n_splits - 1)] += label_data.range(sub_set_len * self.n_splits, len(label_data))

            for fold_id in range(self.n_splits):
                train_data = sum(split_data[:fold_id]) + sum(split_data[fold_id + 1:])
                test_data = split_data[fold_id]

                torch.save({'features': train_data.features, 'labels': train_data.labels}, '{}{}_train.pth'.format(self.split_path, fold_id))
                torch.save({'features': test_data.features, 'labels': test_data.labels}, '{}{}_test.pth'.format(self.split_path, fold_id))

                fold_data[fold_id] = {
                    'train': train_data,
                    'test': test_data,
                }

        for dataset in fold_data.values():
            yield dataset['train'], dataset['test']


class KFoldCrossSubject:
    def __init__(self, n_splits, split_path, shuffle=True, random_state=None):
        assert n_splits > 1

        self.shuffle = shuffle
        self.n_splits = n_splits
        self.split_path = split_path

        if random_state is not None:
            random.seed(random_state)
            np.random.seed(random_state)
            torch.manual_seed(random_state)

    def split(self, data_name):
        os.makedirs(self.split_path, exist_ok=True)

        fold_data = dict()
        files = os.listdir(self.split_path)
        if len(files) > 0:
            for file in files:
                info = os.path.splitext(file)[0].split('_')
                fold_id = int(info[0])
                data_type = str(info[1])
                if fold_id not in fold_data.keys():
                    fold_data[fold_id] = dict()

                split_data = torch.load(self.split_path + file, weights_only=True)
                fold_data[fold_id][data_type] = BaseDataset(split_data['features'], split_data['labels'])
        else:
            dataset = EventDataset(data_name)

            subject_ids = [i for i in range(len(dataset))]
            if self.shuffle:
                random.shuffle(subject_ids)

            split_data = list()
            for fold_id, subject_id in enumerate(subject_ids):
                fold_id = fold_id % self.n_splits
                if fold_id < len(split_data):
                    split_data[fold_id] += dataset[subject_id]
                else:
                    split_data.append(dataset[subject_id])

            for fold_id in range(self.n_splits):
                train_data = sum(split_data[:fold_id]) + sum(split_data[fold_id + 1:])
                test_data = split_data[fold_id]

                torch.save({'features': train_data.features, 'labels': train_data.labels}, '{}{}_train.pth'.format(self.split_path, fold_id))
                torch.save({'features': test_data.features, 'labels': test_data.labels}, '{}{}_test.pth'.format(self.split_path, fold_id))

                fold_data[fold_id] = {
                    'train': train_data,
                    'test': test_data,
                }

        for dataset in fold_data.values():
            yield dataset['train'], dataset['test']


class SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, x: torch.Tensor):
        if x.size(0) == 1:
            return x

        return super().forward(x)


class EventModel(nn.Module):
    def __init__(self, args: Namespace):
        super(EventModel, self).__init__()

        self.args = args

        layer1 = nn.LSTM(input_size=self.args.n_input, hidden_size=self.args.n_hidden, num_layers=self.args.n_layers, bidirectional=True, batch_first=True)
        if layer1.bidirectional:
            layer2 = [nn.Linear(args.n_hidden * 2, args.n_hidden * 2), nn.SELU()]
        else:
            layer2 = [nn.Linear(args.n_hidden * 1, args.n_hidden * 2), nn.SELU()]

        layer3 = [nn.Linear(self.args.n_hidden * 2, self.args.n_hidden * 4), nn.SELU()]
        layer4 = [nn.Linear(self.args.n_hidden * 4, self.args.n_hidden * 4), nn.SELU()]

        if self.args.with_bn:
            layer2.insert(1, SafeBatchNorm1d(self.args.n_hidden * 2))
            layer3.insert(1, SafeBatchNorm1d(self.args.n_hidden * 4))
            layer4.insert(1, SafeBatchNorm1d(self.args.n_hidden * 4))

        self.layer1 = layer1
        self.layer2 = nn.Sequential(*layer2)
        self.layer3 = nn.Sequential(*layer3)
        self.layer4 = nn.Sequential(*layer4)

        self.proj = nn.Sequential(
            nn.Linear(self.args.n_hidden * 4, self.args.n_hidden * 8), nn.SELU(), nn.Dropout(p=0.3),
            nn.Linear(self.args.n_hidden * 8, self.args.n_feature), nn.SELU(), nn.Dropout(p=0.3),
        )

        self.pred = nn.Sequential(
            nn.Linear(self.args.n_feature, self.args.n_classes)
        )

        self.init()

    def init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)

    def extract(self, x):
        if self.layer1.batch_first:
            x, s = self.layer1(x)
            x = x[:, -1]
        else:
            x = x.permute(1, 0, 2)
            x, s = self.layer1(x)
            x = x[-1]

        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.proj(x)

        return x

    def forward(self, x):
        x = self.extract(x)
        x = self.pred(x)

        return x


class EventProcessor(Processor):
    def __init__(self, args: Namespace):
        super(EventProcessor, self).__init__()

        self.args = args
        self.model = EventModel(args)

        k_fold = KFoldCrossSubject(n_splits=self.args.K, split_path=self.args.split_path)

        self.trainer = Trainer(args.device)

        for fold_id, (train_dataset, test_dataset) in enumerate(k_fold.split(self.args.data_name)):
            if fold_id == self.args.fold_id:
                self.train_loader = DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True)
                self.test_loader = DataLoader(test_dataset, batch_size=self.args.batch_size, shuffle=False)

                break

        self.train()