import os
import pickle
import random
import sys
from argparse import Namespace
from helper.dataset import BaseDataset
from helper.trainer import Trainer

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from modal.processor import Processor


class ChestDataset:
    def __init__(self, data_path, target_label):
        self.dataset = list()

        subjects = os.listdir(data_path)
        for subject in subjects:
            file_path = os.path.join(data_path, subject)
            if os.path.isdir(file_path):
                self.read_subject(data_path, subject, target_label)

        self.balance(3000)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def __iter__(self):
        for item in self.dataset:
            yield item

    def read_subject(self, data_path, subject, target_label):
        with open('{}{}/{}.pkl'.format(data_path, subject, subject), 'rb') as f:
            data = pickle.load(f, encoding='latin1')

            features = list()
            labels = data['label']
            for combine_data in zip(*data['signal']['chest'].values()):
                features.append(list())
                for single_data in combine_data:
                    features[-1] += single_data.tolist()

            features = np.array(features, dtype=np.float32)
            labels = np.array(labels, dtype=np.int32)

        mask = np.isin(labels, target_label)
        features = features[mask]
        labels = labels[mask]

        label_map = {label: idx for idx, label in enumerate(target_label)}
        labels = np.vectorize(label_map.get)(labels)

        self.dataset.append(BaseDataset(features, labels))

    def balance(self, target_len=0):
        target_len = max(0, target_len)

        for i in range(len(self.dataset)):
            min_lab = None
            min_len = sys.maxsize

            sub_data = self.dataset[i]
            for cur_lab in sub_data.unique():
                cur_len = sub_data.length(cur_lab)
                if cur_len < min_len:
                    min_lab = cur_lab
                    min_len = cur_len

            if 0 < target_len < min_len:
                new_data = list()
                for cur_lab in sub_data.unique():
                    lab_data = sub_data.mask(cur_lab, False)
                    lab_data.shuffle(True)
                    lab_data.range(0, target_len, True)
                    new_data.append(lab_data)

                self.dataset[i] = sum(new_data)
            else:
                self.dataset[i] = sub_data.mask(min_lab, False)
                for cur_lab in sub_data.unique():
                    if cur_lab != min_lab:
                        lab_data = sub_data.mask(cur_lab, False)
                        lab_data.shuffle(True)
                        lab_data.range(0, min_len, True)

                        self.dataset[i] += lab_data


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

    def split(self):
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
            dataset = ChestDataset('../_ShareInput/WESAD/', [1, 2, 3])

            split_data = list()
            for sub_data in dataset:
                for label in sub_data.unique():
                    label_data = sub_data.mask(label, False)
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

    def split(self):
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
            dataset = ChestDataset('../_ShareInput/WESAD/', [1, 2, 3])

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


class ChestModel(nn.Module):
    def __init__(self, args: Namespace):
        super(ChestModel, self).__init__()

        self.args = args

        layer1 = [nn.Linear(self.args.n_input, self.args.n_hidden), nn.SELU()]
        layer2 = [nn.Linear(self.args.n_hidden, self.args.n_hidden * 2), nn.SELU()]
        layer3 = [nn.Linear(self.args.n_hidden * 2, self.args.n_hidden * 2), nn.SELU()]
        layer4 = [nn.Linear(self.args.n_hidden * 2, self.args.n_hidden * 4), nn.SELU()]

        if self.args.with_bn:
            layer1.insert(1, nn.BatchNorm1d(self.args.n_hidden))
            layer2.insert(1, nn.BatchNorm1d(self.args.n_hidden * 2))
            layer3.insert(1, nn.BatchNorm1d(self.args.n_hidden * 2))
            layer4.insert(1, nn.BatchNorm1d(self.args.n_hidden * 4))

        self.layer1 = nn.Sequential(*layer1)
        self.layer2 = nn.Sequential(*layer2)
        self.layer3 = nn.Sequential(*layer3)
        self.layer4 = nn.Sequential(*layer4)

        self.proj = nn.Sequential(
            nn.Linear(self.args.n_hidden * 4, self.args.n_hidden * 4), nn.SELU(), nn.Dropout(p=0.3),
            nn.Linear(self.args.n_hidden * 4, self.args.n_feature), nn.SELU(), nn.Dropout(p=0.3),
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
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.proj(x)

        return x

    def forward(self, x):
        x = self.extract(x)
        x = self.pred(x)

        return x


class ChestProcessor(Processor):
    def __init__(self, args: Namespace):
        super(ChestProcessor, self).__init__()

        self.args = args
        self.model = ChestModel(args)

        k_fold = KFoldCrossSubject(n_splits=self.args.K, split_path=self.args.split_path)

        self.trainer = Trainer(args.device)

        for fold_id, (train_dataset, test_dataset) in enumerate(k_fold.split()):
            if fold_id == self.args.fold_id:
                self.train_loader = DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True)
                self.test_loader = DataLoader(test_dataset, batch_size=self.args.batch_size, shuffle=False)

                break

        self.train()