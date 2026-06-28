import sys
from datetime import datetime
from helper.debug import DebugHelper
from helper.machinelearning import MLHelper
from helper.trainer import Trainer

import numpy as np
import torch
import torch.utils.data as tud
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from method.config import AugmentType, DivideType
from method.ergan import ERGANTrainer
from method.network import BaseModel
from modal import get_processor


class MixEmo:
    def __init__(self, args):
        super(MixEmo, self).__init__()

        self.args = args
        self.trainer = Trainer(args.device)

        self.model = BaseModel(args).to(self.args.device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.args.lr)
        self.swa_model = AveragedModel(self.model)

        self.CELoss = nn.CrossEntropyLoss()
        self.processor = get_processor(args)

        self.train_features = None
        self.train_labels = None
        self.train_loader = None
        self.test_loader = None
        self.m_set = dict()

        self.initialization()

        self.model_file = '{}{}-model.pth'.format(self.args.model_path, self.args.model_str)
        self.swa_model_file = '{}{}-swa_model.pth'.format(self.args.model_path, self.args.model_str)
        self.data_file_d = '{}{}-d.pt'.format(self.args.data_path, self.args.data_str)
        self.data_file_s = '{}{}-s.pt'.format(self.args.data_path, self.args.data_str)
        self.data_file_a = '{}{}-a.pt'.format(self.args.data_path, self.args.data_str)
        self.data_file_c = '{}{}-c.pt'.format(self.args.data_path, self.args.data_str)

    def find_m(self, features, labels):
        if torch.is_tensor(features):
            features = features.detach().cpu().numpy()
            labels = labels.detach().cpu().numpy()

        m_set = dict()
        for cur_label in np.unique(labels):
            cur_label = cur_label.item()
            if self.args.m_set[cur_label] > 0:
                m_set[cur_label] = self.args.m_set[cur_label]
                continue

            sub_features = features[labels == cur_label]
            max_comp = self.args.max_comp
            gap_comp = self.args.gap_comp

            start_comp = 1
            end_comp = max_comp + 1
            while gap_comp > 0 and start_comp < end_comp:
                best_bic = float('inf')
                best_comp = int('inf')
                for cur_comp in range(start_comp, end_comp, gap_comp):
                    gmm = GaussianMixture(n_components=cur_comp)
                    gmm.fit(sub_features)

                    cur_bic = gmm.bic(sub_features)
                    if cur_bic < best_bic:
                        best_bic = cur_bic
                        best_comp = cur_comp

                m_set[cur_label] = best_comp
                DebugHelper.error('data_name: {}, label: {}, best_comp = {}, best_bic = {}, start_comp = {}, end_comp = {}, gap_comp = {}'.format(self.args.data_name, cur_label, best_comp, best_bic, start_comp, end_comp, gap_comp))

                gap_comp //= 2
                start_comp = (start_comp + best_comp) // 2
                end_comp = (end_comp + best_comp) // 2 + 1

        return m_set

    def divide(self, features, labels):
        if torch.is_tensor(features):
            features = features.detach().cpu().numpy()
            labels = labels.detach().cpu().numpy()

        m_max = max(self.m_set.values())

        cluster_len = -sys.maxsize
        classified_data = dict()

        for cur_label in np.unique(labels):
            sub_features = features[labels == cur_label]
            sub_labels = labels[labels == cur_label]

            if self.args.div_type == DivideType.GMM:
                pred_labels = GaussianMixture(n_components=self.m_set[cur_label.item()]).fit_predict(sub_features)

                unique_pred_labels = np.unique(pred_labels)
                unique_pred_labels = MLHelper.expand(unique_pred_labels, m_max)

                for pred_label in unique_pred_labels:
                    cluster_features = sub_features[pred_labels == pred_label]
                    cluster_labels = sub_labels[pred_labels == pred_label]

                    cluster_len = max(len(cluster_features), cluster_len)
                    classified_data[len(classified_data)] = {
                        'features': torch.tensor(cluster_features, dtype=torch.float32, device=self.args.device),
                        'labels': torch.tensor(cluster_labels, dtype=torch.long, device=self.args.device)
                    }
            else:
                cluster_len = max(len(sub_features), cluster_len)
                classified_data[len(classified_data)] = {
                    'features': torch.tensor(sub_features, dtype=torch.float32, device=self.args.device),
                    'labels': torch.tensor(sub_labels, dtype=torch.long, device=self.args.device)
                }

        for cluster_data in classified_data.values():
            cluster_features = cluster_data['features']
            cluster_labels = cluster_data['labels']
            if len(cluster_features) < cluster_len:
                cluster_data['features'] = MLHelper.expand(cluster_features, cluster_len)
                cluster_data['labels'] = MLHelper.expand(cluster_labels, cluster_len)

        return classified_data

    def divide_dataset(self, features, labels, save=True):
        classified_data = MLHelper.load(self.data_file_d)
        if classified_data is None:
            classified_data = self.divide(features, labels)

            if save:
                torch.save(classified_data, self.data_file_d)

        return classified_data

    def synthetic(self, classified_data):
        if self.args.div_type == DivideType.NONE:
            return classified_data

        m_max = max(self.m_set.values())

        synthesized_data = dict()
        for cluster_id_i, cluster_data_i in classified_data.items():
            features_i = cluster_data_i['features']
            labels_i = cluster_data_i['labels']

            label_i = torch.unique(labels_i).item()

            best_len = len(features_i) // (m_max - 1)
            okay_len = len(features_i) // self.args.ratio
            if best_len > 0:
                n_samples = best_len
            elif okay_len > 0:
                n_samples = okay_len
            else:
                n_samples = len(features_i)
                DebugHelper.warn('cluster_i [{}] too small, size: {}'.format(cluster_id_i, len(features_i)))

            for cluster_id_j, cluster_data_j in classified_data.items():
                if cluster_id_i == cluster_id_j:
                    continue

                features_j = cluster_data_j['features']
                labels_j = cluster_data_j['labels']

                label_j = torch.unique(labels_j).item()
                if label_j != label_i:
                    continue

                if n_samples > len(features_j):
                    DebugHelper.warn('cluster_j [{}] too small, size: {}'.format(cluster_id_j, len(features_j)))

                random_index = np.random.choice(np.arange(len(features_j)), size=min(n_samples, len(features_j)))
                random_features = features_j[random_index]
                random_labels = labels_j[random_index]

                features_i = torch.cat((features_i, random_features), dim=0)
                labels_i = torch.cat((labels_i, random_labels), dim=0)

            synthesized_data[cluster_id_i] = {
                'features': features_i,
                'labels': labels_i,
            }

        return synthesized_data

    def synthetic_dataset(self, classified_data, save=True):
        synthesized_data = MLHelper.load(self.data_file_s)
        if synthesized_data is None:
            synthesized_data = self.synthetic(classified_data)

            if save:
                torch.save(synthesized_data, self.data_file_s)

        return synthesized_data

    def augment(self, cluster_id, cluster_data, augmented_len):
        cluster_features = cluster_data['features'].clone()
        cluster_labels = cluster_data['labels'].clone()

        assert len(torch.unique(cluster_labels)) == 1

        generate_len = augmented_len - len(cluster_features)
        if generate_len <= 0:
            return cluster_data

        model_flag = '{}th-label[{}]'.format(cluster_id, torch.unique(cluster_labels).item())
        augmentor = ERGANTrainer(self.args, model_flag, False)

        augmentor.train(cluster_features)
        generate_features = augmentor.sample(generate_len, True)
        generate_labels = MLHelper.expand(cluster_labels, generate_len)

        augmented_cluster_data = {
            'features': torch.cat((cluster_features, generate_features), dim=0),
            'labels': torch.cat((cluster_labels, generate_labels), dim=0)
        }

        return augmented_cluster_data

    def augment_dataset(self, synthesized_data, save=True):
        if self.args.aug_type == AugmentType.NONE:
            return synthesized_data

        augmented_data = MLHelper.load(self.data_file_a)
        if augmented_data is None:
            min_sub_len = sys.maxsize
            max_sub_len = -sys.maxsize
            for cluster_data in synthesized_data.values():
                cur_sub_len = len(cluster_data['features'])
                min_sub_len = min(min_sub_len, cur_sub_len)
                max_sub_len = max(max_sub_len, cur_sub_len)

            augmented_data = dict()
            for cluster_id, cluster_data in synthesized_data.items():
                augmented_data[cluster_id] = self.augment(cluster_id, cluster_data, max_sub_len * 2)

            if save:
                torch.save(augmented_data, self.data_file_a)

        return augmented_data

    def combine(self, augmented_data):
        combined_data = dict()

        if self.args.div_type != DivideType.NONE:
            m_max = max(self.m_set.values())

            for cluster_id, cluster_data in augmented_data.items():
                cluster_id %= m_max

                if cluster_id not in combined_data.keys():
                    combined_data[cluster_id] = cluster_data
                else:
                    combined_data[cluster_id] = {
                        'features': torch.cat((cluster_data['features'], combined_data[cluster_id]['features']), dim=0),
                        'labels': torch.cat((cluster_data['labels'], combined_data[cluster_id]['labels']), dim=0),
                    }
        else:
            for cluster_id, cluster_data in augmented_data.items():
                if 0 not in combined_data.keys():
                    combined_data[0] = cluster_data

                combined_data[0] = {
                    'features': torch.cat((cluster_data['features'], combined_data[0]['features']), dim=0),
                    'labels': torch.cat((cluster_data['labels'], combined_data[0]['labels']), dim=0),
                }

        return combined_data

    def combine_dataset(self, augmented_data, save=True):
        combined_data = MLHelper.load(self.data_file_c)
        if combined_data is None:
            combined_data = self.combine(augmented_data)

            if save:
                torch.save(combined_data, self.data_file_c)

        return combined_data

    def UDG(self, features, labels):
        classified_data = self.divide_dataset(features, labels)
        synthesized_data = self.synthetic_dataset(classified_data)
        augmented_data = self.augment_dataset(synthesized_data)
        combined_data = self.combine_dataset(augmented_data)

        return combined_data

    def get_dataloader(self, dataset, ratio=5):
        s_loaders = list()
        q_loaders = list()
        s_features = list()
        q_features = list()
        s_labels = list()
        q_labels = list()

        for cluster_data in dataset.values():
            features = cluster_data['features']
            labels = cluster_data['labels']

            # shuffle
            indices = torch.randperm(len(features))
            features = features[indices]
            labels = labels[indices]

            q_len = len(features) // ratio
            if q_len > 0:
                s_features.append(features[q_len:])
                q_features.append(features[:q_len])
                s_labels.append(labels[q_len:])
                q_labels.append(labels[:q_len])
                s_loaders.append(DataLoader(TensorDataset(features[q_len:], labels[q_len:]), self.args.batch_size, shuffle=True))
                q_loaders.append(DataLoader(TensorDataset(features[:q_len], labels[:q_len]), self.args.batch_size, shuffle=True))
            else:
                s_features.append(features)
                q_features.append(features)
                s_labels.append(labels)
                q_labels.append(labels)
                s_loaders.append(DataLoader(TensorDataset(features, labels), self.args.batch_size, shuffle=True))
                q_loaders.append(DataLoader(TensorDataset(features, labels), self.args.batch_size, shuffle=True))

        s_loader_all = DataLoader(TensorDataset(torch.cat(s_features, dim=0), torch.cat(s_labels, dim=0)), batch_size=self.args.batch_size, shuffle=True)
        q_loader_all = DataLoader(TensorDataset(torch.cat(q_features, dim=0), torch.cat(q_labels, dim=0)), batch_size=self.args.batch_size, shuffle=True)

        return s_loaders, q_loaders, s_loader_all, q_loader_all

    def clone_parameters(self):
        return {name: param.clone() for name, param in self.model.named_parameters()}

    def train_proxy_model(self, fast_weights, s_loader):
        for epoch in range(self.args.n_epochs_s):
            for batch_x, batch_y in s_loader:
                batch_x = batch_x.to(self.args.device)
                batch_y = batch_y.to(self.args.device)

                batch_o = self.model(batch_x, fast_weights)
                loss = self.CELoss(batch_o, batch_y)

                # grads = torch.autograd.grad(loss, fast_weights.values(), create_graph=True)
                grads = torch.autograd.grad(loss, fast_weights.values(), create_graph=False)
                for (name, param), grad in zip(fast_weights.items(), grads):
                    fast_weights[name] = param - self.args.lr * grad

        return fast_weights

    def get_query_loss(self, fast_weights, q_loader):
        query_loss = 0.0
        for batch_x, batch_y in q_loader:
            batch_x = batch_x.to(self.args.device)
            batch_y = batch_y.to(self.args.device)

            batch_o = self.model(batch_x, fast_weights)
            query_loss += self.CELoss(batch_o, batch_y)

        return query_loss / len(q_loader)

    def train_step(self, epoch, s_loaders, q_loaders):
        query_losses = list()
        total_loss = 0.0

        self.model.zero_grad()

        epoch_progress = tqdm(zip(s_loaders, q_loaders), file=sys.stdout, desc='[{} HDCL] {}/{}'.format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), epoch, self.args.n_epochs_g), leave=True)
        for s_loader, q_loader in epoch_progress:
            fast_weights = self.clone_parameters()
            fast_weights = self.train_proxy_model(fast_weights, s_loader)

            query_loss = self.get_query_loss(fast_weights, q_loader)
            query_losses.append(query_loss)

            total_loss += query_loss
            epoch_progress.set_postfix(Avg_Loss='{:.8f}'.format(total_loss.item() / len(s_loaders)))

        if self.args.wgu:
            total_loss /= len(s_loaders)
        else:
            query_losses = torch.stack(query_losses)
            total_loss = torch.sum(torch.softmax(query_losses.detach(), dim=0) * query_losses)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

    def finetune(self, data_loader):
        self.trainer.fit(self.args.n_epochs_s, data_loader, self.model, self.CELoss, self.optimizer)

    def HDCL(self, dataset):
        s_loaders, q_loaders, s_loader_all, q_loader_all = self.get_dataloader(dataset)
        for epoch in range(self.args.n_epochs_g):
            self.train_step(epoch, s_loaders, q_loaders)
            self.finetune(q_loader_all)

            if epoch >= self.args.n_epochs_g - 100:
                self.swa_model.update_parameters(self.model)

    def initialization(self):
        train_features, train_labels = self.processor.get_pairs(flag='train')
        test_features, test_labels = self.processor.get_pairs(flag='test')

        train_len = len(train_features)

        features = torch.cat((train_features, test_features), dim=0)
        features = StandardScaler().fit_transform(features.cpu().numpy())

        train_features = torch.tensor(features[:train_len], dtype=torch.float32, device=self.args.device)
        test_features = torch.tensor(features[train_len:], dtype=torch.float32, device=self.args.device)

        self.train_features = train_features
        self.train_labels = train_labels

        self.train_loader = tud.DataLoader(tud.TensorDataset(train_features, train_labels), self.args.batch_size, shuffle=True)
        self.test_loader = tud.DataLoader(tud.TensorDataset(test_features, test_labels), self.args.batch_size, shuffle=False)

        self.m_set = self.find_m(train_features, train_labels)

    def train(self):
        if self.args.swa:
            weights = MLHelper.load(self.swa_model_file)
            if weights is not None:
                self.swa_model.load_state_dict(weights)
                return
        else:
            weights = MLHelper.load(self.model_file)
            if weights is not None:
                self.model.load_state_dict(weights)
                return

        dataset = self.UDG(self.train_features, self.train_labels)
        self.HDCL(dataset)

        torch.save(self.model.state_dict(), self.model_file)
        torch.save(self.swa_model.state_dict(), self.swa_model_file)
        torch.cuda.empty_cache()

    def test(self):
        if self.args.swa:
            return self.trainer.predict(self.test_loader, self.swa_model)
        else:
            return self.trainer.predict(self.test_loader, self.model)