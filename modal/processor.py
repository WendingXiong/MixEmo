import torch
from torch import nn


class Processor:
    def __init__(self):
        self.args = None
        self.model = None
        self.trainer = None
        self.train_loader = None
        self.test_loader = None

    def train(self):
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.bb_lr)
        model_file = '{}{}-backbone.pth'.format(self.args.model_path, self.args.model_str)
        picture_file = '{}-backbone'.format(self.args.model_str)

        self.trainer.fit(self.args.n_epochs, self.train_loader, self.model, loss_fn, optimizer, model_file=model_file, record=True)
        self.trainer.visualize(self.args.picture_path + '/backbone/', picture_file)

    def test(self):
        return self.trainer.predict(self.test_loader, self.model)

    def get_pairs(self, flag):
        self.model = self.model.to(self.args.device)
        self.model.eval()

        features = list()
        labels = list()

        with torch.no_grad():
            if flag == 'train':
                for batch_x, batch_y in self.train_loader:
                    batch_x = batch_x.to(self.args.device)
                    batch_y = batch_y.to(self.args.device)
                    batch_f = self.model.extract(batch_x)
                    features.append(batch_f)
                    labels.append(batch_y)
            elif flag == 'test':
                for batch_x, batch_y in self.test_loader:
                    batch_x = batch_x.to(self.args.device)
                    batch_y = batch_y.to(self.args.device)
                    batch_f = self.model.extract(batch_x)
                    features.append(batch_f)
                    labels.append(batch_y)
            else:
                for batch_x, batch_y in self.train_loader:
                    batch_x = batch_x.to(self.args.device)
                    batch_y = batch_y.to(self.args.device)
                    batch_f = self.model.extract(batch_x)
                    features.append(batch_f)
                    labels.append(batch_y)

                for batch_x, batch_y in self.test_loader:
                    batch_x = batch_x.to(self.args.device)
                    batch_y = batch_y.to(self.args.device)
                    batch_f = self.model.extract(batch_x)
                    features.append(batch_f)
                    labels.append(batch_y)

        features = torch.cat(features, dim=0)
        labels = torch.cat(labels, dim=0)

        return features, labels