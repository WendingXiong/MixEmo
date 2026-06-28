import os

import torch
import torch.nn as nn

from helper.calculate import CalcHelper
from helper.gantrainer import WGANGPTrainer


class Generator(nn.Module):
    def __init__(self, n_feature):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(n_feature, n_feature * 2), nn.ReLU(),
            nn.Linear(n_feature * 2, n_feature * 4), nn.ReLU(),
            nn.Linear(n_feature * 4, n_feature * 4), nn.ReLU(),
            nn.Linear(n_feature * 4, n_feature * 4), nn.ReLU(),
            nn.Linear(n_feature * 4, n_feature * 2), nn.ReLU(),
            nn.Linear(n_feature * 2, n_feature),
        )

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self, n_feature):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(n_feature, n_feature * 2), nn.ReLU(),
            nn.Linear(n_feature * 2, n_feature * 4), nn.ReLU(),
            nn.Linear(n_feature * 4, n_feature * 4), nn.ReLU(),
            nn.Linear(n_feature * 4, n_feature * 4), nn.ReLU(),
            nn.Linear(n_feature * 4, n_feature * 2), nn.ReLU(),
            nn.Linear(n_feature * 2, 1),
        )

    def forward(self, x):
        return self.model(x)


class ERGANTrainer(WGANGPTrainer):
    def __init__(self, args, flag, save):
        g_model = Generator(args.n_feature).to(torch.float32).to(args.device)
        d_model = Discriminator(args.n_feature).to(torch.float32).to(args.device)

        super(ERGANTrainer, self).__init__(args, g_model, d_model)

        self.append_loss_g('bou_loss', self.boundary_penalty)
        self.append_loss_g('dsim_loss', self.similarity_penalty)

        self.flag = flag
        self.save = save
        self.data_str = args.data_str

    def train(self, dataset, g_model_file=None, d_model_file=None, command='G'):
        if self.save and g_model_file is None:
            model_path = '{}GAN/'.format(self.args.model_path)
            picture_path = '{}GAN/'.format(self.args.picture_path)

            os.makedirs(model_path, exist_ok=True)
            os.makedirs(picture_path, exist_ok=True)

            g_model_file = '{}G_{}_{}.pth'.format(model_path, self.data_str, self.flag)

        super().train(dataset, g_model_file=g_model_file, d_model_file=d_model_file, command=command)

        # picture_file = '{}_{}'.format(self.data_str, self.flag)
        # self.visualize(picture_path, picture_file)

    def similarity_penalty(self, fake_data, real_data):
        fake_data = fake_data.view(fake_data.size(0), -1)
        real_data = real_data.view(real_data.size(0), -1)

        dist_matrix_ff = torch.cdist(fake_data, fake_data)
        dist_matrix_fr = torch.cdist(fake_data, real_data)

        similarity = torch.triu(torch.exp(-dist_matrix_ff / self.args.sigma), diagonal=1)
        similarity += torch.triu(torch.exp(-dist_matrix_fr / self.args.sigma), diagonal=1)

        return torch.sum(similarity) * self.args.lambda_dsim

    def boundary_penalty(self, fake_data, real_data):
        loss = CalcHelper.sinkhorn_wasserstein(real_data, fake_data)

        return loss * self.args.lambda_bou