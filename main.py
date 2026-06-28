import argparse
import os
from helper.debug import DebugHelper
from helper.machinelearning import MLHelper

import torch

from method.config import Config, ExperimentType, DataModal, AugmentType, DivideType
from method.mixemo import MixEmo


def parse_input_args():
    parser = argparse.ArgumentParser(description='Parameters of Experiment.')
    parser.add_argument('--data_name', type=str, required=True)
    parser.add_argument('--exp_name', type=str, required=True)
    parser.add_argument('--div_type', type=str, required=False, default=DivideType.GMM)
    parser.add_argument('--aug_type', type=str, required=False, default=AugmentType.GAN)
    parser.add_argument('--lr', type=float, required=False, default=0.0)
    parser.add_argument('--n_feature', type=int, required=False, default=0)
    parser.add_argument('--wgu', type=int, required=False, default=0)
    parser.add_argument('--swa', type=int, required=False, default=0)
    parser.add_argument('--lambda_bou', type=float, required=False, default=5.0)
    parser.add_argument('--lambda_dsim', type=float, required=False, default=5.0)

    return parser.parse_args()

def get_run_args(input_args, fold_id=0):
    assert input_args.data_name in DataModal.DATA_LIST, 'Unknown dataset: {}'.format(input_args.data_name)
    assert input_args.exp_name in ExperimentType.EXP_LIST, 'Unknown experiment: {}'.format(input_args.exp_name)
    assert input_args.div_type in DivideType.DIV_LIST, 'Unknown divide: {}'.format(input_args.div_type)
    assert input_args.aug_type in AugmentType.AUG_LIST, 'Unknown augment: {}'.format(input_args.aug_type)

    if input_args.data_name == DataModal.DEAP:
        device = MLHelper.get_gpu(0)
    elif input_args.data_name == DataModal.SEED:
        device = MLHelper.get_gpu(1)
    elif input_args.data_name == DataModal.WESAD:
        device = MLHelper.get_gpu(2)
    else:
        device = MLHelper.get_gpu(0)

    config = Config.get_config(input_args.data_name)
    parser = argparse.ArgumentParser(description='Parameters of MixEmo.')

    lr = config['lr'] if input_args.lr == 0.0 else input_args.lr
    n_feature = config['n_feature'] if input_args.n_feature == 0 else input_args.n_feature

    # dataset
    parser.add_argument('--K', type=int, default=config['K'])
    parser.add_argument('--device', type=int, default=device)
    parser.add_argument('--fold_id', type=int, default=fold_id)
    parser.add_argument('--exp_name', type=str, default=input_args.exp_name)
    parser.add_argument('--data_name', type=str, default=input_args.data_name)

    # model
    parser.add_argument('--bb_lr', type=float, default=config['bb_lr'])
    parser.add_argument('--with_bn', type=bool, default=config['with_bn'])
    parser.add_argument('--n_classes', type=int, default=config['n_classes'])
    parser.add_argument('--batch_size', type=int, default=config['batch_size'])
    parser.add_argument('--n_epochs', type=int, default=config['n_epochs'])
    parser.add_argument('--n_feature', type=int, default=n_feature)
    if input_args.data_name in DataModal.EEG:
        parser.add_argument('--in_channels', type=int, default=config['in_channels'])
        parser.add_argument('--hid_channels', type=int, default=config['hid_channels'])
        parser.add_argument('--grid_size', type=tuple, default=config['grid_size'])
    elif input_args.data_name in DataModal.PM:
        parser.add_argument('--n_input', type=int, default=config['n_input'])
        parser.add_argument('--n_hidden', type=int, default=config['n_hidden'])
    elif input_args.data_name in DataModal.EVENT:
        parser.add_argument('--n_input', type=int, default=config['n_input'])
        parser.add_argument('--n_hidden', type=int, default=config['n_hidden'])
        parser.add_argument('--n_layers', type=int, default=config['n_layers'])

    # UDG
    parser.add_argument('--ratio', type=int, default=config['ratio'])
    parser.add_argument('--max_comp', type=int, default=config['max_comp'])
    parser.add_argument('--gap_comp', type=int, default=config['gap_comp'])
    parser.add_argument('--m_set', type=dict, default=config['m_set'])
    parser.add_argument('--div_type', type=str, default=input_args.div_type)

    # GAN
    parser.add_argument('--sigma', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--g_epochs', type=int, default=1)
    parser.add_argument('--d_epochs', type=int, default=5)
    parser.add_argument('--g_lr', type=float, default=1e-5)
    parser.add_argument('--d_lr', type=float, default=1e-5)
    parser.add_argument('--aug_type', type=str, default=input_args.aug_type)
    parser.add_argument('--lambda_bou', type=float, default=input_args.lambda_bou)
    parser.add_argument('--lambda_dsim', type=float, default=input_args.lambda_dsim)

    # HDCL
    parser.add_argument('--lr', type=float, default=lr)
    parser.add_argument('--n_epochs_g', type=int, default=config['n_epochs_g'])
    parser.add_argument('--n_epochs_s', type=int, default=config['n_epochs_s'])
    parser.add_argument('--wgu', type=lambda x: bool(int(x)), default=input_args.wgu)
    parser.add_argument('--swa', type=lambda x: bool(int(x)), default=input_args.swa)

    # flag
    parser.add_argument('--data_str', type=str, default='[{}]-[{}]-[{}]-[{}]-[{}]feature-[{}]M-[{:.0e}]bb_lr-[{}]epochs-[{}]th'.format(input_args.div_type, input_args.aug_type, input_args.lambda_bou, input_args.lambda_dsim, n_feature, max(config['m_set'].values()), config['bb_lr'], config['n_epochs'], fold_id))
    parser.add_argument('--model_str', type=str, default='[{}]-[{}]-[{}]-[{}]-[{}]-[{}]feature-[{}]M-[{:.0e}]bb_lr-[{:.0e}]lr-[{}]epochs-[{}]epochs_g-[{}]epochs_s-[{}]experiment-[{}]th'.format(input_args.div_type, input_args.aug_type, input_args.lambda_bou, input_args.lambda_dsim, bool(input_args.wgu == 1), n_feature, max(config['m_set'].values()), config['bb_lr'], lr, config['n_epochs'], config['n_epochs_g'], config['n_epochs_s'], input_args.exp_name, fold_id))

    # path
    parser.add_argument('--data_path', type=str, default='./output/tmp/data/{}/{}_fold/'.format(input_args.data_name, config['K']))
    parser.add_argument('--model_path', type=str, default='./output/tmp/model/{}/{}_fold/'.format(input_args.data_name, config['K']))
    parser.add_argument('--split_path', type=str, default='./output/tmp/split/{}/{}_fold/'.format(input_args.data_name, config['K']))
    parser.add_argument('--log_path', type=str, default='./output/{}/{}/log/{}_fold/'.format(input_args.exp_name, input_args.data_name, config['K']))
    parser.add_argument('--picture_path', type=str, default='./output/{}/{}/picture/{}_fold/'.format(input_args.exp_name, input_args.data_name, config['K']))

    run_args = parser.parse_args()
    DebugHelper.error(str(run_args))

    os.makedirs(run_args.log_path, exist_ok=True)
    os.makedirs(run_args.model_path, exist_ok=True)
    os.makedirs(run_args.picture_path, exist_ok=True)
    os.makedirs(run_args.data_path, exist_ok=True)

    return run_args


class Experiment:
    @staticmethod
    def initialization():
        MLHelper.setup_seed(42)
        DebugHelper.set_debug_level(DebugHelper.DEBUG_LEVEL_ALL)
        DebugHelper.info('torch version: {}'.format(torch.__version__))
        DebugHelper.info('cuda count: {}'.format(torch.cuda.device_count()))
        DebugHelper.info('cuda available: {}'.format(torch.cuda.is_available()))

    @staticmethod
    def find_m(input_args):
        config = Config.get_config(input_args.data_name)
        for fold_id in range(config['K']):
            run_args = get_run_args(input_args, fold_id)
            mixemo = MixEmo(run_args)

            features, labels = mixemo.processor.get_pairs(flag='train')
            mixemo.find_m(features, labels)

    @staticmethod
    def main(input_args):
        all_y_true = list()
        all_y_pred = list()

        config = Config.get_config(input_args.data_name)
        for fold_id in range(config['K']):
            run_args = get_run_args(input_args, fold_id)
            mixemo = MixEmo(run_args)
            mixemo.train()

            y_true, y_pred = mixemo.test()

            all_y_true += y_true
            all_y_pred += y_pred
            MLHelper.record(y_true, y_pred, run_args.log_path, '{}'.format(run_args.model_str))
            MLHelper.record(all_y_true, all_y_pred, run_args.log_path, '{}-avg'.format(run_args.model_str[:-6]))

def main():
    input_args = parse_input_args()

    Experiment.initialization()
    Experiment.main(input_args)


if __name__ == '__main__':
    main()
    # python main.py --data_name SE-F1530 --exp_name proof
