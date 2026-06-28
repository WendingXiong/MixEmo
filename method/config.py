class ExperimentType:
    ABLATION = 'ablation'
    SENSITIVITY = 'sensitivity'

    EXP_LIST = [ABLATION, SENSITIVITY]


class DataModal:
    DEAP = 'DEAP'
    SEED = 'SEED'
    WESAD = 'WESAD'
    SE_F1530 = 'SE-F1530'
    SE_R1510 = 'SE-R1510'

    EEG = [DEAP, SEED]
    PM = [WESAD]
    EVENT = [SE_F1530, SE_R1510]

    DATA_LIST = [DEAP, SEED, WESAD, SE_F1530, SE_R1510]


class DivideType:
    GMM = 'GMM'
    NONE = 'NONE'

    DIV_LIST = [GMM, NONE]


class AugmentType:
    GAN = 'GAN'
    NONE = 'NONE'

    AUG_LIST = [GAN, NONE]


class Config:
    _DATASET = {
        # 32 Users
        DataModal.DEAP: {
            # model
            'bb_lr': 1e-4,
            'with_bn': True,
            'n_epochs': 100,
            'n_classes': 4,
            'batch_size': 256,
            'in_channels': 5,
            'hid_channels': 128,
            'n_feature': 1024,
            'grid_size': (9, 9),

            # k-fold
            'K': 4,

            # UDG
            'lr': 1e-4,
            'ratio': 2,
            'div_type': 'GM',
            'max_comp': 100,
            'gap_comp': 10,
            'm_set': {
                0: 5,
                1: 5,
                2: 5,
                3: 5,
            },

            # HDCL
            'n_epochs_g': 1000,
            'n_epochs_s': 10,
        },

        # 15 Users
        DataModal.SEED: {
            # model
            'bb_lr': 1e-4,
            'with_bn': True,
            'n_epochs': 100,
            'n_classes': 3,
            'batch_size': 256,
            'in_channels': 5,
            'hid_channels': 128,
            'n_feature': 1024,
            'grid_size': (9, 9),

            # k-fold
            'K': 5,

            # UDG
            'lr': 1e-4,
            'ratio': 2,
            'div_type': 'GM',
            'max_comp': 50,
            'gap_comp': 10,
            'm_set': {
                0: 5,
                1: 5,
                2: 5,
            },

            # HDCL
            'n_epochs_g': 1000,
            'n_epochs_s': 10,
        },

        # 15 Users
        DataModal.WESAD: {
            # model
            'bb_lr': 1e-3,
            'with_bn': True,
            'n_epochs': 10,
            'n_classes': 3,
            'batch_size': 512,
            'n_input': 8,
            'n_hidden': 256,
            'n_feature': 1024,

            # k-fold
            'K': 5,

            # UDG
            'lr': 1e-4,
            'ratio': 2,
            'div_type': 'GM',
            'max_comp': 50,
            'gap_comp': 10,
            'm_set': {
                0: 5,
                1: 5,
                2: 5,
            },

            # HDCL
            'n_epochs_g': 1000,
            'n_epochs_s': 10,
        },

        # 15 Users
        DataModal.SE_F1530: {
            # model
            'bb_lr': 1e-3,
            'with_bn': True,
            'n_epochs': 1500,
            'n_classes': 3,
            'batch_size': 48,
            'n_input': 5,
            'n_hidden': 64,
            'n_layers': 6,
            'n_feature': 512,

            # k-fold
            'K': 5,

            # UDG
            'lr': 1e-4,
            'ratio': 2,
            'div_type': 'GM',
            'max_comp': 20,
            'gap_comp': 4,
            'm_set': {
                0: 5,
                1: 5,
                2: 5,
            },

            # HDCL
            'n_epochs_g': 1500,
            'n_epochs_s': 20,
        },

        # 15 Users
        DataModal.SE_R1510: {
            # model
            'bb_lr': 1e-3,
            'with_bn': True,
            'n_epochs': 1500,
            'n_classes': 3,
            'batch_size': 30,
            'n_input': 5,
            'n_hidden': 64,
            'n_layers': 6,
            'n_feature': 512,

            # k-fold
            'K': 5,

            # UDG
            'lr': 1e-4,
            'ratio': 2,
            'div_type': 'GM',
            'max_comp': 20,
            'gap_comp': 4,
            'm_set': {
                0: 5,
                1: 5,
                2: 5,
            },

            # HDCL
            'n_epochs_g': 1500,
            'n_epochs_s': 20,
        },
    }

    @staticmethod
    def get_config(data_name):
        return Config._DATASET[data_name]