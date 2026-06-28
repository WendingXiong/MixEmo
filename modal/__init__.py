__all__ = [
    'get_processor',
]

from modal.chest import ChestProcessor
from modal.eeg import EEGProcessor
from modal.event import EventProcessor
from method.config import DataModal


def get_processor(args):
    if args.data_name in DataModal.EEG:
        return EEGProcessor(args)
    elif args.data_name in DataModal.PM:
        return ChestProcessor(args)
    elif args.data_name in DataModal.EVENT:
        return EventProcessor(args)
    else:
        raise NotImplementedError