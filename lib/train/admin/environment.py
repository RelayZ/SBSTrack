import importlib
import os
from collections import OrderedDict


def create_default_local_file_ITP_train(workspace_dir, data_dir):
    """Write lib/train/admin/local.py with the training-set paths under data_dir."""
    path = os.path.join(os.path.dirname(__file__), 'local.py')
    default_settings = OrderedDict({
        'workspace_dir': workspace_dir,
        'tensorboard_dir': os.path.join(workspace_dir, 'tensorboard'),
        'pretrained_networks': os.path.join(workspace_dir, 'pretrained_networks'),
        'lasot_dir': os.path.join(data_dir, 'lasot'),
        'got10k_dir': os.path.join(data_dir, 'got10k/train'),
        'trackingnet_dir': os.path.join(data_dir, 'trackingnet'),
        'coco_dir': os.path.join(data_dir, 'coco'),
        'vasttrack_dir': os.path.join(data_dir, 'vasttrack'),
        'tnl2k_dir': os.path.join(data_dir, 'tnl2k/train'),
        'depthtrack_dir': os.path.join(data_dir, 'depthtrack/train'),
        'lasher_dir': os.path.join(data_dir, 'lasher/trainingset'),
        'visevent_dir': os.path.join(data_dir, 'visevent/train'),
    })
    comment = {'workspace_dir': 'Base directory for saving network checkpoints.',
               'tensorboard_dir': 'Directory for tensorboard files.'}

    with open(path, 'w') as f:
        f.write('class EnvironmentSettings:\n')
        f.write('    def __init__(self):\n')
        for attr, attr_val in default_settings.items():
            if attr in comment:
                f.write('        self.{} = \'{}\'    # {}\n'.format(attr, attr_val, comment[attr]))
            else:
                f.write('        self.{} = \'{}\'\n'.format(attr, attr_val))


def env_settings():
    try:
        env_module = importlib.import_module('lib.train.admin.local')
        return env_module.EnvironmentSettings()
    except ImportError:
        env_file = os.path.join(os.path.dirname(__file__), 'local.py')
        raise RuntimeError('lib/train/admin/local.py is missing. Create it with tracking/create_default_local_file.py '
                           'and set the dataset paths in "{}".'.format(env_file))
