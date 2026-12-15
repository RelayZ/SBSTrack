import importlib
import os


class EnvSettings:
    def __init__(self, workspace_dir='', data_dir='', save_dir=''):
        self.prj_dir = workspace_dir
        self.save_dir = save_dir
        self.results_path = os.path.join(save_dir, 'test/tracking_results')
        self.result_plot_path = os.path.join(save_dir, 'test/result_plots')
        self.tn_packed_results_path = ''
        self.lasot_path = os.path.join(data_dir, 'lasot')
        self.lasot_extension_subset_path = os.path.join(data_dir, 'lasot_extension_subset')
        self.trackingnet_path = os.path.join(data_dir, 'trackingnet')
        self.tnl2k_path = os.path.join(data_dir, 'tnl2k/test')
        self.uav_path = os.path.join(data_dir, 'uav')
        self.lasher_path = os.path.join(data_dir, 'lasher/testingset')
        self.rgbt234_path = os.path.join(data_dir, 'RGB-T234')
        self.visevent_path = os.path.join(data_dir, 'visevent')


def create_default_local_file_ITP_test(workspace_dir, data_dir, save_dir):
    """Write lib/test/evaluation/local.py with the benchmark and output paths."""
    comment = {'results_path': 'Where to store tracking results'}
    path = os.path.join(os.path.dirname(__file__), 'local.py')
    settings = EnvSettings(workspace_dir, data_dir, save_dir)
    with open(path, 'w') as f:
        f.write('from lib.test.evaluation.environment import EnvSettings\n\n')
        f.write('def local_env_settings():\n')
        f.write('    settings = EnvSettings()\n\n')
        f.write('    # Set your local paths here.\n\n')
        for attr, attr_val in vars(settings).items():
            if attr in comment:
                f.write('    settings.{} = \'{}\'    # {}\n'.format(attr, attr_val, comment[attr]))
            else:
                f.write('    settings.{} = \'{}\'\n'.format(attr, attr_val))
        f.write('\n    return settings\n\n')


def env_settings():
    try:
        env_module = importlib.import_module('lib.test.evaluation.local')
        return env_module.local_env_settings()
    except ImportError:
        env_file = os.path.join(os.path.dirname(__file__), 'local.py')
        raise RuntimeError('lib/test/evaluation/local.py is missing. Create it with tracking/create_default_local_file.py '
                           'and set the paths in "{}".'.format(env_file))
