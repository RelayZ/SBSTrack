import os
import glob
import torch
import traceback
from lib.train.admin import _unwrap_model
from torch.utils.data.distributed import DistributedSampler


class BaseTrainer:
    """Base trainer class. Contains functions for training and saving/loading checkpoints.
    Trainer classes should inherit from this one and overload the train_epoch function."""

    def __init__(self, actor, loaders, optimizer, settings, lr_scheduler=None):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        self.actor = actor
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.loaders = loaders

        self.update_settings(settings)

        self.epoch = 0
        self.stats = {}

        self.device = getattr(settings, 'device', None)
        if self.device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() and settings.use_gpu else "cpu")

        if not hasattr(self.actor.net, "module"):
            self.actor.net.to(self.device, non_blocking=True)
        self.settings = settings

    def update_settings(self, settings=None):
        """Updates the trainer settings. Must be called to update internal settings."""
        if settings is not None:
            self.settings = settings

        if self.settings.env.workspace_dir is not None:
            self.settings.env.workspace_dir = os.path.expanduser(self.settings.env.workspace_dir)
            if self.settings.save_dir is None:
                self._checkpoint_dir = os.path.join(self.settings.env.workspace_dir, 'checkpoints')
            else:
                self._checkpoint_dir = os.path.join(self.settings.save_dir, 'checkpoints')
            print("checkpoints will be saved to %s" % self._checkpoint_dir)

            if self.settings.local_rank in [-1, 0]:
                if not os.path.exists(self._checkpoint_dir):
                    print("Creating the checkpoint directory")
                    os.makedirs(self._checkpoint_dir)
        else:
            self._checkpoint_dir = None

    def train(self, cfg, load_latest=False, fail_safe=True):
        """Do training for cfg.TRAIN.EPOCH epochs.
        args:
            load_latest - Bool indicating whether to resume from latest epoch.
            fail_safe - Bool indicating whether the training to automatically restart in case of any crashes.
        """

        max_epochs = cfg.TRAIN.EPOCH
        epoch = -1
        num_tries = 1
        completed_training = False
        for i in range(num_tries):
            try:
                if load_latest:
                    self.load_checkpoint()
                for epoch in range(self.epoch+1, max_epochs+1):
                    self.epoch = epoch

                    self.train_epoch()

                    if self.lr_scheduler is not None:
                        if self.settings.scheduler_type != 'cosine':
                            self.lr_scheduler.step()
                        else:
                            self.lr_scheduler.step(epoch - 1)
                    # save every SAVE_INTERVAL epochs and at the end
                    save_every_epoch = getattr(self.settings, "save_every_epoch", False)
                    save_interval = max(1, int(getattr(self.settings, "save_interval", 50)))
                    if epoch > (max_epochs - 1) or save_every_epoch or epoch % save_interval == 0:
                        if self._checkpoint_dir:
                            if self.settings.local_rank in [-1, 0]:
                                checkpoint_path = self.save_checkpoint()
                                line = f"[checkpoint] epoch={epoch}/{max_epochs} path={checkpoint_path}"
                                print(line)
                                with open(self.settings.log_file, 'a') as f:
                                    f.write(line + "\n")
                completed_training = self.epoch >= max_epochs
            except:
                completed_training = False
                print('Training crashed at epoch {}'.format(epoch))
                if fail_safe:
                    self.epoch -= 1
                    load_latest = True
                    print('Traceback for the error!')
                    print(traceback.format_exc())
                    print('Restarting training from last epoch ...')
                else:
                    raise

        if not completed_training:
            raise RuntimeError(f"Training did not complete successfully; last finished epoch={self.epoch}, target={max_epochs}")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if self._checkpoint_dir and self.settings.local_rank in [-1, 0]:
            self._write_train_done(max_epochs)
        print('Finished training!')

    def train_epoch(self):
        raise NotImplementedError

    def save_checkpoint(self):
        """Saves a checkpoint of the network and other variables."""

        net = _unwrap_model(self.actor.net)

        actor_type = type(self.actor).__name__
        net_type = type(net).__name__
        net_state_dict = net.state_dict()
        state = {
            'epoch': self.epoch,
            'actor_type': actor_type,
            'net_type': net_type,
            'net': net_state_dict,
            'net_info': getattr(net, 'info', None),
            'constructor': getattr(net, 'constructor', None),
            'optimizer': self.optimizer.state_dict(),
            'loss_weight_manager': self.actor.loss_weight_manager.state_dict()
                                   if hasattr(self.actor, 'loss_weight_manager') else None,
            'stats': self.stats,
            'settings': self.settings
        }

        directory = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path)
        print(directory)
        if not os.path.exists(directory):
            print("directory doesn't exist. creating...")
            os.makedirs(directory)

        # First save as a tmp file
        tmp_file_path = '{}/{}_ep{:04d}.tmp'.format(directory, net_type, self.epoch)
        torch.save(state, tmp_file_path)

        file_path = '{}/{}_ep{:04d}.pth.tar'.format(directory, net_type, self.epoch)

        # Now rename to actual checkpoint. os.rename seems to be atomic if files are on same filesystem. Not 100% sure
        os.rename(tmp_file_path, file_path)
        return file_path

    def _write_train_done(self, max_epochs):
        directory = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path)
        checkpoint_list = sorted(glob.glob('{}/{}_ep{:04d}.pth.tar'.format(directory, '*', max_epochs)))
        if not checkpoint_list:
            raise FileNotFoundError(f"Final checkpoint for epoch {max_epochs} was not found in {directory}")
        done_path = os.path.join(directory, '.train_done')
        with open(done_path, 'w') as f:
            f.write(f"epoch={max_epochs}\n")
            f.write(f"checkpoint={checkpoint_list[-1]}\n")
        line = f"[train_done] epoch={max_epochs} path={done_path}"
        print(line)
        with open(self.settings.log_file, 'a') as f:
            f.write(line + "\n")

    def load_checkpoint(self, checkpoint = None, fields = None, ignore_fields = None, load_constructor = False):
        """Loads a network checkpoint file.

        Can be called in three different ways:
            load_checkpoint():
                Loads the latest epoch from the workspace. Use this to continue training.
            load_checkpoint(epoch_num):
                Loads the network at the given epoch number (int).
            load_checkpoint(path_to_checkpoint):
                Loads the file from the given absolute path (str).
        """

        net = _unwrap_model(self.actor.net)

        actor_type = type(self.actor).__name__
        net_type = type(net).__name__

        if checkpoint is None:
            # Load most recent checkpoint
            checkpoint_list = sorted(glob.glob('{}/{}/{}_ep*.pth.tar'.format(self._checkpoint_dir,
                                                                             self.settings.project_path, net_type)))
            if checkpoint_list:
                checkpoint_path = checkpoint_list[-1]
            else:
                print('No matching checkpoint file found')
                return
        elif isinstance(checkpoint, int):
            # Checkpoint is the epoch number
            checkpoint_path = '{}/{}/{}_ep{:04d}.pth.tar'.format(self._checkpoint_dir, self.settings.project_path,
                                                                 net_type, checkpoint)
        elif isinstance(checkpoint, str):
            # checkpoint is the path
            if os.path.isdir(checkpoint):
                checkpoint_list = sorted(glob.glob('{}/*_ep*.pth.tar'.format(checkpoint)))
                if checkpoint_list:
                    checkpoint_path = checkpoint_list[-1]
                else:
                    raise Exception('No checkpoint found')
            else:
                checkpoint_path = os.path.expanduser(checkpoint)
        else:
            raise TypeError

        # Load network
        print("Loading checkpoint from {}".format(checkpoint_path))
        checkpoint_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        if checkpoint_dict.get('net_type') != net_type:
            raise AssertionError('Network is not of correct type.')

        if fields is None:
            fields = checkpoint_dict.keys()
        if ignore_fields is None:
            ignore_fields = ['settings']
        # the scheduler is never loaded; its epoch is set below
        ignore_fields.extend(['lr_scheduler', 'constructor', 'net_type', 'actor_type', 'net_info'])

        # Load all fields
        for key in fields:
            if key in ignore_fields:
                continue
            if key == 'net':
                net.load_state_dict(checkpoint_dict[key])
            elif key == 'optimizer':
                self.optimizer.load_state_dict(checkpoint_dict[key])
            elif key == 'loss_weight_manager':
                if checkpoint_dict[key] is not None and hasattr(self.actor, 'loss_weight_manager'):
                    self.actor.loss_weight_manager.load_state_dict(checkpoint_dict[key], strict=False)
            else:
                setattr(self, key, checkpoint_dict[key])

        # Set the net info
        if load_constructor and 'constructor' in checkpoint_dict and checkpoint_dict['constructor'] is not None:
            net.constructor = checkpoint_dict['constructor']
        if 'net_info' in checkpoint_dict and checkpoint_dict['net_info'] is not None:
            net.info = checkpoint_dict['net_info']

        # Update the epoch in lr scheduler
        if 'epoch' in fields:
            self.lr_scheduler.last_epoch = self.epoch
            for loader in self.loaders:
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)
        print("Checkpoint loaded at epoch {}".format(self.epoch))
        return True
