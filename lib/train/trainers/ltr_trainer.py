import os
import datetime
from collections import OrderedDict

from lib.train.trainers import BaseTrainer
from lib.train.admin import AverageMeter, StatValue
from lib.train.admin import TensorboardWriter
import torch
import time
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast
from torch.amp import GradScaler

from lib.utils.misc import get_world_size


class LTRTrainer(BaseTrainer):
    def __init__(self, actor, loaders, optimizer, settings, lr_scheduler=None, use_amp=False):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        super().__init__(actor, loaders, optimizer, settings, lr_scheduler)
        self._set_default_settings()

        # Initialize statistics variables
        self.stats = OrderedDict({loader.name: None for loader in self.loaders})

        # Initialize tensorboard
        if settings.local_rank in [-1, 0]:
            tensorboard_writer_dir = os.path.join(self.settings.env.tensorboard_dir, self.settings.project_path)
            if not os.path.exists(tensorboard_writer_dir):
                os.makedirs(tensorboard_writer_dir)
            self.tensorboard_writer = TensorboardWriter(tensorboard_writer_dir, [l.name for l in loaders])

        self.move_data_to_gpu = getattr(settings, 'move_data_to_gpu', True)
        self.settings = settings
        self.use_amp = use_amp
        if use_amp:
            self.scaler = GradScaler('cuda')

    def _set_default_settings(self):
        # Dict of all default values
        default = {'print_interval': 10,
                   'print_stats': None,
                   'description': ''}

        for param, default_value in default.items():
            if getattr(self.settings, param, None) is None:
                setattr(self.settings, param, default_value)

    def cycle_dataset(self, loader):
        """Do a cycle of training or validation."""

        self.actor.train(loader.training)
        torch.set_grad_enabled(loader.training)

        self._init_timing()


        for i, data in enumerate(loader, 1):
            self.data_read_done_time = time.time()
            # get inputs
            if self.move_data_to_gpu:
                data = data.to(self.device, non_blocking=True)

            self.data_to_gpu_time = time.time()

            data['epoch'] = self.epoch
            data['settings'] = self.settings
            data['num_epoch'] = self.settings.num_epoch
            data['search_area_factor'] = self.settings.search_area_factor['search']
            # forward pass
            if not self.use_amp:
                loss, stats = self.actor(data)
            else:
                with autocast('cuda'):
                    loss, stats = self.actor(data)

            # backward pass and update weights
            if loader.training:
                self.optimizer.zero_grad(set_to_none=True)
                if not self.use_amp:
                    loss.backward()
                    if self.settings.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self.actor.net.parameters(), self.settings.grad_clip_norm)
                    self.optimizer.step()
                else:
                    # mixed precision (default): gradients are not clipped, as in the paper runs
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            # update statistics
            batch_size = data['template_images'].shape[loader.stack_dim]
            self._update_stats(stats, batch_size, loader)

            # print statistics
            self._print_stats(i, loader, batch_size)

        # calculate ETA after every epoch
        epoch_time = self.prev_time - self.start_time
        avg_data_time = self.avg_date_time / self.num_frames * batch_size
        avg_gpu_trans_time = self.avg_gpu_trans_time / self.num_frames * batch_size
        avg_forward_time = self.avg_forward_time / self.num_frames * batch_size
        avg_total_time = epoch_time / max(self.num_frames, 1) * batch_size
        epoch_fps = self.num_frames / max(epoch_time, 1e-9)
        self._log_epoch_summary(
            loader, epoch_time, avg_data_time, avg_gpu_trans_time, avg_forward_time,
            avg_total_time, epoch_fps)

    def train_epoch(self):
        """Do one epoch for each loader."""
        for loader in self.loaders:
            if self.epoch % loader.epoch_interval == 0:
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)
                self.cycle_dataset(loader)

        self._stats_new_epoch()
        if self.settings.local_rank in [-1, 0]:
            self._write_tensorboard()

    def _init_timing(self):
        self.num_frames = 0
        self.start_time = time.time()
        self.prev_time = self.start_time
        self.avg_date_time = 0
        self.avg_gpu_trans_time = 0
        self.avg_forward_time = 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def _update_stats(self, new_stats: OrderedDict, batch_size, loader):
        # Initialize stats if not initialized yet
        if loader.name not in self.stats.keys() or self.stats[loader.name] is None:
            self.stats[loader.name] = OrderedDict({name: AverageMeter() for name in new_stats.keys()})

        # add lr state
        if loader.training:
            lr_list = self.lr_scheduler.get_last_lr()
            for i, lr in enumerate(lr_list):
                var_name = 'LearningRate/group{}'.format(i)
                if var_name not in self.stats[loader.name].keys():
                    self.stats[loader.name][var_name] = StatValue()
                self.stats[loader.name][var_name].update(lr)

        for name, val in new_stats.items():
            if name not in self.stats[loader.name].keys():
                self.stats[loader.name][name] = AverageMeter()
            self.stats[loader.name][name].update(val, batch_size)

    @torch.no_grad()
    def _print_stats(self, i, loader, batch_size):
        # The rank gate must come after the state update; otherwise num_frames stays 0 on rank 1
        # and the epoch summary in cycle_dataset raises ZeroDivisionError.
        self.num_frames += batch_size
        current_time = time.time()
        batch_fps = batch_size / (current_time - self.prev_time)
        average_fps = self.num_frames / (current_time - self.start_time)
        prev_frame_time_backup = self.prev_time
        self.prev_time = current_time

        self.avg_date_time += (self.data_read_done_time - prev_frame_time_backup)
        self.avg_gpu_trans_time += (self.data_to_gpu_time - self.data_read_done_time)
        self.avg_forward_time += current_time - self.data_to_gpu_time

        if i % self.settings.print_interval == 0 or i == loader.__len__():
            if self.settings.local_rank not in [-1, 0]:
                return
            print_str = '[%s: %d, %d / %d] ' % (loader.name, self.epoch, i, loader.__len__())
            print_str += 'FPS: %.1f (%.1f)  ,  ' % (average_fps, batch_fps)

            print_str += 'BatchDataTime: %.3f  ,  BatchGPUTransTime: %.3f  ,  ' % (
                self.avg_date_time / self.num_frames * batch_size,
                self.avg_gpu_trans_time / self.num_frames * batch_size
            )
            print_str += 'ForwardTime: %.3f  ,  ' % (self.avg_forward_time / self.num_frames * batch_size)
            print_str += 'TotalTime: %.3f  ,  ' % ((current_time - self.start_time) / self.num_frames * batch_size)

            for name, val in self.stats[loader.name].items():
                if (self.settings.print_stats is None or name in self.settings.print_stats):
                    if hasattr(val, 'avg'):
                        print_str += '%s: %.5f  ,  ' % (name, val.avg)

            print(print_str[:-5])
            log_str = print_str[:-5] + '\n'
            with open(self.settings.log_file, 'a') as f:
                f.write(log_str)

    def _log_epoch_summary(self, loader, epoch_time, avg_data_time, avg_gpu_trans_time,
                           avg_forward_time, avg_total_time, epoch_fps):
        if self.settings.local_rank not in [-1, 0]:
            return
        data_pct = 100.0 * avg_data_time / max(avg_total_time, 1e-9)
        forward_pct = 100.0 * avg_forward_time / max(avg_total_time, 1e-9)
        lr_values = []
        if self.lr_scheduler is not None:
            lr_values = self.lr_scheduler.get_last_lr()
        lr_text = ",".join(f"{lr:.3e}" for lr in lr_values) if lr_values else "n/a"
        gpu_text = "n/a"
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            gpu_text = f"alloc={alloc_gb:.2f}GB,reserved={reserved_gb:.2f}GB"
        summary_items = []
        stats = self.stats.get(loader.name)
        if stats is not None:
            for name in ("Loss/total", "Init_iou", "Refine_IoU", "Refine_IoU/pred_cls",
                         "Assign/positive_count"):
                value = stats.get(name)
                if hasattr(value, "avg"):
                    summary_items.append(f"{name}={value.avg:.5f}")
        line = (
            f"[epoch_summary] loader={loader.name} epoch={self.epoch}/{self.settings.num_epoch} "
            f"batches={loader.__len__()} frames={self.num_frames} "
            f"time={datetime.timedelta(seconds=epoch_time)} fps={epoch_fps:.2f} "
            f"avg_data={avg_data_time:.4f}s ({data_pct:.1f}%) "
            f"avg_gpu_transfer={avg_gpu_trans_time:.4f}s "
            f"avg_forward_backward={avg_forward_time:.4f}s ({forward_pct:.1f}%) "
            f"avg_total={avg_total_time:.4f}s lr={lr_text} gpu_mem={gpu_text}"
        )
        if summary_items:
            line += " " + " ".join(summary_items)
        print(line)
        with open(self.settings.log_file, 'a') as f:
            f.write(line + "\n")

    @torch.no_grad()
    def _stats_new_epoch(self):
        # Record learning rate
        for loader in self.loaders:
            if loader.training:
                try:
                    lr_list = self.lr_scheduler.get_last_lr()
                except:
                    lr_list = self.lr_scheduler._get_lr(self.epoch)
                for i, lr in enumerate(lr_list):
                    var_name = 'LearningRate/group{}'.format(i)
                    if var_name not in self.stats[loader.name].keys():
                        self.stats[loader.name][var_name] = StatValue()
                    self.stats[loader.name][var_name].update(lr)

        for loader_stats in self.stats.values():
            if loader_stats is None:
                continue
            for stat_value in loader_stats.values():
                if hasattr(stat_value, 'new_epoch'):
                    stat_value.new_epoch()

    def _write_tensorboard(self):
        if self.epoch == 1:
            self.tensorboard_writer.write_info(self.settings.script_name, self.settings.description)

        self.tensorboard_writer.write_epoch(self.stats, self.epoch)
