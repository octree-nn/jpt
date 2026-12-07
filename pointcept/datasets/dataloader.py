from functools import partial
import weakref
import torch
import math
import torch.utils.data
import torch.distributed as dist
from torch.utils.data import Sampler

import pointcept.utils.comm as comm
from pointcept.datasets.utils import point_collate_fn
from pointcept.datasets import ConcatDataset
from pointcept.utils.env import set_seed


class MultiDatasetDummySampler:
    def __init__(self):
        self.dataloader = None

    def set_epoch(self, epoch):
        if comm.get_world_size() > 1:
            for dataloader in self.dataloader.dataloaders:
                dataloader.sampler.set_epoch(epoch)
        return


class MultiDatasetDataloader:
    """
    Multiple Datasets Dataloader, batch data from a same dataset and mix up ratio determined by loop of each sub dataset.
    The overall length is determined by the main dataset (first) and loop of concat dataset.
    """

    def __init__(
        self,
        concat_dataset: ConcatDataset,
        batch_size_per_gpu: int,
        num_worker_per_gpu: int,
        mix_prob=0,
        seed=None,
    ):
        self.datasets = concat_dataset.datasets
        self.ratios = [dataset.loop for dataset in self.datasets]
        # reset data loop, original loop serve as ratios
        for dataset in self.datasets:
            dataset.loop = 1
        # determine union training epoch by main dataset
        self.datasets[0].loop = concat_dataset.loop
        # build sub-dataloaders
        self.dataloaders = []
        for dataset_id, dataset in enumerate(self.datasets):
            if comm.get_world_size() > 1:
                sampler = torch.utils.data.distributed.DistributedSampler(dataset)
            else:
                sampler = None

            init_fn = (
                partial(
                    self._worker_init_fn,
                    dataset_id=dataset_id,
                    num_workers=num_worker_per_gpu,
                    num_datasets=len(self.datasets),
                    rank=comm.get_rank(),
                    seed=seed,
                )
                if seed is not None
                else None
            )
            self.dataloaders.append(
                torch.utils.data.DataLoader(
                    dataset,
                    batch_size=batch_size_per_gpu,
                    shuffle=(sampler is None),
                    num_workers=num_worker_per_gpu,
                    sampler=sampler,
                    collate_fn=partial(point_collate_fn, mix_prob=mix_prob),
                    pin_memory=True,
                    worker_init_fn=init_fn,
                    drop_last=True,
                    persistent_workers=True,
                )
            )
        self.sampler = MultiDatasetDummySampler()
        self.sampler.dataloader = weakref.proxy(self)

    def __iter__(self):
        iterator = [iter(dataloader) for dataloader in self.dataloaders]
        while True:
            for i in range(len(self.ratios)):
                for _ in range(self.ratios[i]):
                    try:
                        batch = next(iterator[i])
                    except StopIteration:
                        if i == 0:
                            return
                        else:
                            iterator[i] = iter(self.dataloaders[i])
                            batch = next(iterator[i])
                    yield batch

    def __len__(self):
        main_data_loader_length = len(self.dataloaders[0])
        return (
            main_data_loader_length // self.ratios[0] * sum(self.ratios)
            + main_data_loader_length % self.ratios[0]
        )

    @staticmethod
    def _worker_init_fn(worker_id, num_workers, dataset_id, num_datasets, rank, seed):
        worker_seed = (
            num_workers * num_datasets * rank
            + num_workers * dataset_id
            + worker_id
            + seed
        )
        set_seed(worker_seed)


class RatioShuffleSampler(Sampler):
    """Sample ConcatDataset by ratios, globally shuffle, then shard across ranks."""

    def __init__(
        self,
        concat_dataset: ConcatDataset,
        ratios: list,
        batch_size_per_gpu: int,
        seed=0,
    ):
        self.ratios = ratios
        self.seed = seed
        self.epoch = 0
        self.rank = comm.get_rank()
        self.world_size = comm.get_world_size()
        self.dataset_lengths = [len(dataset) for dataset in concat_dataset.datasets]

        if len(ratios) != len(self.dataset_lengths) or not ratios:
            raise ValueError("One sampling ratio is required for each sub-dataset")
        if not all(math.isfinite(ratio) and ratio > 0 for ratio in ratios):
            raise ValueError("Dataset ratios must be finite and positive")
        if not all(length > 0 for length in self.dataset_lengths):
            raise ValueError("Ratio sampling requires non-empty sub-datasets")
        if concat_dataset.loop <= 0 or batch_size_per_gpu <= 0:
            raise ValueError("Dataset loop and batch size must be positive")
        assert all(dataset.loop == 1 for dataset in concat_dataset.datasets)
        assert len(concat_dataset.data_list) == sum(self.dataset_lengths)

        self.offsets = [0]
        for length in self.dataset_lengths[:-1]:
            self.offsets.append(self.offsets[-1] + length)

        self.main_count = self.dataset_lengths[0] * concat_dataset.loop
        self.num_samples_per_dataset = [
            int(round(self.main_count * ratio / ratios[0])) for ratio in ratios
        ]
        self.global_num_samples = sum(self.num_samples_per_dataset)
        self.global_batch_size = self.world_size * batch_size_per_gpu
        self.total_size = (
            self.global_num_samples // self.global_batch_size
        ) * self.global_batch_size
        self.num_samples = self.total_size // self.world_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _sample_dataset(self, dataset_idx, count, generator):
        length = self.dataset_lengths[dataset_idx]
        offset = self.offsets[dataset_idx]
        sampled = []
        while len(sampled) < count:
            perm = torch.randperm(length, generator=generator).tolist()
            take = min(count - len(sampled), length)
            sampled.extend(offset + idx for idx in perm[:take])
        return sampled

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = []
        for dataset_idx, count in enumerate(self.num_samples_per_dataset):
            indices.extend(self._sample_dataset(dataset_idx, count, generator))
        order = torch.randperm(len(indices), generator=generator).tolist()
        indices = [indices[i] for i in order]
        indices = indices[: self.total_size]
        indices = indices[self.rank : self.total_size : self.world_size]
        assert len(indices) == self.num_samples
        return iter(indices)

    def __len__(self):
        return self.num_samples


class DistributedImbalancedSampler(Sampler):
    def __init__(
        self,
        dataset,
        sampled_dataset_index,
        sampled_dataset_limit,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
    ):
        if num_replicas is None:
            if not dist.is_available():
                num_replicas = 1
                rank = 0
            else:
                try:
                    num_replicas = dist.get_world_size()
                    rank = dist.get_rank()
                except:
                    num_replicas = 1
                    rank = 0

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.seed = seed
        self.sampled_dataset_index = sampled_dataset_index
        self.sampled_dataset_limit = sampled_dataset_limit
        self.shuffle = shuffle

        self.lengths = [len(d) for d in dataset.datasets]
        self.offsets = [0] + list(
            torch.cumsum(torch.tensor(self.lengths), 0)[:-1].numpy()
        )
        self.total_size_per_epoch = (
            sum(self.lengths)
            - self.lengths[self.sampled_dataset_index]
            + self.sampled_dataset_limit
        )
        self.num_samples = math.ceil(self.total_size_per_epoch / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        indices = []
        for i, length in enumerate(self.lengths):
            if i == self.sampled_dataset_index:
                sub_indices = (
                    torch.randperm(length, generator=g)[: self.sampled_dataset_limit]
                    + self.offsets[i]
                )
                indices.append(sub_indices)
            else:
                sub_indices = torch.arange(length) + self.offsets[i]
                indices.append(sub_indices)

        final_indices = torch.cat(indices)

        if self.shuffle:
            final_indices = final_indices[
                torch.randperm(len(final_indices), generator=g)
            ]

        final_indices = final_indices.tolist()
        padding_size = self.total_size - len(final_indices)
        if padding_size <= len(final_indices):
            final_indices += final_indices[:padding_size]
        else:
            final_indices += (
                final_indices * math.ceil(padding_size / len(final_indices))
            )[:padding_size]

        assert len(final_indices) == self.total_size

        offset = self.num_samples * self.rank
        subsample_indices = final_indices[offset : offset + self.num_samples]

        return iter(subsample_indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch
