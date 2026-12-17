"""ZipNeRF/Trainer.py"""

import torch

import Framework
from Logging import Logger
from Datasets.Base import BaseDataset
from Methods.Base.GuiTrainer import GuiTrainer
from Methods.Base.utils import pre_training_callback, training_callback
from Methods.ZipNeRF.Loss import ZipNeRFLoss
from Methods.ZipNeRF.ZipNeRFCudaBackend import native


@Framework.Configurable.configure(
    NUM_ITERATIONS=25_000,
    BATCH_SIZE=65_536,
    GRID_UPDATE_PERIOD=1,  # average grid gradients over this many batches; MLPs update every batch
    ANNEAL_SLOPE=10.0,  # slope of the annealing of the proposal weights used for resampling
    LEARNING_RATE=Framework.ConfigParameterList(
        INIT=0.01,
        FINAL=0.001,
        DELAY_STEPS=2_500,
        DELAY_MULT=1e-8,
    ),
    LOSS=Framework.ConfigParameterList(
        CHARBONNIER_PADDING=0.001,
        LAMBDA_INTERLEVEL=0.01,
        INTERLEVEL_BLURS=[0.03, 0.003],
        LAMBDA_DISTORTION=0.01,
        DISTORTION_POWER=-0.25,
        DISTORTION_PREMULT=10_000.0,
        LAMBDA_GRID_REGULARIZATION=0.1,
    ),
)
class ZipNeRFTrainer(GuiTrainer):
    """Defines the trainer for the ZipNeRF method."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if not isinstance(self.GRID_UPDATE_PERIOD, int) or self.GRID_UPDATE_PERIOD < 1:
            raise ValueError("GRID_UPDATE_PERIOD must be a positive integer")
        self.optimizer = native.training_optimizer(self.model, self.LOSS.LAMBDA_GRID_REGULARIZATION)
        rate = self.LEARNING_RATE
        self.lr_policy = native.LRDecayPolicy(rate.INIT, rate.FINAL, rate.DELAY_STEPS, rate.DELAY_MULT, self.NUM_ITERATIONS)
        self.seed_offset = Framework.config.GLOBAL.RANDOM_SEED << 24
        self.loss = ZipNeRFLoss()
        self.ray_pool = None

    @pre_training_callback(priority=1000)
    @torch.no_grad()
    def setup_ray_pool(self, _, dataset: BaseDataset) -> None:
        """Gathers the pixels of all training views, from which the rays of each batch are generated."""
        views = list(dataset.train())
        self.ray_pool = native.ray_pool(views)
        Logger.log_info(f'ray pool: {self.ray_pool[-1].shape[0]:,} pixels from {len(views)} views')

    def compute_gradients(
        self,
        rays: tuple[torch.Tensor, ...],
        rgb: torch.Tensor,
        seed: int,
        near: float,
        far: float,
        anneal: float,
        compute_loss_sums: bool,
    ) -> torch.Tensor | None:
        """Accumulate batch gradients and optionally return data, MSE, interlevel and distortion sums."""
        return native.compute_gradients(self, rays, rgb, seed, self.model.ray_warp(near, far), anneal, compute_loss_sums)

    @training_callback(priority=50)
    def training_iteration(self, iteration: int, dataset: BaseDataset) -> None:
        """Performs a training step."""
        self.model.train()
        self.loss.train()
        camera = dataset.default_camera
        loss_sums = native.train_step(
            self, iteration, self.model.ray_warp(camera.near_plane, camera.far_plane),
            self.lr_policy(iteration), self.WANDB.ACTIVATE,
        )
        if self.WANDB.ACTIVATE:
            self.loss(loss_sums, self.optimizer.regularization())
