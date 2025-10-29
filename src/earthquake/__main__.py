import torch
import lightning.pytorch as pl
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
import hydra
from omegaconf import DictConfig, OmegaConf
from rich import print as richprint

from earthquake.models.damage_model import DamageModel
from earthquake.data.datamodule import DataModule

import os
os.environ['HYDRA_FULL_ERROR'] = '1'

torch.set_float32_matmul_precision('medium')

@hydra.main(version_base=None, config_path="../conf", config_name="main_config")
def main(cfg: DictConfig):

    if "model_config" in cfg:
        model_cfg_path = cfg.model_config
        if not os.path.exists(model_cfg_path):
            raise FileNotFoundError(f"Model config not found: {model_cfg_path}")
        model_cfg = OmegaConf.load(model_cfg_path)
        cfg = OmegaConf.merge(cfg, model_cfg) # type: ignore
    else:
        raise KeyError("model_config key not found in dirs config")

    version = os.environ.get('SLURM_JOB_ID', 'debug')
    
    version = "bmk-" + str(version) # Prefix to identify BMK runs

    richprint(cfg)

    datamodule = DataModule(config=cfg)
    model = DamageModel(config=cfg)
    # Checkpoints
    ckpt_f1 = ModelCheckpoint(
        monitor="val_f1",
        mode="max",
        save_top_k=1,
        dirpath=cfg.checkpoint_path,
        auto_insert_metric_name=False,
        save_weights_only=False,
        save_on_train_epoch_end=False,
        every_n_epochs=1,
        filename=f"{version}_ep-{{epoch:02d}}_loss-{{val_loss:.4f}}_f1-{{val_f1:.4f}}_thr-{{thr:.2f}}")

    # Logger
    wandb_logger = WandbLogger(
        project='esa-earthquake-challenge', 
        entity="esa-challenge", 
        log_model=True,
        name=version, 
        tags=[f"job:{version}"], 
        save_dir=cfg.checkpoint_path)
    
    wandb_logger.experiment.config["version"] = version
    wandb_logger.experiment.config["batch_size"] = cfg.dataloader.batch_size
    wandb_logger.experiment.config["num_workers"] = cfg.dataloader.num_workers
    wandb_logger.experiment.config["model"] = cfg.model.decoder
    wandb_logger.experiment.config["encoder"] = cfg.model.encoder
    wandb_logger.experiment.config["lr"] = cfg.model.dLR
    wandb_logger.experiment.config["scheduler"] = cfg.model.scheduler
    wandb_logger.experiment.config["weight_decay"] = cfg.model.weight_decay

    # Trainer
    trainer = Trainer(
        max_epochs=cfg.model.max_epochs,
        logger=wandb_logger,
        callbacks=ckpt_f1,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        # precision="16-mixed" if torch.cuda.is_available() else 32,
        log_every_n_steps= 50,
        accumulate_grad_batches=cfg.dataloader.accumulate_grad_batches,
        fast_dev_run=True if cfg.debug else False,
        num_sanity_val_steps=0 if cfg.debug else 2,
    )
    
    trainer.fit(model, datamodule=datamodule)
    
if __name__ == "__main__":
    pl.seed_everything(seed=42, workers=True)
    main()