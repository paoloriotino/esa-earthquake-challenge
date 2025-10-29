import lightning.pytorch as pl
from lightning.pytorch import Trainer
from lightning.pytorch.tuner.tuning import Tuner
from earthquake.models.damage_model import DamageModel
from earthquake.data.datamodule import DataModule
from omegaconf import DictConfig, OmegaConf
from rich import print as richprint
import glob, os, hydra

os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
os.environ['HYDRA_FULL_ERROR'] = '1'

def lr_find(cfg, trainer, model, datamodule):
    tuner = Tuner(trainer=trainer)
    lr_finder = tuner.lr_find(
        model,
        datamodule=datamodule,
        min_lr=cfg.lr_find.min_lr,
        max_lr=cfg.lr_find.max_lr,
        mode='exponential',
        early_stop_threshold=None,
        num_training=cfg.lr_find.num_training,
        )
    fig = lr_finder.plot(suggest=True) # type: ignore
    fig.savefig(f'src/out/LRF_out/{cfg.model.backbone}-lr_finder.png') # type: ignore
    new_lr = lr_finder.suggestion() # type: ignore
    print(f"LR suggerito: {new_lr:.4e}")

@hydra.main(version_base=None, config_path="../../conf", config_name="main_config")
def main(cfg: DictConfig):

    if "model_config" in cfg:
        model_cfg_path = cfg.model_config
        if not os.path.exists(model_cfg_path):
            raise FileNotFoundError(f"Model config not found: {model_cfg_path}")
        model_cfg = OmegaConf.load(model_cfg_path)
        cfg = OmegaConf.merge(cfg, model_cfg)  # type: ignore
    else:
        raise KeyError("model_config key not found in dirs config")

    pl.seed_everything(seed=42, workers=True)
    richprint(cfg)

    datamodule = DataModule(cfg.dataloader, lr_finding=True)
    model = DamageModel(cfg.model, lr_finding=True)

    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=cfg.model.max_epochs,
        limit_train_batches=1.0,   
        num_sanity_val_steps=0,
        limit_val_batches=0,    
        log_every_n_steps=50,
        enable_checkpointing=False,
        enable_progress_bar=True,
        detect_anomaly=False,
        accumulate_grad_batches=cfg.dataloader.accumulate_grad_batches,
    )
    
    lr_find(cfg, trainer, model, datamodule)
    
    for f in glob.glob(".lr_find_*"): os.remove(f)

if __name__ == "__main__":
    main()
