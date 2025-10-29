import os
os.environ['HYDRA_FULL_ERROR'] = '1'

import lightning.pytorch as pl
import torch
import pandas as pd
import hydra
from omegaconf import DictConfig, OmegaConf
from earthquake.data.datamodule import DataModule
from earthquake.models.damage_model import DamageModel
import sklearn.metrics as metrics

CHECKPOINTS_DIR = "/nfs/home/riotino/esa-earthquake-challenge/src/earthquake/checkpoints"
SUBMISSION_DIR = "/nfs/home/riotino/esa-earthquake-challenge/src/earthquake/submission_output"

torch.set_float32_matmul_precision('medium')

@hydra.main(version_base=None, config_path="../conf")
def main(cfg: DictConfig):       
    test_gt_csv = "/nfs/home/riotino/esa-earthquake-challenge/data/training_datasets/bmk_dataset/test.csv"
    ood_gt_csv = "/nfs/home/riotino/esa-earthquake-challenge/data/training_datasets/bmk_dataset/ood.csv"
    
    test_df = pd.read_csv(test_gt_csv)
    ood_df = pd.read_csv(ood_gt_csv)

    checkpoint_path = None
    for file in os.listdir(CHECKPOINTS_DIR):
        if file.startswith(str(cfg.checkpoint_model)) and file.endswith(".ckpt"):
            checkpoint_path = os.path.join(CHECKPOINTS_DIR, file)
    if checkpoint_path is None:
        raise ValueError(f"Checkpoint {cfg.checkpoint_model} not found in {CHECKPOINTS_DIR}")
    output_dir = os.path.join(SUBMISSION_DIR, str(cfg.checkpoint_model))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    print(cfg)

    for benchmark, df in [("test", test_df), ("ood", ood_df)]:
        dm = DataModule(config=cfg, benchmark=benchmark)
        model = DamageModel.load_from_checkpoint(checkpoint_path=checkpoint_path, config=cfg, strict=True)
        trainer = pl.Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
        )
        trainer.test(model, datamodule=dm)
        pred_df = model.test_df.copy()
        pred_df = pred_df.rename(columns={"id": "building_id"})

        # compute precision, recall, f1-score using df as GT and pred_df as predictions
        merged_df = df.merge(pred_df[['building_id', 'label']], on='building_id', suffixes=('_gt', '_pred'))
        precision = metrics.precision_score(merged_df['label_gt'], merged_df['label_pred'])
        recall = metrics.recall_score(merged_df['label_gt'], merged_df['label_pred'])
        f1_score = metrics.f1_score(merged_df['label_gt'], merged_df['label_pred'])
        print(f"Benchmark: {benchmark}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-score: {f1_score:.4f}")
        # save f1-score to a text file
        with open(os.path.join(output_dir, f"metrics_{benchmark}.txt"), "w") as f:
            f.write(OmegaConf.to_yaml(cfg))
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall: {recall:.4f}\n")
            f.write(f"F1-score: {f1_score:.4f}\n")
        pred_df.to_csv(os.path.join(output_dir, f"submission_{benchmark}.csv"), index=False)
if __name__ == "__main__":
    pl.seed_everything(seed=42, workers=True)    
    main()
    