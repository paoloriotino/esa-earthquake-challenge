import os
os.environ['HYDRA_FULL_ERROR'] = '1'

import lightning.pytorch as pl
import torch
import geopandas as gpd
import hydra
from omegaconf import DictConfig, OmegaConf
from earthquake.data.datamodule import DataModule
from earthquake.models.damage_model import DamageModel
import numpy as np
import matplotlib.pyplot as plt

CHECKPOINTS_DIR = "/nfs/home/riotino/esa-earthquake-challenge/src/earthquake/checkpoints"
SUBMISSION_DIR = "/nfs/home/riotino/esa-earthquake-challenge/src/earthquake/submission_output"
ANNOTATIONS_DIR = "/nfs/home/riotino/esa-earthquake-challenge/data/esa-earthquake-challenge/_mine/_Annotations"

@hydra.main(version_base=None, config_path="../conf", config_name="test_config")
def main(cfg: DictConfig):    
    city_id = cfg.city_id
    
    if city_id == 0:
        test_gpkg = f"{ANNOTATIONS_DIR}/Call_919_Turkey/adiyaman_testing.gpkg"
    elif city_id == 1:
        test_gpkg = f"{ANNOTATIONS_DIR}/Call_919_Turkey/antakya_east_testing.gpkg"
    elif city_id == 3:
        test_gpkg = f"{ANNOTATIONS_DIR}/Call_919_Turkey/marash_testing.gpkg"
    elif city_id == 9:
        test_gpkg = f"{ANNOTATIONS_DIR}/Call_1075_China/china_testing.gpkg"
    elif city_id == 98:
        test_gpkg = f"{ANNOTATIONS_DIR}/Call_919_Turkey/antakya_west_testing.gpkg"
    elif city_id == 99:
        test_gpkg = f"{ANNOTATIONS_DIR}/Call_1095_Myanmar/mandalay_testing.gpkg"
    else:
        raise ValueError(f"Unknown city_id: {city_id}")

    checkpoint_path = None
    for file in os.listdir(CHECKPOINTS_DIR):
        if file.startswith(str(cfg.checkpoint_model)) and file.endswith(".ckpt"):
            checkpoint_path = os.path.join(CHECKPOINTS_DIR, file)
    if checkpoint_path is None:
        raise ValueError(f"Checkpoint {cfg.checkpoint_model} not found in {CHECKPOINTS_DIR}")
    output_dir = os.path.join(SUBMISSION_DIR, str(cfg.checkpoint_model))

    file_name = test_gpkg.split("/")[-1].replace(".gpkg","")
    print(f'PROCESSING: {city_id}')
    print(cfg)

    dm = DataModule(config=cfg.dataloader, test_city_id=city_id)

    model = DamageModel.load_from_checkpoint(checkpoint_path=checkpoint_path, config=cfg.model, strict=True)

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
    )

    trainer.test(model, datamodule=dm)
    
    pred_df = model.test_df.copy()
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    gdf = gpd.read_file(test_gpkg)
    gdf = gdf.copy()
    fid_col = [c for c in gdf.columns if c.startswith("fid")][0]
    
    pred_df.rename(columns={"id": fid_col}, inplace=True)
    
    # plot pred_df[probs]
    plt.figure(figsize=(10, 5))
    plt.hist(pred_df["prob"], bins=50, alpha=0.7)
    plt.title("Distribution of Predicted Probabilities")
    plt.xlabel("Probability")
    plt.ylabel("Frequency")
    plt.grid()
    plt.savefig(os.path.join(output_dir, f"{file_name}_probabilities.png"))
    plt.close()

    pred_df.to_csv(os.path.join(output_dir, f"{file_name}.csv"), index=False)

    pred_df[fid_col] = pred_df[fid_col].apply(lambda x: x[0] if isinstance(x,(list,tuple,np.ndarray)) else x)
    pred_df[fid_col] = pred_df[fid_col].astype(gdf[fid_col].dtype)

    gdf["damaged"] = gdf[fid_col].map(pred_df.set_index(fid_col)["label"])
    gdf['damaged'] = gdf['damaged'].fillna(0)

    out_path = os.path.join(output_dir, f"{file_name}.gpkg")
    gdf.to_file(out_path, driver="GPKG")
    print(f"Saved predictions to: {out_path}")
        
    # save a model config yaml file in output dir
    config_path = os.path.join(output_dir, f"config.yaml")
    with open(config_path, "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

if __name__ == "__main__":
    main()