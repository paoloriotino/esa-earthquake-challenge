from torch.utils.data import Dataset
import rasterio
import numpy as np
import pandas as pd
import os
import torch
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
import cv2

class ESADataset(Dataset):
    def __init__(self, config, stage, csv_file, dataset_dir, sample_no_aug=False, benchmark=None):
        self.config = config
        self.stage = stage
        self.sample_no_aug = sample_no_aug
        self.benchmark = benchmark
        
        self.df = pd.read_csv(csv_file)
        self.df['building_id'] = self.df['building_id'].astype(str)
        self.npy = config.npy
        self.dataset_dir = dataset_dir + "/tif" if not self.npy else dataset_dir + "/npy"   

        self.pre_color = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.GaussianBlur(blur_limit=(3,5), p=0.2),
        ]) # type: ignore

        self.post_color = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
            A.RandomGamma(gamma_limit=(75, 125), p=0.5),
            A.GaussianBlur(blur_limit=(3,5), p=0.25),
            A.RandomShadow(num_shadows_limit=(1, 2), shadow_dimension=4, p=0.15),
            A.RandomFog(fog_coef_range=(0.02, 0.06), p=0.1),
        ]) # type: ignore

        self.train_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(
                scale=(0.95, 1.05),
                translate_percent=(0.0, 0.05),
                rotate=(-3, 3),
                shear=(0, 0),
                interpolation=cv2.INTER_AREA,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=int(cv2.BORDER_REFLECT_101),
                fit_output=False,
                p=0.9,
            ),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(0.08, 0.20), 
                hole_width_range=(0.08, 0.20), 
                fill=0, fill_mask=255,
                p=0.20,
            )
        ], additional_targets={"post_image": "image", "mask": "mask"}) # type: ignore
        
        self.pre_only_misreg = A.Affine(
            scale=(0.995, 1.005),
            translate_px={"x": (-4, 4), "y": (-4, 4)},
            rotate=(-2, 2),
            shear=(0, 0),
            fit_output=False,
            fill=0.0, fill_mask=255,
            interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
            border_mode=int(cv2.BORDER_REFLECT_101),
            p=0.85,
        )
        
        def _pclip(x, lo=1, hi=99):
            lo_v = np.percentile(x, lo, axis=(0,1), keepdims=True)
            hi_v = np.percentile(x, hi, axis=(0,1), keepdims=True)
            return np.clip(x, lo_v, hi_v)
        
        self.preclip = A.Compose([
            A.Lambda(image=lambda x, **k: _pclip(x, 1, 99)),
        ], additional_targets={"post_image":"image"})

        self.normalization = A.Compose([
            A.Normalize(mean=config.train_mean, std=config.train_std, max_pixel_value=config.max_pixel_value),
        ], additional_targets={
            "post_image": "image"
        })

        self.to_tensor = A.Compose([
            A.Resize(config.img_size, config.img_size, interpolation=cv2.INTER_AREA, mask_interpolation=cv2.INTER_NEAREST),
            ToTensorV2()
        ], additional_targets={
            "post_image": "image",
            "mask": "mask"
        })

    def __len__(self):
        return len(self.df)

    def _get_patches_masks(self, b_id):
        # --- load (C,H,W) e mask (H,W) ---
        pre_patch_path = os.path.join(self.dataset_dir, "pre",  f"{b_id}-pre.tif") if not self.npy else os.path.join(self.dataset_dir, "pre",  f"{b_id}_pre.npy")
        post_patch_path = os.path.join(self.dataset_dir, "post", f"{b_id}-post.tif") if not self.npy else os.path.join(self.dataset_dir, "post", f"{b_id}_post.npy")
        mask_path = os.path.join(self.dataset_dir, "masks", f"{b_id}_mask.tif") if not self.npy else os.path.join(self.dataset_dir, "masks", f"{b_id}_mask.npy")
        pre_zero = False

        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"{mask_path} Mask file not found")
        if self.npy:
            mask = np.load(mask_path).astype(np.uint8)
        else:
            with rasterio.open(mask_path) as src:
                mask = src.read(1).astype(np.uint8)
        H, W = mask.shape
        C = 3

        if os.path.exists(pre_patch_path):
            if self.npy:
                pre_patch = np.load(pre_patch_path).astype(np.float32) # (H, W, C)
            else:
                with rasterio.open(pre_patch_path) as src:
                    pre_patch = src.read().astype(np.float32) # (C, H, W)
                    pre_patch  = np.transpose(pre_patch, (1, 2, 0)) # (H, W, C)
        else:
            pre_patch = np.zeros((H, W, C), dtype=np.float32)
            pre_zero = True

        if os.path.exists(post_patch_path):
            if self.npy:
                post_patch = np.load(post_patch_path).astype(np.float32) # (H, W, C)
            else:
                with rasterio.open(post_patch_path) as src:
                    post_patch = src.read().astype(np.float32) # (C, H, W)
                    post_patch  = np.transpose(post_patch, (1, 2, 0)) # (H, W, C)
        else:
            # post_patch = np.zeros((256, 256, 3), dtype=np.float32)
            raise FileNotFoundError(f"{post_patch_path} Post-event file not found")

        if self.stage == 'train' and not self.sample_no_aug:
            # out_color = self.train_color(image=pre_patch, post_image=post_patch)
            if pre_zero:
                pre_color = pre_patch
            else:
                pre_color = self.pre_color(image=pre_patch)["image"]
            post_color = self.post_color(image=post_patch)["image"]
            out_transform = self.train_transform(image=pre_color, post_image=post_color, mask=mask)
            if pre_zero:
                pre_misreg = {'image': pre_patch}
            else:
                pre_misreg = self.pre_only_misreg(image=out_transform["image"])
                
            clipped = self.preclip(image=pre_misreg["image"], post_image=out_transform["post_image"])
            out_norm = self.normalization(image=clipped["image"], post_image=clipped["post_image"])
            out = self.to_tensor(image=out_norm["image"], post_image=out_norm["post_image"], mask=out_transform["mask"])
        else:
            clipped = self.preclip(image=pre_patch, post_image=post_patch)
            out_norm = self.normalization(image=clipped["image"], post_image=clipped["post_image"])
            out = self.to_tensor(image=out_norm["image"], post_image=out_norm["post_image"], mask=mask)

        mask_t = out["mask"] if isinstance(out["mask"], torch.Tensor) else torch.from_numpy(out["mask"])
        return out['image'], out['post_image'], mask_t

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        b_id = row['building_id']
        pre_image, post_image, mask = self._get_patches_masks(b_id)

        valid = (mask != 255)
        has_damage = ((mask == 1) & valid).any()
        building_y = 1 if bool(has_damage) else 0
        
        if self.stage == 'train' or self.stage == 'val':
            return pre_image, post_image, mask, torch.tensor(building_y)
        elif self.stage == 'test':
            id_str = b_id.split("-")[-1] if self.benchmark is None else b_id
            return pre_image, post_image, mask, id_str
