import os
from contextlib import ExitStack
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from tqdm import tqdm
import pywt

from .generate_train_dataset import (
    polygon_fully_inside_raster,
    parse_list_field,
    find_rgbp_bands,
    open_aligned_stack,
    read_window,
    read_mask_window,
    square_window_around_bbox,
    check_zero_pixels,
    INPUT_DIR,
    CONTEXT_PAD,
    SAVE_NPY,
)

OUTPUT_DIR = "data/test_datasets/p1_new-pan-3c-test_dataset"
IMAGE_PATH_CSV = "src/earthquake/image_path.csv"
PAN_SHARPENING = True

def pansharpen_wavelet_swt(rgb_uint, pan_uint, wavelet="db2", levels=2, gain=1.0):
    """
    Pan-sharpening con Stationary Wavelet Transform (SWT).
    """
    if rgb_uint is None or pan_uint is None:
        return rgb_uint

    in_dtype = rgb_uint.dtype
    maxv = np.iinfo(in_dtype).max if np.issubdtype(in_dtype, np.integer) else 1.0
    rgb = rgb_uint.astype(np.float32) / float(maxv)
    pan = pan_uint.astype(np.float32) / float(maxv)

    H, W = pan.shape[:2]
    L = int(levels)

    mul = 1 << L
    pad_h = (mul - (H % mul)) % mul
    pad_w = (mul - (W % mul)) % mul

    if pad_h > 0 or pad_w > 0:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        pan = np.pad(pan, ((0, pad_h), (0, pad_w)), mode="reflect")

    Hp, Wp = pan.shape[:2]

    pan_coeffs = pywt.swt2(pan, wavelet=wavelet, level=L)

    out = np.zeros_like(rgb, dtype=np.float32)
    for c in range(3):
        coeffs_rgb = pywt.swt2(rgb[..., c], wavelet=wavelet, level=L)
        fused = []
        for lvl, (a_rgb, (h_rgb, v_rgb, d_rgb)) in enumerate(coeffs_rgb):
            _, (h_pan, v_pan, d_pan) = pan_coeffs[lvl]
            fused.append((
                a_rgb,
                (
                    h_rgb + gain * h_pan,
                    v_rgb + gain * v_pan,
                    d_rgb + gain * d_pan
                )
            ))
        out[..., c] = pywt.iswt2(fused, wavelet)

    out = out[:H, :W, :]

    out = np.clip(out, 0, 1)
    return (out * float(maxv) + 0.5).astype(in_dtype)

def process_city(row, ann_path, city, city_id):
    
    gdf = gpd.read_file(ann_path).reset_index(drop=True)
    if gdf.crs is None:
        raise ValueError(f"[{city}] Annotations CRS is missing.")
    
    col_name = None
    for col in gdf.columns:
        if col.lower().startswith("fid"):
            col_name = col
            break

    for sub in ["tif/pre","tif/post","tif/masks","npy/pre","npy/post","npy/masks"]:
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)
        
    per_city_csv = os.path.join(OUTPUT_DIR, f"{city_id}-{city}.csv")
    if not os.path.exists(per_city_csv):
        with open(per_city_csv, "w") as f:
            f.write("city_id,city,building_id\n")
    
    saved = 0
    panned = 0
    skipped = 0
    pre_img_counter = {}
    post_img_counter = {}

    for _, feat in tqdm(gdf.iterrows(), total=len(gdf), desc=f"[{city}]"):
        geom_native = feat.geometry
        if col_name is None:
            raise ValueError(f"[{city}] FID column not found in GeoDataFrame.")
        else:
            fid = feat[col_name]
        if geom_native is None or geom_native.is_empty:
            skipped += 1
            continue

        post_bundle = None
        for post_cand in row["image_path_post_list"]:
            post_folder = os.path.join(INPUT_DIR, post_cand)
            post_red, post_green, post_blue, post_pan = find_rgbp_bands(post_folder)
            if not all([post_red, post_green, post_blue]) or not all(os.path.exists(p) for p in (post_red, post_green, post_blue)): # type: ignore
                continue

            with rasterio.open(post_red) as ref_ds:
                geom_ref = gpd.GeoSeries([geom_native], crs=gdf.crs).to_crs(ref_ds.crs).iloc[0]
                if not polygon_fully_inside_raster(ref_ds, geom_ref):
                    continue
                
                window, win_transform = square_window_around_bbox(ref_ds, geom_ref, CONTEXT_PAD)
                with ExitStack() as stack:
                    post_r_vrt = open_aligned_stack(stack, post_red,   ref_ds) # type: ignore
                    post_g_vrt = open_aligned_stack(stack, post_green, ref_ds) # type: ignore
                    post_b_vrt = open_aligned_stack(stack, post_blue,  ref_ds) # type: ignore

                    post_r = read_window(post_r_vrt, window, 1)
                    post_g = read_window(post_g_vrt, window, 1)
                    post_b = read_window(post_b_vrt, window, 1)
                    post_rgb = np.stack([post_r, post_g, post_b], axis=-1)
                    
                    if check_zero_pixels(post_rgb):
                        continue
                    
                    post_bundle = {
                        "post_choice": post_cand,
                        "post_rgb": post_rgb,
                        "post_pan": post_pan,
                        "ref_meta": ref_ds.meta.copy(),
                        "ref_crs": ref_ds.crs,
                        "window": window,
                        "win_transform": win_transform,
                        "geom_ref": geom_ref,
                    }
                    break    
        if not post_bundle:
            skipped += 1
            continue 

        pre_found = None
        with rasterio.open(os.path.join(INPUT_DIR, post_bundle["post_choice"], "r-red.tif")) as ref_grid:
            for pre_cand in row["image_path_pre_list"]:
                pre_folder = os.path.join(INPUT_DIR, pre_cand)
                pre_red, pre_green, pre_blue, pre_pan = find_rgbp_bands(pre_folder)
                if not all([pre_red, pre_green, pre_blue]) or not all(os.path.exists(p) for p in (pre_red, pre_green, pre_blue)): # type: ignore
                    continue

                with ExitStack() as stack:
                    pre_r_vrt = open_aligned_stack(stack, pre_red,   ref_grid) # type: ignore
                    pre_g_vrt = open_aligned_stack(stack, pre_green, ref_grid) # type: ignore
                    pre_b_vrt = open_aligned_stack(stack, pre_blue,  ref_grid) # type: ignore

                    pre_r = read_window(pre_r_vrt, post_bundle["window"], 1)
                    pre_g = read_window(pre_g_vrt, post_bundle["window"], 1)
                    pre_b = read_window(pre_b_vrt, post_bundle["window"], 1)

                    candidate_pre = np.stack([pre_r, pre_g, pre_b], axis=-1)
                    if check_zero_pixels(candidate_pre):
                        continue

                    pre_found = {
                        "pre_choice": pre_cand,
                        "pre_rgb": candidate_pre,
                        "pre_pan": pre_pan
                    }
                    break
                
            if pre_found is None:
                skipped += 1
                continue
        
        mask = rasterize(
            [(post_bundle["geom_ref"], 0)],
            out_shape=(int(post_bundle["window"].height), int(post_bundle["window"].width)),
            fill=255,
            transform=post_bundle["win_transform"],
            dtype="uint8",
            all_touched=True,
        )

        post_rgb = post_bundle["post_rgb"]
        with rasterio.open(os.path.join(INPUT_DIR, post_bundle["post_choice"], "r-red.tif")) as ref_ds, ExitStack() as stack:
            if PAN_SHARPENING and post_bundle["post_pan"] and os.path.exists(post_bundle["post_pan"]):
                post_pan_vrt = open_aligned_stack(stack, post_bundle["post_pan"], ref_ds)
                post_pan_win = read_window(post_pan_vrt, post_bundle["window"], 1)
                post_rgb = pansharpen_wavelet_swt(post_rgb, post_pan_win, wavelet="db2", levels=2, gain=1)

            pre_rgb = None
            if pre_found is not None:
                pre_rgb = pre_found["pre_rgb"]
                pre_pan = pre_found["pre_pan"]
                if PAN_SHARPENING and pre_pan and os.path.exists(pre_pan):
                    pre_pan_vrt = open_aligned_stack(stack, pre_pan, ref_ds)
                    pre_pan_win = read_window(pre_pan_vrt, post_bundle["window"], 1)
                    pre_rgb = pansharpen_wavelet_swt(pre_rgb, pre_pan_win, wavelet="db2", levels=2, gain=1)
                    panned += 1
        
        base_id = f"{city_id}-{fid}"
        pre_fn   = os.path.join(OUTPUT_DIR, f"tif/pre/{base_id}_pre.tif")
        post_fn  = os.path.join(OUTPUT_DIR, f"tif/post/{base_id}_post.tif")
        mask_fn  = os.path.join(OUTPUT_DIR, f"tif/masks/{base_id}_mask.tif")
        pre_npy  = os.path.join(OUTPUT_DIR, f"npy/pre/{base_id}_pre.npy")
        post_npy = os.path.join(OUTPUT_DIR, f"npy/post/{base_id}_post.npy")
        mask_npy = os.path.join(OUTPUT_DIR, f"npy/masks/{base_id}_mask.npy")

        base_meta = post_bundle["ref_meta"].copy()
        base_meta.update({
            "driver": "GTiff",
            "height": int(post_bundle["window"].height),
            "width":  int(post_bundle["window"].width),
            "transform": post_bundle["win_transform"],
        })

        with rasterio.open(post_fn, "w", **{**base_meta, "count":3, "dtype": str(post_rgb.dtype)}) as dst:
            for b in range(3): dst.write(post_rgb[:,:,b], b+1)
        if SAVE_NPY:
            np.save(post_npy, post_rgb)
        
        if pre_found is not None:
            with rasterio.open(pre_fn, "w", **{**base_meta, "count":3, "dtype": str(pre_rgb.dtype)}) as dst:  # type: ignore
                for b in range(3): dst.write(pre_rgb[:,:,b], b+1)  # type: ignore
            if SAVE_NPY:
                np.save(pre_npy, pre_rgb)  # type: ignore            

        with rasterio.open(mask_fn, "w", **{**base_meta, "count":1, "dtype":"uint8"}) as dst:
            dst.write(mask, 1)
        if SAVE_NPY:
            np.save(mask_npy, mask)

        with open(per_city_csv, "a") as f:
            f.write(f"{city_id},{city},{base_id}\n")
            
        post_img_counter[post_bundle["post_choice"]] = post_img_counter.get(post_bundle["post_choice"], 0) + 1
        pre_img_counter[pre_found["pre_choice"]] = pre_img_counter.get(pre_found["pre_choice"], 0) + 1

        saved += 1

    tqdm.write(f"[{city}] Finished. Saved {saved} patches (PRE+POST required), skipped {skipped} buildings.")
    tqdm.write(f"[{city}] PRE image usage counts: {pre_img_counter}")
    tqdm.write(f"[{city}] POST image usage counts: {post_img_counter}")
    tqdm.write(f"[{city}] Total panned images: {panned}")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    paths_df = pd.read_csv(IMAGE_PATH_CSV)
    paths_df["image_path_pre_list"]  = paths_df["image_path_pre_list"].apply(parse_list_field)
    paths_df["image_path_post_list"] = paths_df["image_path_post_list"].apply(parse_list_field)

    req_cols = {"city_id","city","image_path_pre_list","image_path_post_list","annotations_testing_path"}
    missing = req_cols - set(paths_df.columns)
    if missing:
        raise ValueError(f"Missing columns in {IMAGE_PATH_CSV}: {missing}")
    
    
    for sub in ["tif/pre","tif/post","tif/masks","npy/pre","npy/post","npy/masks"]:
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)
        
    for _, row in paths_df.iterrows():
        city = str(row["city"])
        city_id = int(row["city_id"])
        print(f"PROCESSING {city}...")
        if city_id == 0 or city_id == 1:
            continue
        
        ann_path_rel = row["annotations_testing_path"]
        if not isinstance(ann_path_rel, str) or not ann_path_rel:
            continue
        ann_path = os.path.join(INPUT_DIR, ann_path_rel)
        if not os.path.exists(ann_path):
            raise ValueError(f"[{city}] Testing annotations not found: {ann_path}")
        process_city(row, ann_path, city, city_id)
        
if __name__ == "__main__":
    main()
    
