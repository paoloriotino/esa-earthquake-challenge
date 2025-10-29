import os
from contextlib import ExitStack

import numpy as np
import pandas as pd
import geopandas as gpd

import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from sklearn.model_selection import train_test_split
import pywt
from tqdm import tqdm

from shapely.geometry import box

OUTPUT_DIR = "data/training_datasets/pan-3c-train_dataset"
INPUT_DIR = "data/esa-earthquake-challenge/_mine"
CONTEXT_PAD = 20
MIN_VALID = 0.05
MAX_ZERO_FRAC = 0.01
SAVE_NPY = True
PAN_SHARPENING = True
VAL_RATIO = 0.20
RANDOM_STATE = 42

IMAGE_PATH_CSV = "src/earthquake/p1_paths.csv"

# ========== HELPERS ==========

def polygon_fully_inside_raster(ref_ds, geom_ref, eps=1e-6) -> bool:
    l, b, r, t = ref_ds.bounds  # left, bottom, right, top
    raster_poly = box(l + eps, b + eps, r - eps, t - eps)
    
    if not geom_ref.is_valid:
        geom_ref = geom_ref.buffer(0)
    return geom_ref.within(raster_poly)

def parse_list_field(field):
    if isinstance(field, list):
        return field
    if pd.isna(field):
        return []
    s = str(field).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]

def find_rgbp_bands(folder):
    if folder is None or not os.path.isdir(folder):
        return None, None, None, None

    red   = os.path.join(folder, "r-red.tif")
    green = os.path.join(folder, "r-green.tif")
    blue  = os.path.join(folder, "r-blue.tif")
    pan = os.path.join(folder, "r-pan.tif")
    return red, green, blue, pan

def open_aligned_stack(stack: ExitStack, src_path: str, ref_ds: rasterio.DatasetReader) -> WarpedVRT:
    base = stack.enter_context(rasterio.open(src_path))
    vrt  = stack.enter_context(WarpedVRT(
        base,
        crs=ref_ds.crs,
        transform=ref_ds.transform,
        width=ref_ds.width,
        height=ref_ds.height,
        resampling=Resampling.bilinear
    ))
    return vrt

def read_window(ds, window: Window, band_index: int = 1, fill: int = 0):
    w = int(window.width);  h = int(window.height)
    x0 = int(window.col_off); y0 = int(window.row_off)
    W, H = ds.width, ds.height

    xi0 = max(0, x0); yi0 = max(0, y0)
    xi1 = min(W, x0 + w); yi1 = min(H, y0 + h)

    out_dtype = ds.dtypes[band_index - 1] if hasattr(ds, "dtypes") else "float32"
    out = np.full((h, w), fill, dtype=out_dtype)

    if (xi1 > xi0) and (yi1 > yi0):
        sub = Window(xi0, yi0, xi1 - xi0, yi1 - yi0) # type: ignore
        arr = ds.read(band_index, window=sub)
        oy = yi0 - y0
        ox = xi0 - x0
        out[oy:oy+arr.shape[0], ox:ox+arr.shape[1]] = arr

    return out

def read_mask_window(ds, window: Window):
    w = int(window.width);  h = int(window.height)
    x0 = int(window.col_off); y0 = int(window.row_off)
    W, H = ds.width, ds.height
    xi0 = max(0, x0); yi0 = max(0, y0)
    xi1 = min(W, x0 + w); yi1 = min(H, y0 + h)

    out = np.zeros((h, w), dtype=np.uint8)
    if (xi1 > xi0) and (yi1 > yi0):
        sub = Window(xi0, yi0, xi1 - xi0, yi1 - yi0)  # type: ignore
        m = ds.read_masks(1, window=sub)
        oy = yi0 - y0; ox = xi0 - x0
        out[oy:oy+m.shape[0], ox:ox+m.shape[1]] = m
    return out

def square_window_around_bbox(ref_ds, geom_ref, pad_px: int):
    minx, miny, maxx, maxy = geom_ref.bounds
    r0, c0 = ref_ds.index(minx, maxy)
    r1, c1 = ref_ds.index(maxx, miny)

    top    = min(r0, r1)
    left   = min(c0, c1)
    height = abs(r1 - r0)
    width  = abs(c1 - c0)

    side = max(height, width) + 2*pad_px   
    cy = (r0 + r1) // 2
    cx = (c0 + c1) // 2
    top  = int(cy - side//2)
    left = int(cx - side//2)
    side = int(side)

    top  = max(0, min(top,  ref_ds.height - side))
    left = max(0, min(left, ref_ds.width  - side))

    window = Window(left, top, side, side)  # type: ignore
    win_transform = rasterio.windows.transform(window, ref_ds.transform) # type: ignore
    return window, win_transform

def check_zero_pixels(arr, min_zero_frac=MAX_ZERO_FRAC):
    if arr.ndim == 3:
        zero_mask = np.all(arr == 0, axis=-1)
    else:
        zero_mask = (arr == 0)
    frac_zero = zero_mask.mean()
    return frac_zero > min_zero_frac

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

    mul = 1 << L  # = 2^L
    pad_h = (mul - (H % mul)) % mul
    pad_w = (mul - (W % mul)) % mul

    if pad_h > 0 or pad_w > 0:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        pan = np.pad(pan, ((0, pad_h), (0, pad_w)), mode="reflect")

    Hp, Wp = pan.shape[:2]

    # SWT su PAN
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

def process_city(row: pd.Series):
    city_id = int(row['city_id'])
    city    = row['city']

    ann_path = os.path.join(INPUT_DIR, row['annotations_training_path'])
    if not ann_path or not os.path.exists(ann_path):
        print(f"[{city}] Annotations not found -> skip")
        return pd.DataFrame()
    annotation_gdf = gpd.read_file(ann_path).reset_index(drop=True)

    col_name = None
    for col in annotation_gdf.columns:
        if col.lower().startswith("fid"):
            col_name = col
            break
    
    rows = []
    for pos, feat in annotation_gdf.iterrows(): 
        geom = feat.geometry
        if geom is None or geom.is_empty:
            continue
        if col_name is not None:
            fid_attr = feat[col_name]
        else:
            fid_attr = None
        label = int(feat.get('damaged', 0))

        rows.append({
            "area": row.get("area"),
            "city_id": city_id,
            "city": city,
            "building_id": f"{city_id}-{fid_attr}" if fid_attr is not None else f"{city_id}-{pos}",
            "fid_attr": int(fid_attr) if fid_attr is not None else None,
            "feat_idx": int(pos),  # type: ignore
            "label": label,
        })
    df = pd.DataFrame(rows)
    
    if not rows:
        return pd.DataFrame()
    train_idx, val_idx = train_test_split(
        np.arange(len(df)),
        test_size=VAL_RATIO,
        stratify=df['label'],
        random_state=RANDOM_STATE
    )
    df.loc[train_idx, 'split'] = 'train'
    df.loc[val_idx,   'split'] = 'val'

    os.makedirs(os.path.join(OUTPUT_DIR, "tif", "pre"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "tif", "post"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "tif", "masks"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "npy", "pre"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "npy", "post"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "npy", "masks"), exist_ok=True)

    # CROP
    saved_rows = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc=f"[{city}] Processing buildings"):
        feat = annotation_gdf.iloc[r['feat_idx']]
        geom_native = feat.geometry
        label = int(r['label'])
        
        post_sel = None
        for post_cand in row['image_path_post_list']:
            post_bands_folder = os.path.join(INPUT_DIR, post_cand)
            post_red, post_green, post_blue, post_pan_path = find_rgbp_bands(post_bands_folder)
            if not all([post_red, post_green, post_blue]): 
                continue
            if not all(os.path.exists(p) for p in (post_red, post_green, post_blue)): # type: ignore
                continue
            
            with rasterio.open(post_red) as ref_ds:
                geom_ref = gpd.GeoSeries([geom_native], crs=annotation_gdf.crs).to_crs(ref_ds.crs).iloc[0]
                if not polygon_fully_inside_raster(ref_ds, geom_ref):
                    tqdm.write(f"[{city}] skip {city_id}-{int(r['feat_idx'])}: building not fully inside POST raster")
                    continue
                
                window, win_transform = square_window_around_bbox(ref_ds, geom_ref, CONTEXT_PAD)

                with ExitStack() as stack:
                    post_r_vrt = open_aligned_stack(stack, post_red, ref_ds) # type: ignore
                    post_g_vrt = open_aligned_stack(stack, post_green, ref_ds) # type: ignore
                    post_b_vrt = open_aligned_stack(stack, post_blue,  ref_ds) # type: ignore

                    post_r = read_window(post_r_vrt, window, 1)
                    post_g = read_window(post_g_vrt, window, 1)
                    post_b = read_window(post_b_vrt, window, 1)

                    m1 = read_mask_window(post_r_vrt, window)
                    m2 = read_mask_window(post_g_vrt, window)
                    m3 = read_mask_window(post_b_vrt, window)
                    m_post = ((m1 > 0) & (m2 > 0) & (m3 > 0))

                    if m_post.mean() < MIN_VALID:
                        continue

                    post_rgb = np.stack([post_r, post_g, post_b], axis=-1)
                    if check_zero_pixels(post_rgb):
                        continue

                    post_sel = dict(
                        post_choice=post_cand,
                        post_pan_path=post_pan_path,
                        ref_crs=ref_ds.crs,
                        ref_meta=ref_ds.meta.copy(),
                        window=window,
                        win_transform=win_transform,
                    )

            if post_sel is not None:
                break

        if post_sel is None:
            
            continue
        
        pre_rgb = None
        pre_pan_path = None
        pre_choice = None

        post_bands_folder = os.path.join(INPUT_DIR, post_sel["post_choice"])
        post_red_chosen = os.path.join(post_bands_folder, "r-red.tif")

        with rasterio.open(post_red_chosen) as ref_ds:
            for pre_cand in row['image_path_pre_list']:
                pre_bands_folder = os.path.join(INPUT_DIR, pre_cand)
                pre_red, pre_green, pre_blue, pre_pan = find_rgbp_bands(pre_bands_folder)
                if not all([pre_red, pre_green, pre_blue]):
                    continue
                if not all(os.path.exists(p) for p in (pre_red, pre_green, pre_blue)): # type: ignore
                    continue
                
                with rasterio.open(pre_red) as pre_base_ds:
                    geom_in_pre = gpd.GeoSeries([geom_native], crs=annotation_gdf.crs).to_crs(pre_base_ds.crs).iloc[0]
                    if not polygon_fully_inside_raster(pre_base_ds, geom_in_pre):
                        tqdm.write(f"[{city}] skip {city_id}-{int(r['feat_idx'])}: building not fully inside PRE raster")
                        continue

                with ExitStack() as stack:
                    pre_r_vrt = open_aligned_stack(stack, pre_red, ref_ds) # type: ignore
                    pre_g_vrt = open_aligned_stack(stack, pre_green, ref_ds) # type: ignore
                    pre_b_vrt = open_aligned_stack(stack, pre_blue,  ref_ds) # type: ignore
                    
                    pre_r = read_window(pre_r_vrt, post_sel["window"], 1)
                    pre_g = read_window(pre_g_vrt, post_sel["window"], 1)
                    pre_b = read_window(pre_b_vrt, post_sel["window"], 1)

                    m1 = read_mask_window(pre_r_vrt, post_sel["window"])
                    m2 = read_mask_window(pre_g_vrt, post_sel["window"])
                    m3 = read_mask_window(pre_b_vrt, post_sel["window"])
                    m_pre = ((m1 > 0) & (m2 > 0) & (m3 > 0))

                    if m_pre.mean() < MIN_VALID:
                        continue

                    candidate_pre = np.stack([pre_r, pre_g, pre_b], axis=-1)
                    if check_zero_pixels(candidate_pre):
                        continue

                    pre_rgb = candidate_pre
                    pre_pan_path = pre_pan
                    pre_choice = pre_cand

                if pre_rgb is not None:
                    break
        if pre_rgb is None:
            tqdm.write(f"[{city}] skip {city_id}-{int(r['feat_idx'])}: PRE not available")
            continue

        geom_ref = gpd.GeoSeries([geom_native], crs=annotation_gdf.crs).to_crs(post_sel["ref_crs"]).iloc[0]
        mask = rasterize(
            [(geom_ref, label)],
            out_shape=(int(post_sel["window"].height), int(post_sel["window"].width)),
            fill=255,
            transform=post_sel["win_transform"],
            dtype='uint8',
            all_touched=True,
        )

        post_bands_folder = os.path.join(INPUT_DIR, post_sel["post_choice"])
        post_red = os.path.join(post_bands_folder, "r-red.tif")
        post_green = os.path.join(post_bands_folder, "r-green.tif")
        post_blue = os.path.join(post_bands_folder, "r-blue.tif")
        post_pan = os.path.join(post_bands_folder, "r-pan.tif")

        with rasterio.open(post_red) as ref_ds, ExitStack() as stack:
            post_r_vrt = open_aligned_stack(stack, post_red, ref_ds)
            post_g_vrt = open_aligned_stack(stack, post_green, ref_ds)
            post_b_vrt = open_aligned_stack(stack, post_blue,  ref_ds)
            r_win = read_window(post_r_vrt, post_sel["window"], 1)
            g_win = read_window(post_g_vrt, post_sel["window"], 1)
            b_win = read_window(post_b_vrt, post_sel["window"], 1)
            post_rgb = np.stack([r_win, g_win, b_win], axis=-1)

            if PAN_SHARPENING and os.path.exists(post_pan):
                post_pan_vrt = open_aligned_stack(stack, post_pan, ref_ds)
                pan_win = read_window(post_pan_vrt, post_sel["window"], 1)
                post_rgb = pansharpen_wavelet_swt(post_rgb, pan_win, wavelet="db2", levels=2, gain=1.0)

            pre_rgb_crop = pre_rgb
            if pre_rgb_crop is not None and PAN_SHARPENING and pre_pan_path and os.path.exists(pre_pan_path):
                pre_pan_vrt = open_aligned_stack(stack, pre_pan_path, ref_ds)
                pre_pan_win = read_window(pre_pan_vrt, post_sel["window"], 1)
                pre_rgb_crop = pansharpen_wavelet_swt(pre_rgb_crop, pre_pan_win, wavelet="db2", levels=2, gain=1.0)

        base_id = f"{r['building_id']}"
        pre_fn  = os.path.join(OUTPUT_DIR, f"tif/pre/{base_id}_pre.tif")
        post_fn = os.path.join(OUTPUT_DIR, f"tif/post/{base_id}_post.tif")
        mask_fn = os.path.join(OUTPUT_DIR, f"tif/masks/{base_id}_mask.tif")
        pre_npy_fn  = os.path.join(OUTPUT_DIR, f"npy/pre/{base_id}_pre.npy")
        post_npy_fn = os.path.join(OUTPUT_DIR, f"npy/post/{base_id}_post.npy")
        mask_npy_fn = os.path.join(OUTPUT_DIR, f"npy/masks/{base_id}_mask.npy")

        base_meta = post_sel["ref_meta"].copy()
        base_meta.update({
            'driver':'GTiff',
            'height': int(post_sel["window"].height),
            'width':  int(post_sel["window"].width),
            'transform': post_sel["win_transform"]
        })

        with rasterio.open(post_fn, 'w', **{**base_meta, 'count':3, 'dtype': str(post_rgb.dtype)}) as dst:
            for b in range(3): dst.write(post_rgb[:,:,b], b+1)
        if SAVE_NPY: np.save(post_npy_fn, post_rgb)

        if pre_rgb_crop is not None:
            with rasterio.open(pre_fn, 'w', **{**base_meta, 'count':3, 'dtype': str(pre_rgb_crop.dtype)}) as dst:
                for b in range(3): dst.write(pre_rgb_crop[:,:,b], b+1)
            if SAVE_NPY: np.save(pre_npy_fn, pre_rgb_crop)

        with rasterio.open(mask_fn, 'w', **{**base_meta, 'count': 1, 'dtype': 'uint8'}) as dst:
            dst.write(mask, 1)
        if SAVE_NPY: np.save(mask_npy_fn, mask)

        out = r.to_dict()
        out.update({"pre_choice": pre_choice, "post_choice": post_sel["post_choice"]})
        saved_rows.append(out)

    result_df = pd.DataFrame(saved_rows)
    if result_df.empty:
        print(f"[{city}] Nessun edificio salvato (forse tutte le patch erano vuote)")
        return pd.DataFrame()

    print(f"[{city}] completato — edifici: {len(result_df)}")
    return result_df

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    total_patches = 0
    paths_df = pd.read_csv(IMAGE_PATH_CSV)
    
    paths_df["image_path_pre_list"]  = paths_df["image_path_pre_list"].apply(parse_list_field)
    paths_df["image_path_post_list"] = paths_df["image_path_post_list"].apply(parse_list_field)

    req_cols = {"city_id","city","image_path_pre_list","image_path_post_list","annotations_training_path"}
    missing = req_cols - set(paths_df.columns)
    if missing:
        raise ValueError(f"Mancano colonne in {IMAGE_PATH_CSV}: {missing}")

    all_rows = []
    for _, row in paths_df.iterrows():
        city = str(row['city'])
        print(f"PROCESSING {city}...")
        part = process_city(row)
        total_patches += len(part)
        if not part.empty:
            all_rows.append(part)

    if not all_rows:
        raise FileNotFoundError("Nessun edificio elaborato. Verificare i path e le annotazioni.")

    df = pd.concat(all_rows, ignore_index=True)

    bt_path = os.path.join(OUTPUT_DIR, "all_buildings.csv")
    df[['building_id','split','label','city_id','city','area']].to_csv(bt_path, index=False)

    train_df = df[df['split']=="train"].copy()
    val_df   = df[df['split']=="val"].copy()

    train_csv = os.path.join(OUTPUT_DIR, "train.csv")
    val_csv   = os.path.join(OUTPUT_DIR, "val.csv")
    train_df[['city_id','city','building_id','label']].to_csv(train_csv, index=False)
    val_df[['city_id','city','building_id','label']].to_csv(val_csv, index=False)

    counts_train = train_df['label'].value_counts(normalize=True).sort_index()
    counts_val = val_df['label'].value_counts(normalize=True).sort_index()
    with open(os.path.join(OUTPUT_DIR, f"distributions.txt"), "a") as f:
        f.write(f"{total_patches} patches, TRAIN-VAL: {1-VAL_RATIO}-{VAL_RATIO}\n")
        print(f"{total_patches} patches, TRAIN-VAL: {1-VAL_RATIO}-{VAL_RATIO}")

        f.write(f"Train distribution:\n")
        print(f"Train distribution:")
        for cls, pct in counts_train.items():
            f.write(f"Class {cls}: {pct:.4f}\n")
            print(f"  Class {cls}: {pct:.4f}")

        f.write(f"Validation distribution:\n")
        print(f"Validation distribution:")
        for cls, pct in counts_val.items():
            f.write(f"Class {cls}: {pct:.4f}\n")
            print(f"  Class {cls}: {pct:.4f}")
if __name__ == "__main__":
    main()
