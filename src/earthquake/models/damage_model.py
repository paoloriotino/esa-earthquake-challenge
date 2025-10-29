import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders.upernet.decoder import UPerNetDecoder
import torch.optim.lr_scheduler as lr_scheduler
import torch.optim as optim
import numpy as np

import os


class DamageModel(pl.LightningModule):
    def __init__(self, config, lr_finding=False):
        super().__init__()
        self.config = config.model
        self.lr_finding = lr_finding
        
        self.save_pred_map = self.config.save_pred_map
        if self.save_pred_map:
            self.pred_dir = self.config.pred_dir
            self._pred_saved = 0
            os.makedirs(self.pred_dir, exist_ok=True)

        self.max_epochs = self.config.max_epochs
        self.decoder_name = self.config.decoder
        self.encoder_name = self.config.encoder
        
        self.lr = 2e-04 if self.encoder_name != "resnet50" else 1e-04
        self.encoder_lr = self.lr / 10 if not self.lr_finding else self.lr
        self.optimizer = self.config.optimizer
        self.scheduler = self.config.scheduler
        self.weight_decay = self.config.weight_decay

        self.fixed_thr = self.config.fixed_thr
        self.threshold = 0.5
        self.threshold_grid = list(np.arange(0.05, 0.96, 0.01))
        self.prediction_mode = self.config.prediction_mode
        self.pixel_thr = 0.5
        self.min_area = 0.05


        self.pixel_loss_fn = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(self.config.pixel_pos_weight, dtype=torch.float32))
        self.building_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.config.building_pos_weight, dtype=torch.float32), reduction="mean")
        self.log_sigma_pix   = nn.Parameter(torch.zeros(()))
        self.log_sigma_build = nn.Parameter(torch.zeros(()))

        self.dice_loss = self.config.dice_loss
        self.dice_loss_fn = smp.losses.DiceLoss(
            mode="binary",
            from_logits=True,
            smooth=1.0,
            ignore_index=255
        )

        encoder_weights = "imagenet" if self.config.pretrained else None

        if self.decoder_name == "unet":
            self.model = smp.Unet(
                encoder_name= self.encoder_name,
                encoder_weights=encoder_weights,
                in_channels=self.config.enc_input_channels,
                classes=1,
                activation=None
            )
            self.encoder = self.model.encoder
            self.decoder = self.model.decoder
            self.head = self.model.segmentation_head

        elif self.decoder_name == "upernet":
            dec_ch = 256
            use_norm = "batchnorm"

            if self.config.forward_method != "feats_concat":
                self.encoder = smp.encoders.get_encoder(
                    name=self.encoder_name,
                    in_channels=self.config.enc_input_channels,
                    weights=encoder_weights
                )
                base_ch = list(self.encoder.out_channels)[1:] 
                self.decoder = UPerNetDecoder(
                    encoder_channels=base_ch,
                    decoder_channels=dec_ch,
                    use_norm=use_norm,
                )
                self.head = nn.Conv2d(dec_ch, 1, kernel_size=1)

            else:
                self.encoder = smp.encoders.get_encoder(
                    name=self.config.encoder,
                    in_channels=3,
                    depth=5,
                    weights=encoder_weights
                )
                base_ch = list(self.encoder.out_channels)[1:]
                if self.config.forward_method == "feats_concat":
                    enc_out_ch = [c * 2 for c in base_ch]
                else:
                    enc_out_ch = base_ch

                self.decoder = UPerNetDecoder(
                    encoder_channels=enc_out_ch,
                    decoder_channels=dec_ch,
                    use_norm=use_norm,
                )
                self.head = nn.Conv2d(dec_ch, 1, kernel_size=1)
        else:
            raise ValueError(f"Unknown decoder: {self.config.decoder}")

        if self.config.freeze_encoder:
            self._freeze_encoder(self.config.num_encLayer_to_unfreeze)

        trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        total_p   = sum(p.numel() for p in self.encoder.parameters())
        print(f"[FREEZE] Encoder trainable params: {trainable}/{total_p} ({100.0*trainable/float(total_p+1e-9):.2f}%)")

        self.save_hyperparameters()
        self.register_buffer("threshold_buf", torch.tensor(self.threshold, dtype=torch.float32))
        self._val_probs = []      
        self._val_targets = []    
        
    def on_fit_start(self):
        self.pixel_loss_fn.to(self.device)
        self.building_loss_fn.to(self.device)
        
    def on_before_optimizer_step(self, optimizer):
        with torch.no_grad():
            self.log_sigma_pix.clamp_(-5, 5)
            self.log_sigma_build.clamp_(-5, 5)

    def forward(self, pre, post):
        if self.config.decoder == "unet":
            if self.config.enc_input_channels == 6 and self.config.forward_method == "image_concat":
                x = torch.cat([pre, post], dim=1)                     
                return self.model(x)                          
            elif self.config.enc_input_channels == 3 and self.config.forward_method in {"diff", "abs_diff"}:
                f_pre  = self.model.encoder(pre)  
                f_post = self.model.encoder(post)

                if self.config.forward_method == "diff":
                    enc_out = [a - b for a, b in zip(f_pre, f_post)]
                else:
                    enc_out = [torch.abs(a - b) for a, b in zip(f_pre, f_post)]
                dec = self.model.decoder(enc_out)
            else:
                raise ValueError(f"Configurazione non valida per UNet: enc_input_channels={self.config.enc_input_channels}, forward_method={self.config.forward_method}")
        elif self.config.decoder == "upernet":
            if self.config.enc_input_channels == 6 and self.config.forward_method == "image_concat":
                x = torch.cat([pre, post], dim=1)                
                feats = self.encoder(x)[1:]                      
                dec   = self.decoder(feats)

            elif self.config.enc_input_channels == 3 and self.config.forward_method != "image_concat":
                f_pre  = self.encoder(pre)[1:]                   
                f_post = self.encoder(post)[1:]                  

                if   self.config.forward_method == "feats_concat":
                    enc_out = [torch.cat([a, b], dim=1) for a, b in zip(f_pre, f_post)]  
                elif self.config.forward_method == "diff":
                    enc_out = [a - b for a, b in zip(f_pre, f_post)]
                elif self.config.forward_method == "abs_diff":
                    enc_out = [torch.abs(a - b) for a, b in zip(f_pre, f_post)]
                else:
                    raise ValueError(f"Unknown forward method: {self.config.forward_method}")

                dec = self.decoder(enc_out)
            else:
                raise ValueError(f"Input channels must be 3 or 6, got {self.config.enc_input_channels}")
        
        logits = self.head(dec) # type: ignore
        logits = F.interpolate(logits, size=pre.shape[-2:], mode="bilinear", align_corners=False)
        return logits
        
    def _freeze_encoder(self, num_stages_to_unfreeze: int = 1):
        enc = self.encoder

        if num_stages_to_unfreeze <= 0:
            for p in enc.parameters():
                p.requires_grad = False
            print("[FREEZE] requested to unfreeze 0 stages -> encoder fully frozen.")
            trainable = sum(p.numel() for p in enc.parameters() if p.requires_grad)
            total     = sum(p.numel() for p in enc.parameters())
            print(f"[FREEZE] trainable: {trainable}/{total} ({100*trainable/(total+1e-9):.2f}%)")
            return

        stages = None
        stage_names = None
        strategy = "unknown"

        # --------- timm-style encoders (e.g., convnext, etc.) ----------
        if isinstance(getattr(enc, "model", None), torch.nn.Module):
            model = enc.model
            keys = [k for k in model._modules.keys() if k.startswith("stem") or k.startswith("stages")]
            if keys:
                stages = [model._modules[k] for k in keys]
                stage_names = keys[:]                # for pretty printing
                strategy = "timm(model.stem/stages)"

        # --------- SMP classic encoders ----------
        if stages is None and hasattr(enc, "get_stages") and callable(enc.get_stages):
            raw = list(enc.get_stages()) # type: ignore
            stages = [m for m in raw if isinstance(m, torch.nn.Module) and not isinstance(m, torch.nn.Identity)]
            stage_names = [f"stage_{i}" for i in range(len(stages))]
            strategy = "smp.get_stages()"

        if stages is None or len(stages) == 0:
            print(f"[FREEZE] encoder {type(enc)} not recognized -> freezing all.")
            for p in enc.parameters():
                p.requires_grad = False
            return

        k = max(0, min(num_stages_to_unfreeze, len(stages)))

        for p in enc.parameters():
            p.requires_grad = False

        if k > 0:
            for m in stages[-k:]:
                for p in m.parameters(): # type: ignore
                    p.requires_grad = True

        unfroze = stage_names[-k:] if k > 0 else [] # type: ignore
        print(f"[FREEZE] strategy={strategy} | unfroze last {k} stage(s): {unfroze}")

        trainable = sum(p.numel() for p in enc.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in enc.parameters())
        print(f"[FREEZE] trainable: {trainable}/{total} ({100*trainable/(total+1e-9):.2f}%)")

    # OPTIMIZERS AND SCHEDULERS
    def configure_optimizers(self):     # type: ignore
        optimizer_name = str(self.optimizer).lower()
        scheduler_name = str(self.scheduler).lower()
        param_groups = []

        def add_groups_from_module(named_params, lr):
            decay, no_decay = [], []
            for n, p in named_params:
                if not p.requires_grad:
                    continue
                if p.ndim == 1 or n.endswith("bias"):
                    no_decay.append(p)
                else:
                    decay.append(p)
            if decay:
                param_groups.append({"params": decay, "lr": lr, "weight_decay": self.weight_decay})
            if no_decay:
                param_groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
        
        if getattr(self, "model", None) is not None:
            add_groups_from_module(self.model.encoder.named_parameters(), self.encoder_lr) # type: ignore
            head_named = []
            if hasattr(self.model, "decoder"):
                head_named += list(self.model.decoder.named_parameters()) # type: ignore
            if hasattr(self.model, "segmentation_head"):
                head_named += list(self.model.segmentation_head.named_parameters()) # type: ignore
            add_groups_from_module(head_named, self.lr)
        else:
            add_groups_from_module(self.encoder.named_parameters(), self.encoder_lr)
            add_groups_from_module(
                list(self.decoder.named_parameters()) + list(self.head.named_parameters()),
                self.lr
            )
            
        # uncertainty weights (no decay)
        param_groups.append({
            "params": [self.log_sigma_pix, self.log_sigma_build],
            "lr": self.lr,
            "weight_decay": 0.0,
        })
        
        if optimizer_name == 'adamw':
            optimizer = optim.AdamW(param_groups, weight_decay=0.0)
        elif optimizer_name == 'adam':
            optimizer = optim.Adam(param_groups, weight_decay=0.0)
        else:
            raise ValueError(f'Optimizer {self.optimizer} has not been added to "configure_optimizers()"')

        if scheduler_name == "none" or self.lr_finding:
            return [optimizer]
        elif scheduler_name in {"cycliclr", "cycliclr_2"}:
            base = self.encoder_lr if scheduler_name=="cycliclr" else self.encoder_lr/10
            peak = self.lr         if scheduler_name=="cycliclr" else self.lr*100
            scheduler = lr_scheduler.CyclicLR(
                optimizer,
                base_lr=base,   
                max_lr=peak,    
                step_size_up=15 if scheduler_name=="cycliclr" else 20,
                mode="triangular" if scheduler_name=="cycliclr" else "triangular2",
                cycle_momentum=False
            )
            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
        elif scheduler_name == "onecyclelr":
            total_steps = int(self.trainer.estimated_stepping_batches)
            max_lrs = [g["lr"] for g in optimizer.param_groups]
            scheduler = lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=max_lrs,
                    div_factor=25.0,
                    final_div_factor=1e4,
                    pct_start=0.2,
                    total_steps=int(total_steps),
                    anneal_strategy="cos",
                    cycle_momentum=False,
                    three_phase=False
                    )

            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
        else:
            raise ValueError(f'Scheduler {self.scheduler} has not been correctly implemented')
    
    def _loss_function(self, logits, y, building_y=None, lambda_build=0.5, choice='mixed'):
        valid = (y != 255).float()
        target = (y == 1).float()

        pixel_loss = self.pixel_loss_fn(logits, target)
        pixel_loss = (pixel_loss * valid).sum() / valid.sum().clamp_min(1.0)
        
        if self.dice_loss:
            dice_w = 0.5
            dice_loss = self.dice_loss_fn(logits, y)
            pixel_loss = (1.0 - dice_w) * pixel_loss + dice_w * dice_loss
                
        if choice == 'pixel' or building_y is None:
            return pixel_loss

        probs = torch.sigmoid(logits)                 
        denom = valid.sum(dim=(1,2)).clamp_min(1.0)            
        if self.prediction_mode == "mean" or self.prediction_mode == "min_area":
            building_prob = (probs * valid).sum(dim=(1,2)) / denom
        elif self.prediction_mode == "any":
            p_no_damage = (1 - probs) * valid + (1 - valid)  
            p_no_damage = p_no_damage.clamp_min(1e-6)
            p_no_damage = p_no_damage.prod(dim=(1,2))        
            building_prob = 1 - p_no_damage
        else:
            raise ValueError(f"Unknown prediction mode: {self.prediction_mode}")
        
        b_logit = torch.logit(building_prob.clamp(1e-4, 1-1e-4)) 
        building_loss = self.building_loss_fn(b_logit.to(logits.device), building_y.float().to(logits.device))
        
        if choice == 'hybrid':
            inv_var_pix   = torch.exp(-2 * self.log_sigma_pix) # 1/σ^2
            inv_var_build = torch.exp(-2 * self.log_sigma_build) # 1/σ^2
            loss = 0.5 * (pixel_loss * inv_var_pix + building_loss * inv_var_build) + (self.log_sigma_pix + self.log_sigma_build)
            return loss
        elif choice == 'hybrid_fixed':
            return (1-lambda_build) * pixel_loss + lambda_build * building_loss
        elif choice == 'building':
            return building_loss
        else:
            raise ValueError(f"Unknown choice for loss function: {choice}")

    def training_step(self, batch, batch_idx):
        pre, post, mask, building_y = batch
        logits = self(pre, post).squeeze(1)      
        loss = self._loss_function(logits, mask, building_y, choice=self.config.loss)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        
        opt = self.trainer.optimizers[0]
        lrs = [g["lr"] for g in opt.param_groups]
        self.log("lr/max", max(lrs), on_step=True, on_epoch=False)
        self.log("lr/min", min(lrs), on_step=True, on_epoch=False)
        
        if self.config.loss == "hybrid":
            self.log("log_sigma_pix",   self.log_sigma_pix,   prog_bar=False, on_step=False, on_epoch=True)
            self.log("log_sigma_build", self.log_sigma_build, prog_bar=False, on_step=False, on_epoch=True)
        return {"loss": loss}
    
    def validation_step(self, batch, batch_idx):
        pre, post, mask, building_y = batch
        logits = self(pre, post).squeeze(1)
        loss = self._loss_function(logits, mask, building_y, choice=self.config.loss)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        
        probs = torch.sigmoid(logits)                
        valid = (mask != 255).float()                
        denom = valid.sum(dim=(1,2))                 
        has_valid = denom > 0

        # min_area
        pos_pix = ((probs >= self.pixel_thr).float() * valid).sum(dim=(1,2))        
        frac_pos = torch.zeros_like(denom)
        frac_pos[has_valid] = pos_pix[has_valid] / denom[has_valid]                 

        # mean
        sum_probs = (probs * valid).sum(dim=(1,2))                                  
        mean_prob = torch.zeros_like(sum_probs)
        mean_prob[has_valid] = sum_probs[has_valid] / denom[has_valid]              

        # any
        masked = probs.masked_fill(valid == 0, float("-inf"))                          
        max_prob = masked.amax(dim=(1,2)).clamp_min(0)                                  
        
        if self.prediction_mode == "min_area":
            pred_score = frac_pos                         
        elif self.prediction_mode == "mean":
            pred_score = mean_prob                        
        elif self.prediction_mode == "any":
            pred_score = max_prob                         
        else:
            raise ValueError(f"Unknown prediction mode: {self.prediction_mode}")
        
        self._val_probs.append(pred_score.detach().cpu())
        target = building_y.float().view(-1)
        self._val_targets.append(target.cpu())

    def on_validation_epoch_end(self):
        if self.lr_finding:
            self._val_probs.clear(); self._val_targets.clear()
            return
        if len(self._val_probs) == 0:
            return
        
        img_p = torch.cat(self._val_probs, dim=0)    
        img_y = torch.cat(self._val_targets, dim=0)  
        self._val_probs.clear(); self._val_targets.clear()
        eps = 1e-9
        
        if self.prediction_mode == "min_area":
            # 1 if positive pixel area >= self.min_area
            thr = float(self.min_area)
            pred = (img_p >= thr).float()
            tp = (pred * img_y).sum()
            fp = (pred * (1 - img_y)).sum()
            fn = ((1 - pred) * img_y).sum()
            prec = tp / (tp + fp + eps)
            rec  = tp / (tp + fn + eps)
            f1   = 2 * prec * rec / (prec + rec + eps)
            self.log("val_f1", float(f1),   prog_bar=True)
            self.log("val_prec", float(prec), prog_bar=False)
            self.log("val_rec", float(rec),  prog_bar=False)
            self.log("thr", thr, prog_bar=False)

        elif self.prediction_mode == "mean":
            if not self.fixed_thr:
                thr_best, f1_best, prec, rec = self._grid_search_threshold(img_p, img_y)
                if f1_best is not None:
                    self.log("val_f1", float(f1_best), prog_bar=True)
                    self.log("val_prec", float(prec), prog_bar=False)
                    self.log("val_rec", float(rec),  prog_bar=False)
                if thr_best is not None:
                    self.threshold = float(thr_best)
                    self.threshold_buf.fill_(self.threshold)  # type: ignore
                    self.log("thr", self.threshold, prog_bar=False)
                    print(f'GS IMG THR: {self.threshold:.4f}')
            else:
                pred = (img_p >= self.threshold).float()
                tp = (pred * img_y).sum()
                fp = (pred * (1 - img_y)).sum()
                fn = ((1 - pred) * img_y).sum()
                prec = tp / (tp + fp + eps)
                rec  = tp / (tp + fn + eps)
                f1   = 2 * prec * rec / (prec + rec + eps)
                self.log("val_f1", float(f1), prog_bar=True)
                self.log("val_prec", float(prec), prog_bar=False)
                self.log("val_rec", float(rec),  prog_bar=False)
                self.log("thr", self.threshold, prog_bar=False)
                
        elif self.prediction_mode == "any":
            # 1 if any pixel >= self.pixel_thr
            thr = float(self.pixel_thr)
            pred = (img_p >= thr).float()
            tp = (pred * img_y).sum()
            fp = (pred * (1 - img_y)).sum()
            fn = ((1 - pred) * img_y).sum()
            prec = tp / (tp + fp + eps)
            rec  = tp / (tp + fn + eps)
            f1   = 2 * prec * rec / (prec + rec + eps)
            self.log("val_f1", float(f1),   prog_bar=True)
            self.log("val_prec", float(prec), prog_bar=False)
            self.log("val_rec", float(rec),  prog_bar=False)
            self.log("thr", thr, prog_bar=False)

        else:
            raise ValueError(f"Unknown prediction mode: {self.prediction_mode}")

    def _grid_search_threshold(self, probs_1d: torch.Tensor, targets_1d: torch.Tensor):
        eps = 1e-9
        best_f1 = -1.0
        best = (self.threshold, 0.0, 0.0, 0.0)  # thr, f1, prec, rec

        for thr in self.threshold_grid:
            pred = (probs_1d >= thr)
            pred = pred.float() # type: ignore
            tp = (pred * targets_1d).sum()
            fp = (pred * (1 - targets_1d)).sum()
            fn = ((1 - pred) * targets_1d).sum()

            precision = (tp / (tp + fp + eps))
            recall    = (tp / (tp + fn + eps))
            f1        = (2 * precision * recall / (precision + recall + eps))

            if f1 > best_f1:
                best_f1 = f1
                best = (float(thr), f1, precision, recall)

        return best  # (thr, f1, prec, rec)

    def on_test_start(self):
        self.test_records = []
        self.threshold = float(self.threshold_buf.item()) # type: ignore
        if self.prediction_mode == "mean":
            print(f'[TEST] mode=mean | THRESHOLD: {self.threshold:.4f}')
        elif self.prediction_mode == "min_area":
            print(f'[TEST] mode=min_area | MIN_AREA: {self.min_area:.4f} | PIXEL_THR: {self.pixel_thr:.4f}')
        elif self.prediction_mode == "any":
            print(f'[TEST] mode=any | PIXEL_THR: {self.pixel_thr:.4f}')
        else:
            raise ValueError(f"Unknown prediction mode: {self.prediction_mode}")

    @torch.no_grad()
    def test_step(self, batch, batch_idx):        
        pre, post, masks, ids = batch
        
        logits = self(pre, post).squeeze(1)     
        probs  = torch.sigmoid(logits)          
        valid  = (masks != 255).float()         
        
        denom = valid.sum(dim=(1, 2))
        has_valid = denom > 0
        denom = denom.clamp_min(1.0)

        # min_area
        if self.prediction_mode == "min_area":
            pos_pix = ((probs >= self.pixel_thr).float() * valid).sum(dim=(1, 2))
            frac_pos = torch.zeros_like(pos_pix)
            frac_pos[has_valid] = pos_pix[has_valid] / denom[has_valid]
            score = frac_pos
            thr = float(self.min_area)                 

        # mean
        elif self.prediction_mode == "mean":
            sum_probs = (probs * valid).sum(dim=(1, 2))
            score = torch.zeros_like(sum_probs)
            score[has_valid] = sum_probs[has_valid] / denom[has_valid]
            thr = float(self.threshold)
            
        # any
        elif self.prediction_mode == "any":
            masked = probs.masked_fill((valid == 0), float('-inf'))
            score = masked.amax(dim=(1, 2)).clamp_min(0)
            thr = float(self.pixel_thr)
        
        else:
            raise ValueError(f"Unknown prediction mode: {self.prediction_mode}")    
        
        labels = (score >= thr).long()
        
        for s, y, bid in zip(score, labels, ids):
            if isinstance(bid, torch.Tensor):
                bid = bid.item() if bid.numel() == 1 else bid.tolist()
            self.test_records.append({
                "id": bid,
                "label": int(y.item()),
                "prob": float(s.item()),  
            })

        if self.save_pred_map and self._pred_saved < 100 and (batch_idx % 5 == 0):
            import matplotlib.pyplot as plt, os
            import numpy as np
            import cv2

            thr = self.threshold if self.prediction_mode == "mean" else self.pixel_thr

            for i in range(min(probs.size(0), 4)):  # salva i primi 4 del batch
                bid = ids[i].item() if torch.is_tensor(ids[i]) and ids[i].numel() == 1 else ids[i]

                # --- Probabilità e maschera di validità ---
                pr = probs[i].detach().cpu().numpy()
                valid_mask = (masks[i] != 255).detach().cpu().numpy().astype(np.uint8)

                # --- Maschera binaria ---
                bin_mask = (pr >= thr).astype(np.uint8) * valid_mask

                # --- Crea immagine RGB (sfondo nero) ---
                h, w = bin_mask.shape
                color_img = np.zeros((h, w, 3), dtype=np.uint8)

                # Rosso: pixel sopra soglia
                color_img[(bin_mask == 1)] = (255, 0, 0)  # RGB → rosso
                # Verde: pixel sotto soglia ma validi
                color_img[(bin_mask == 0) & (valid_mask == 1)] = (0, 255, 0)

                # --- Salvataggio ---
                cv2.imwrite(os.path.join(self.pred_dir, f"{bid}_bin_color.png"),
                            cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR))

    def on_test_epoch_end(self): # type: ignore
        import pandas as pd
        self.test_df = pd.DataFrame(self.test_records, columns=["id", "label", "prob"])
        return self.test_df