from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader
from earthquake.data.esa_dataset import ESADataset
import os

TRAIN_DIR = "data/training_datasets"
TEST_DIR = "data/test_datasets"

class DataModule(LightningDataModule):
    def __init__(
        self,
        config,
        test_city_id=None,
        lr_finding=False,
        benchmark=None, # benchmark can be "test" or "ood"
    ):

        super().__init__()
        self.config = config.dataloader
        self.sample_no_aug = self.config.sample_no_aug
        self.benchmark = benchmark
        self.train_dataset_dir = TRAIN_DIR + "/" + self.config.dataset_folder
        self.train_csv = self.train_dataset_dir + "/train.csv" if not self.sample_no_aug else self.train_dataset_dir + "/train_sample.csv"
        self.val_csv = self.train_dataset_dir + "/val.csv" if not self.sample_no_aug else self.train_dataset_dir + "/val_sample.csv"

        self.test_dataset_dir = TEST_DIR + "/" + self.config.dataset_folder

        if test_city_id is not None:
            for file in os.listdir(self.test_dataset_dir):
                if file.startswith(f'{str(test_city_id)}-') and file.endswith(".csv"):
                    self.test_csv = os.path.join(self.test_dataset_dir, file)
        if benchmark is not None:
            self.test_csv = self.train_dataset_dir + "/" + benchmark + ".csv"

        self.batch_size = self.config.batch_size
        self.num_workers = self.config.num_workers
        self.persistent_workers = True if self.num_workers > 0 else False
        self.prefetch_factor = self.config.prefetch_factor if self.num_workers > 0 else None
        self.lr_finding = lr_finding

    def setup(self, stage=None):         
        if stage == "fit" or stage is None:
            if not self.lr_finding:
                self.train_dataset = ESADataset(
                    config=self.config,
                    stage='train',
                    csv_file=self.train_csv,
                    dataset_dir=self.train_dataset_dir,
                    sample_no_aug=self.sample_no_aug,
                )
                self.val_dataset = ESADataset(
                    config=self.config,
                    stage='val',
                    csv_file=self.val_csv,
                    dataset_dir=self.train_dataset_dir,
                    sample_no_aug=self.sample_no_aug,                
                )
            else:
                self.train_dataset = ESADataset(
                    config=self.config,
                    stage='val', # no augmentation for lr_finding
                    csv_file=self.train_csv,
                    dataset_dir=self.train_dataset_dir,
                    sample_no_aug=self.sample_no_aug,
                )
                self.val_dataset = ESADataset(
                    config=self.config,
                    stage='val',
                    csv_file=self.val_csv,
                    dataset_dir=self.train_dataset_dir,
                    sample_no_aug=self.sample_no_aug,
                )
        if stage == "test" or stage is None:
            self.test_dataset = ESADataset(
                config=self.config,
                stage='test',
                csv_file=self.test_csv,
                dataset_dir=self.test_dataset_dir if self.benchmark is None else self.train_dataset_dir,
                benchmark=self.benchmark
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True if not self.lr_finding else False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor if not self.lr_finding else None,
            drop_last=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        