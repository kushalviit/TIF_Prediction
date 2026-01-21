import unittest
import pandas as pd
import numpy as np
import torch
import os
import shutil
import tempfile
from dataset_modules.dataset_generic_debug import Generic_WSI_Regression_Dataset, Generic_MIL_Regression_Dataset

class TestGenericWSIRegression(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory for dummy data
        print("Setting up test environment")
        self.test_dir = tempfile.mkdtemp()
        print(f"Test directory: {self.test_dir}")
        self.csv_path = os.path.join(self.test_dir, 'dummy_dataset.csv')
        self.pt_dir = os.path.join(self.test_dir, 'pt_files')
        os.makedirs(self.pt_dir)

        # Create dummy CSV data
        self.data = {
            'slide_id': [f'slide_{i}' for i in range(100)],
            'score': np.random.rand(100).tolist(),
            'other_col': ['A'] * 50 + ['B'] * 50
        }
        
        # Introduce a NaN value to test filtering
        self.data['score'][99] = np.nan
        
        df = pd.DataFrame(self.data)
        df.to_csv(self.csv_path, index=False)
    

        # Create dummy .pt feature files
        for slide_id in self.data['slide_id']:
            torch.save(torch.randn(10, 512), os.path.join(self.pt_dir, f'{slide_id}.pt'))

    def tearDown(self):
        # Remove temporary directory after tests
        print("Cleaning up test environment")
        shutil.rmtree(self.test_dir)

    def test_initialization_and_cleaning(self):
        """Test if the dataset loads and drops NaN targets correctly."""
        print("initialization and cleaning")
        dataset = Generic_WSI_Regression_Dataset(
            csv_path=self.csv_path,
            target_col='score',
            print_info=True
        )
        
        # Original size was 100, one NaN was introduced at index 99
        self.assertEqual(len(dataset), 99)
        
        # Check if target column was renamed internally
        self.assertIn('target', dataset.slide_data.columns)
        self.assertNotIn('score', dataset.slide_data.columns)

    def test_filter_dict(self):
        """Test if the filter dictionary works (e.g., selecting only 'A')."""
        print("Testing filter dict")
        filter_dict = {'other_col': ['A']}
        dataset = Generic_WSI_Regression_Dataset(
            csv_path=self.csv_path,
            target_col='score',
            filter_dict=filter_dict,
            print_info=True
        )
        # Should only have 50 entries (minus potential NaNs if they were in group A)
        # In our setup, indices 0-49 are A, 50-99 are B. NaN is at 99 (B).
        # So we expect exactly 50 samples.
        self.assertEqual(len(dataset), 50)
        self.assertTrue(all(dataset.slide_data['other_col'] == 'A'))

    def test_create_splits(self):
        """Test if train/val/test splits are created and non-overlapping."""
        dataset = Generic_WSI_Regression_Dataset(
            csv_path=self.csv_path,
            target_col='score',
            print_info=False,
            seed=1
        )
        
        dataset.create_splits(k=3, val_frac=0.2, test_frac=0.2)
        dataset.set_splits()
        
        train_ids = dataset.train_ids
        val_ids = dataset.val_ids
        test_ids = dataset.test_ids
        
        # Check for overlaps
        train_set = set(train_ids)
        val_set = set(val_ids)
        test_set = set(test_ids)
        
        self.assertTrue(train_set.isdisjoint(val_set), "Train and Val overlap")
        self.assertTrue(train_set.isdisjoint(test_set), "Train and Test overlap")
        self.assertTrue(val_set.isdisjoint(test_set), "Val and Test overlap")
        
        # Check proportions (approximate)
        total = len(dataset)
        self.assertTrue(abs(len(test_ids) - (total * 0.2)) <= 1)

    def test_return_splits(self):
        """Test if return_splits returns dataset objects."""
        dataset = Generic_WSI_Regression_Dataset(
            csv_path=self.csv_path,
            target_col='score',
            print_info=False
        )
        dataset.create_splits(k=1)
        dataset.set_splits()
        
        train_dset, val_dset, test_dset = dataset.return_splits(from_id=True)
        
        self.assertIsNotNone(train_dset)
        # Check if the split object actually contains data
        self.assertGreater(len(train_dset), 0)

    def test_mil_getitem(self):
        """Test loading a specific item (features and target)."""
        dataset = Generic_MIL_Regression_Dataset(
            data_dir=self.test_dir,
            csv_path=self.csv_path,
            target_col='score',
            print_info=False
        )
        
        # Get the first item
        features, target = dataset[0]
        
        # Check types
        self.assertIsInstance(features, torch.Tensor)
        self.assertIsInstance(target, torch.Tensor)
        
        # Check feature shape (we saved 10x512)
        self.assertEqual(features.shape, (10, 512))
        
        # Check target is a scalar float tensor
        self.assertEqual(target.ndim, 0)
        self.assertTrue(torch.is_floating_point(target))

if __name__ == '__main__':
    unittest.main()