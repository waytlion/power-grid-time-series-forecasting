import numpy as np


def get_temporal_splits(T):
    """Chronological split 70 / 15 / 15."""
    split_train = int(0.70 * T)
    split_val = int(0.85 * T)
    
    train_idx = np.arange(0, split_train)
    val_idx = np.arange(split_train, split_val)
    test_idx = np.arange(split_val, T)
    
    return train_idx, val_idx, test_idx
