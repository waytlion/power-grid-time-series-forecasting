import numpy as np


def get_temporal_splits(T):
    """
    Strict temporal (chronological) split for forecasting.
    Train: 0% - 70%
    Val:   70% - 85%
    Test:  85% - 100%
    """
    split_train = int(0.70 * T)
    split_val = int(0.85 * T)
    
    train_idx = np.arange(0, split_train)
    val_idx = np.arange(split_train, split_val)
    test_idx = np.arange(split_val, T)
    
    return train_idx, val_idx, test_idx