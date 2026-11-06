import numpy as np
from scipy.signal import butter, sosfiltfilt


def filter_ecgs(x, low_cut=2, high_cut=50, fs=500, order=1):
    """Function to filter ECG signals with a zero phase Butterworth bandpass filter (forward-backward filtering, so the
    effective order is twice `order`). The filtering is applied along the last axis and done in batches to avoid memory
    issues.
    Inputs:
    - x: npy array with ECG signals in the form (n. of ECGs x time points) or (n. of ECGs x channels x time points)
    - low_cut, high_cut: low and high frequencies of the passband filter
    - fs: signal frequency in Hz
    - order: order of the filter
    Output:
    - filtered signal
    """
    # Design the filter with second-order sections format (suggested by scipy)
    sos = butter(N=order, Wn=[low_cut, high_cut], btype='bandpass', fs=fs, output='sos')
    n = x.shape[0]  # number of ECGs
    batch = 1000  # batch dimension
    for i_min in range(0, n, batch):  # loop over batches
        i_max = min(i_min + batch, n)
        # Filtering the signal along the time axis
        x[i_min:i_max] = sosfiltfilt(sos, x[i_min:i_max], axis=-1).astype('float32')
    return x


def stratified_group_split(labels, groups, train_size, rng):
    """Function to randomly split samples into a train and a test set, so that all samples of a group (e.g. a patient)
    are in the same set and the train set keeps the class proportions of the whole set. Groups are drawn in random
    order and added to the train set as long as no class exceeds its target count; the train set has exactly
    train_size samples when the group sizes allow it.
    Inputs:
    - labels: array with the class label of each sample
    - groups: array with the group of each sample
    - train_size: number of samples (int) or fraction of samples (float) in the train set
    - rng: numpy random Generator
    Output:
    - indices of the train set and indices of the test set
    """
    labels = np.asarray(labels)
    n = len(labels)
    if isinstance(train_size, float):
        train_size = round(train_size * n)
    # Target number of train samples for each class
    _, y = np.unique(labels, return_inverse=True)
    target = np.round(np.bincount(y) / n * train_size).astype(int)
    target[np.argmax(target)] += train_size - target.sum()
    # Number of samples of each class in each group
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    counts = np.zeros((g.max() + 1, len(target)), dtype=int)
    np.add.at(counts, (g, y), 1)
    # Add groups to the train set in random order
    in_train = np.zeros(len(counts), dtype=bool)
    filled = np.zeros(len(target), dtype=int)
    for i in rng.permutation(len(counts)):
        if np.all(filled + counts[i] <= target):
            in_train[i] = True
            filled += counts[i]
            if np.array_equal(filled, target):
                break
    return np.flatnonzero(in_train[g]), np.flatnonzero(~in_train[g])
