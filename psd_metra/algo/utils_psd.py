import numpy as np


def onehot2radius(state_batch, args):

    radius_dim = args.radius_dim
    radius_candidate = np.array([int(item) for item in args.radius_candidate.split(',')])

    if state_batch.ndim == 3: 
        radius_onehot_batch = state_batch[:, -1, -radius_dim:]
    elif state_batch.ndim == 1: 
        radius_onehot_batch = state_batch[-radius_dim:]
    else:
        radius_onehot_batch = state_batch[:, -radius_dim:]

    radius_batch = np.dot(radius_onehot_batch, radius_candidate)

    return radius_batch


def get_minibatch_depricated(state_batch, radius_batch, args):

    # state_batch dim : minibatch X traj_len X dim
    # radius_batch_dim : minibatch X traj_len

    num_samples_per_trajectory = args.num_samples_per_trajectory
    batch_size, trajectory_length, _ = state_batch.shape

    # initialization
    minibatch_before = []
    minibatch_before_prime = []
    minibatch_after = []

    minibatch_radius = []

    
    # select random index for each batch index
    for batch_index in range(batch_size):
        L = radius_batch[batch_index, 0].astype(int)
        for _ in range(num_samples_per_trajectory):
            start_index = np.random.randint(0, max(1, trajectory_length - L - 1))

            # If all values are zero, skip the current iteration and move to the next one
            if np.all(state_batch[batch_index, start_index + L, :] == 0):
                continue  
            
            minibatch_before.append(state_batch[batch_index, start_index, :])
            minibatch_before_prime.append(state_batch[batch_index, start_index + 1, :])
            minibatch_after.append(state_batch[batch_index, start_index + L, :])
            minibatch_radius.append(L)

    # list to numpy
    minibatch_before = np.array(minibatch_before)
    minibatch_before_prime = np.array(minibatch_before_prime)
    minibatch_after = np.array(minibatch_after)

    minibatch_radius = np.array(minibatch_radius)

    return minibatch_before, minibatch_before_prime, minibatch_after, minibatch_radius


def get_minibatch(state_batch, radius_batch, args):
    batch_size, trajectory_length, _ = state_batch.shape
    num_samples_per_trajectory = args.num_samples_per_trajectory

    # Select random indices for each trajectory
    L = radius_batch[:, 0].astype(int)
    start_indices = np.random.randint(0, np.maximum(1, trajectory_length - L[:, None] - 1), 
                                      size=(batch_size, num_samples_per_trajectory))

    # Use batch and sample indices to select data
    batch_indices = np.arange(batch_size)[:, None]

    minibatch_before = state_batch[batch_indices, start_indices]
    minibatch_before_prime = state_batch[batch_indices, start_indices + 1]
    minibatch_after = state_batch[batch_indices, start_indices + L[:, None]]

    # Filter out cases where all values are zero
    valid_mask = ~np.all(minibatch_after == 0, axis=-1)
    minibatch_before = minibatch_before[valid_mask]
    minibatch_before_prime = minibatch_before_prime[valid_mask]
    minibatch_after = minibatch_after[valid_mask]

    # Compute L values for all batch items and samples
    expanded_L = np.repeat(L, num_samples_per_trajectory)
    minibatch_radius = expanded_L[valid_mask.flatten()]  # Use flattened valid_mask for indexing

    return minibatch_before, minibatch_before_prime, minibatch_after, minibatch_radius
