import math
import os
import shutil

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw
from sklearn.decomposition import PCA


class skillsampler():
    def __init__(self, env, args):
        
        self.radius_bound_init = np.array([int(item) for item in args.radius_bound.split(',')])
        self.radius_bound = np.array([int(item) for item in args.radius_bound.split(',')])
        self.num_intervals = args.num_intervals
        self.use_adaptive_sampling = args.use_adaptive_sampling
        self.radius_input_dim = args.radius_input_dim
        self.env = env
    
    def sample(self, current_index=0, eval=False):
        radius_values = np.linspace(self.radius_bound[0], self.radius_bound[1], num=self.num_intervals, dtype=int)
        
        if eval:
            radius_value = radius_values[current_index]
        else:
            radius_value = np.random.choice(radius_values)
        
        pos_enc = positional_encoding(radius_value, self.radius_input_dim)
        
        return radius_value, pos_enc
       
    
    def update_bound(self, policy, psi):
        
        average_reward = np.zeros(2) 
        num_test_epi = 3
        
        if self.use_adaptive_sampling == False:
            return self.radius_bound, average_reward[0], average_reward[1]

        self.has_exceeded_06_lower  = getattr(self, 'has_exceeded_06_lower', False)
        self.has_exceeded_06_upper = getattr(self, 'has_exceeded_06_upper', False)

        for idx, radius in enumerate(self.radius_bound):
            sum_reward = 0  
            
            for _ in range(num_test_epi):
                state = self.env.reset()  
                radius_value = radius  
                radius_input = positional_encoding(radius_value, self.radius_input_dim)  
                state = np.concatenate([state, radius_input])  
                
                episode_reward = 0 
                done = False
                
                while not done:
                    action = policy.select_action(state, evaluate=True) 
                    next_state, reward, done, _ = self.env.step(action)  
                    next_state = np.concatenate([next_state, radius_input]) 
                    
                    psi_diff = psi.forward_np(next_state) - psi.forward_np(state)
                    pseudo_reward = np.exp(-10 * np.linalg.norm(radius_value * np.sin(np.pi / (2 * radius_value)) - np.linalg.norm(psi_diff))**2)
                    
                    episode_reward += pseudo_reward 
                    state = next_state  
                
                sum_reward += episode_reward 
            
            average_reward[idx] = sum_reward / num_test_epi
        
        threshold = 0.9 * self.env._max_episode_steps
        
        if average_reward[0] > threshold:
            self.has_exceeded_06_lower = True  
            self.radius_bound[0] -= 1
            self.radius_bound[0] = max(self.radius_bound[0], 5)  
        
        if average_reward[1] > threshold:
            self.has_exceeded_06_upper = True  
            self.radius_bound[1] += 1
        
        if self.has_exceeded_06_lower and average_reward[0] < 0.4 * self.env._max_episode_steps:
            self.radius_bound[0] += 1
            self.radius_bound[0] = min(self.radius_bound[0], self.radius_bound_init[0]) 
        
        if self.has_exceeded_06_upper and average_reward[1] < 0.4 * self.env._max_episode_steps:
            self.radius_bound[1] -= 1
            self.radius_bound[1] = max(self.radius_bound[1], self.radius_bound_init[1]) 
        
        return self.radius_bound, average_reward[0], average_reward[1]


def generate_skill_disc(dim, eval_idx = -1):

    vector = np.full(dim, 0)

    if eval_idx != -1:
        vector[eval_idx] = 1
    else:
        idx = np.random.randint(dim)
        vector[idx] = 1
    
    return vector


def generate_skill_cont(dim):

    while True:
        vector = np.random.normal(0, 1, dim)
        norm = np.linalg.norm(vector)
        if norm > 1e-6:
            break

    normalized_vector = vector / norm
    
    return normalized_vector


def normalize_vector(v):
    norm = np.linalg.norm(v)
    if norm == 0: 
        return v
    return v / norm


def add_noise_to_skill(skill, noise_scale, step):
    if step % 4 in [0, 1]:
        noisy_skill = skill + (noise_scale, -noise_scale)
    else:
        noisy_skill = skill + (-noise_scale, noise_scale)
    return normalize_vector(noisy_skill)


def generate_random_radius(radius_bound, dim, num_intervals, current_index = 0, eval=False):

    radius_values = np.linspace(radius_bound[0], radius_bound[1], num=num_intervals, dtype=int)
    if eval:
        radius_value = radius_values[current_index]
    else:
        radius_value = np.random.choice(radius_values)
    
    pos_enc = positional_encoding(radius_value, dim)
    return radius_value, pos_enc


def positional_encoding(R, dim):
    pos_enc = np.zeros(dim)
    position = np.arange(dim)
    div_term = np.power(10000.0, -2 * (position // 2) / dim)
    
    pos_enc[0::2] = np.sin(R * div_term[0::2])
    pos_enc[1::2] = np.cos(R * div_term[1::2])
    
    return pos_enc


def compute_cosine_weight(x, N, max_weight):
    if x <= N:
        return (1 - np.cos(torch.pi * x / N)) / 2 * max_weight
    else:
        return 1.0 * max_weight


def create_log_gaussian(mean, log_std, t):
    quadratic = -((0.5 * (t - mean) / (log_std.exp())).pow(2))
    l = mean.shape
    log_z = log_std
    z = l[-1] * math.log(2 * math.pi)
    log_p = quadratic.sum(dim=-1) - log_z.sum(dim=-1) - 0.5 * z
    return log_p


def logsumexp(inputs, dim=None, keepdim=False):
    if dim is None:
        inputs = inputs.view(-1)
        dim = 0
    s, _ = torch.max(inputs, dim=dim, keepdim=True)
    outputs = s + (inputs - s).exp().sum(dim=dim, keepdim=True).log()
    if not keepdim:
        outputs = outputs.squeeze(dim)
    return outputs


def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)


def hard_update(target, source):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)


def make_dir(*path_parts):
    dir_path = os.path.join(*path_parts)
    try:
        os.mkdir(dir_path)
    except OSError:
        pass
    return dir_path


class VideoRecorder(object):
    def __init__(self, dir_name, height=256, width=256, fps=200):
        self.dir_name = dir_name
        try:
            if not os.path.exists(dir_name):
                os.makedirs(dir_name)
        except OSError:
            print ('Error: Creating directory. ' +  dir_name)
    
        self.height = height
        self.width = width
        self.fps = fps
        self.frames = []
        
    def init(self, enabled=True):
        self.frames = []
        self.enabled = self.dir_name is not None and enabled

    def record(self, obs):
        if self.enabled:
            self.frames.append(obs)
        
    def save(self, file_name):
        if self.enabled:
            path = os.path.join(self.dir_name, file_name)
            imageio.mimsave(path, self.frames, fps=self.fps)


def LatentVideoRecorder(all_rgb_arrays, all_rgb_arrays_train, pca_states, video_directory, episode_idx, fps):
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)
    
    video_filename = os.path.join(video_directory, f'latent_manifold_{episode_idx}th.mp4')
    
    writer = imageio.get_writer(video_filename, fps=fps)

    for idx, (rgb_image, rgb_train_image, pca_point) in enumerate(zip(all_rgb_arrays, all_rgb_arrays_train, pca_states)):
        combined_image = create_combined_image(rgb_image, rgb_train_image, pca_states, pca_point)
        
        writer.append_data(np.array(combined_image))
    
    writer.close()


def create_combined_image(rgb_image, rgb_train_image, pca_states, current_pca_point):
    pil_image = Image.fromarray(rgb_image)
    pil_train_image = Image.fromarray(rgb_train_image)

    pca_image = Image.new('RGB', pil_image.size, (255, 255, 255))
    draw = ImageDraw.Draw(pca_image)

    width, height = pil_image.size

    margin_width = width * 0.1
    margin_height = height * 0.1

    adjusted_width = width - 2 * margin_width
    adjusted_height = height - 2 * margin_height

    min_x, min_y = pca_states.min(axis=0)
    max_x, max_y = pca_states.max(axis=0)

    def transform_coordinates(x, y):
        x_scaled = (x - min_x) / (max_x - min_x) if max_x - min_x != 0 else 0.5
        y_scaled = (y - min_y) / (max_y - min_y) if max_y - min_y != 0 else 0.5
        return margin_width + x_scaled * adjusted_width, height - (margin_height + y_scaled * adjusted_height)

    for point in pca_states:
        x, y = transform_coordinates(point[0], point[1])
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(0, 0, 255))

    x, y = transform_coordinates(current_pca_point[0], current_pca_point[1])
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 0, 0))

    separator_width = 2

    total_width = (
        pil_image.width + pca_image.width + pil_train_image.width + 2 * separator_width
    )
    combined_image = Image.new('RGB', (total_width, pil_image.height), (0, 0, 0))

    combined_image.paste(pil_image, (0, 0))
    combined_image.paste(pil_train_image, (pil_image.width + separator_width, 0))
    combined_image.paste(pca_image, (pil_image.width + pca_image.width + 2 * separator_width, 0),
    )

    return combined_image


def _make_row_image(rgb_eval, rgb_train, pca_states, current_pca_point,
                    pca_scale=2):
    pil_eval  = Image.fromarray(rgb_eval)
    pil_train = Image.fromarray(rgb_train)
    w, h = pil_eval.size

    pca_img = Image.new('RGB', (w * pca_scale, h * pca_scale), (255, 255, 255))
    draw = ImageDraw.Draw(pca_img)

    # margin (10%)
    margin_w, margin_h = w * 0.1, h * 0.1
    adj_w, adj_h = w - 2 * margin_w, h - 2 * margin_h

    min_x, min_y = pca_states.min(axis=0)
    max_x, max_y = pca_states.max(axis=0)

    def to_canvas(x, y):
        xs = (x - min_x) / (max_x - min_x + 1e-12)
        ys = (y - min_y) / (max_y - min_y + 1e-12)
        X = pca_scale * (margin_w + xs * adj_w)
        Y = pca_scale * (h - (margin_h + ys * adj_h))
        return X, Y

    colors = ["#91DB4F", "#3CA4DC", "#FA5543"]
    thirds = np.array_split(pca_states, 3)
    for seg, c in zip(thirds, colors):
        col = ImageColor.getrgb(c)
        for x, y in seg:
            X, Y = to_canvas(x, y)
            r = 2 * pca_scale
            draw.ellipse((X - r, Y - r, X + r, Y + r), fill=col)

    cx, cy = to_canvas(current_pca_point[0], current_pca_point[1])
    r_cur = 8 * pca_scale
    draw.ellipse((cx - r_cur, cy - r_cur, cx + r_cur, cy + r_cur), fill=(255, 0, 0))

    pca_img = pca_img.resize((w, h), Image.LANCZOS)

    row_w = 3 * w
    row_h = h
    row = Image.new('RGB', (row_w, row_h))

    row.paste(pil_eval, (0, 0))
    row.paste(pil_train, (w, 0))
    row.paste(pca_img, (2 * w, 0))
    return row


def LatentVideoRecorder_eval(
    all_rgb_arrays, all_rgb_arrays_train, pca_states, video_directory, video_name, fps,
    gutter=8, gutter_color=(0, 0, 0)
):
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    T = min(len(all_rgb_arrays), len(all_rgb_arrays_train), len(pca_states))
    all_rgb_arrays       = all_rgb_arrays[:T]
    all_rgb_arrays_train = all_rgb_arrays_train[:T]
    pca_states           = pca_states[:T]

    third = T // 3
    idx0 = slice(0, third)
    idx1 = slice(third, 2 * third)
    idx2 = slice(2 * third, 3 * third)

    segs_eval  = [all_rgb_arrays[idx0], all_rgb_arrays[idx1], all_rgb_arrays[idx2]]
    segs_train = [all_rgb_arrays_train[idx0], all_rgb_arrays_train[idx1], all_rgb_arrays_train[idx2]]
    segs_pca   = [pca_states[idx0], pca_states[idx1], pca_states[idx2]]

    leftover = T - 3 * third
    if leftover > 0:
        segs_eval[-1]  = np.concatenate([segs_eval[-1],  all_rgb_arrays[3 * third:]], axis=0)
        segs_train[-1] = np.concatenate([segs_train[-1], all_rgb_arrays_train[3 * third:]], axis=0)
        segs_pca[-1]   = np.concatenate([segs_pca[-1],   pca_states[3 * third:]], axis=0)

    min_len = min(len(s) for s in segs_eval)

    sample_row = _make_row_image(segs_eval[0][0], segs_train[0][0], pca_states, segs_pca[0][0])
    row_w, row_h = sample_row.size
    H = 3 * row_h + 2 * gutter
    W = row_w

    video_filename = os.path.join(video_directory, f'latent_manifold_{video_name}.mp4')
    writer = imageio.get_writer(video_filename, fps=fps)

    for t in range(min_len):
        row_imgs = []
        for r in range(3):
            rgb_eval  = segs_eval[r][t]
            rgb_train = segs_train[r][t]
            cur_p     = segs_pca[r][t]
            row_img = _make_row_image(rgb_eval, rgb_train, pca_states, cur_p)
            row_imgs.append(np.asarray(row_img, dtype=np.uint8))

        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:, :] = gutter_color

        y0 = 0
        y1 = row_h + gutter
        y2 = 2 * (row_h + gutter)

        canvas[y0:y0 + row_h, :] = row_imgs[0]
        canvas[y1:y1 + row_h, :] = row_imgs[1]
        canvas[y2:y2 + row_h, :] = row_imgs[2]

        writer.append_data(canvas)

    writer.close()
    return video_filename


def create_directory(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Directory '{directory}' created successfully.")
    else:
        print(f"Directory '{directory}' already exists.")


def copy_files_and_directories(source_paths, destination_directory):
    for path in source_paths:
        if os.path.isfile(path):
            shutil.copy(path, destination_directory)
            print(f"File '{path}' copied to '{destination_directory}'.")
        elif os.path.isdir(path):
            destination_path = os.path.join(destination_directory, os.path.basename(path))
            shutil.copytree(path, destination_path)
            print(f"Directory '{path}' copied to '{destination_path}'.")
        else:
            print(f"'{path}' does not exist.")


def get_evalbatch(states_eval, radius_value_eval, radius_eval):

    batch_size, trajectory_length, feature_dim = states_eval.shape
    
    # initialization
    minibatches = []

    # for every batch index
    for batch_index in range(batch_size):
        # select start time index for current batch
        start_indices = np.random.randint(0, trajectory_length, size=20)

        # add data to minibatch
        for start_index in start_indices:
            minibatch = states_eval[batch_index, start_index, :]
            minibatches.append(minibatch)

    # (eval) randomly choose batch and start idx
    batch_index = np.random.randint(0, batch_size)
    L = radius_eval[batch_index, 0]
    start_index = np.random.randint(0, trajectory_length - (2*L+1))

    # (eval) select data point for eval
    minibatch_eval = states_eval[batch_index, start_index:start_index + (2*L), :]

    minibatches = np.array(minibatches).reshape(-1, feature_dim)

    return minibatches, minibatch_eval


def plot_graph(data, eval_data, writer, updates, args):

    plt.figure(figsize=(12, 8))  

    if args.radius_latent_dim == 2: # directly plot
        for i in range(len(data)):
            plt.scatter(data[i, 0], data[i, 1], color='red', alpha=0.2)  
        for i in range(len(eval_data)):
            plt.text(eval_data[i, 0], eval_data[i, 1], str(i), color='blue', alpha=1.0, fontsize=12)  
            plt.scatter(eval_data[i, 0], eval_data[i, 1], color='blue', alpha=0.2)  

    else: # PCA for higher dimension
        pca = PCA(n_components=2)
        combined_data = np.concatenate([data, eval_data], axis=0)
        pca_combined_data = pca.fit_transform(combined_data)
        pca_data = pca_combined_data[:len(data)]
        pca_data_eval = pca_combined_data[len(data):]

        for i in range(len(pca_data)):
            plt.scatter(pca_data[i, 0], pca_data[i, 1], color='red', alpha=0.2)
        for i in range(len(pca_data_eval)):
            plt.text(pca_data_eval[i, 0], pca_data_eval[i, 1], str(i), color='blue', alpha=0.5, fontsize=12)  
            plt.scatter(pca_data_eval[i, 0], pca_data_eval[i, 1], color='blue', alpha=0.2)  

    # labeling
    plt.title('Latent space visualization')
    plt.xlabel('X axis')
    plt.ylabel('Y axis')

    # add figure
    writer.add_figure('numpy_plot', plt.gcf(), updates)


def center_crop(image, output_size):
    """
    Crop the center of an image.

    Args:
    image: NumPy array of shape (C, H, W).
    output_size: Desired output size (output_size, output_size).

    Returns:
    Cropped image of shape (C, output_size, output_size).
    """
    C, H, W = image.shape
    new_h, new_w = output_size, output_size

    top = (H - new_h) // 2
    left = (W - new_w) // 2

    # Cropping the image
    cropped_image = image[:, top:top + new_h, left:left + new_w]
    return cropped_image


def random_crop(image, output_size):
    """
    Crop a random part of the image.

    Args:
    image: NumPy array of shape (C, H, W).
    output_size: Desired output size (output_size, output_size).

    Returns:
    Cropped image of shape (C, output_size, output_size).
    """
    C, H, W = image.shape
    crop_max_height = H - output_size
    crop_max_width = W - output_size

    # Randomly choose the top left corner of the cropping box
    top = np.random.randint(0, crop_max_height) if crop_max_height > 0 else 0
    left = np.random.randint(0, crop_max_width) if crop_max_width > 0 else 0

    # Crop the image
    cropped_image = image[:, top:top + output_size, left:left + output_size]
    return cropped_image
