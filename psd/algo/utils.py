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
        self.k_rew = args.k_rew
        self.adaptive_radius_min = args.adaptive_radius_min
        self.adaptive_radius_max = args.adaptive_radius_max
    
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
                    pseudo_reward = np.exp(-self.k_rew * np.linalg.norm(radius_value * np.sin(np.pi / (2 * radius_value)) - np.linalg.norm(psi_diff))**2)
                    
                    episode_reward += pseudo_reward 
                    state = next_state  
                
                sum_reward += episode_reward 
            
            average_reward[idx] = sum_reward / num_test_epi
        
        threshold = 0.9 * self.env._max_episode_steps
        
        if average_reward[0] > threshold:
            self.has_exceeded_06_lower = True  
            self.radius_bound[0] -= 1
            self.radius_bound[0] = max(self.radius_bound[0], self.adaptive_radius_min)
        
        if average_reward[1] > threshold:
            self.has_exceeded_06_upper = True  
            self.radius_bound[1] += 1
        
        if self.has_exceeded_06_lower and average_reward[0] < 0.4 * self.env._max_episode_steps:
            self.radius_bound[0] += 1
            self.radius_bound[0] = min(self.radius_bound[0], self.radius_bound_init[0]) 
        
        if self.has_exceeded_06_upper and average_reward[1] < 0.4 * self.env._max_episode_steps:
            self.radius_bound[1] -= 1
            self.radius_bound[1] = max(self.radius_bound[1], self.radius_bound_init[1]) 
        
        if self.adaptive_radius_max > 0:
            self.radius_bound[1] = min(self.radius_bound[1], self.adaptive_radius_max)

        return self.radius_bound, average_reward[0], average_reward[1]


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


def create_combined_image(rgb_image, pca_states, current_pca_point):
    pil_image = Image.fromarray(rgb_image)
    pca_image = Image.new('RGB', pil_image.size, (255, 255, 255))
    draw = ImageDraw.Draw(pca_image)

    width, height = pil_image.size

    # set margin (10% of width and height)
    margin_width = width * 0.1
    margin_height = height * 0.1

    # adjusted width adn height
    adjusted_width = width - 2 * margin_width
    adjusted_height = height - 2 * margin_height

    # min/ max of PCA states
    min_x, min_y = pca_states.min(axis=0)
    max_x, max_y = pca_states.max(axis=0)
    
    # scaling   
    def transform_coordinates(x, y):
        # normalize to [0,1]
        x_scaled = (x - min_x) / (max_x - min_x)
        y_scaled = (y - min_y) / (max_y - min_y)
        return margin_width + x_scaled * adjusted_width, height - (margin_height + y_scaled * adjusted_height)

    # Plot entire PCA states
    for point in pca_states:
        x, y = transform_coordinates(point[0], point[1])
        draw.ellipse((x-2, y-2, x+2, y+2), fill=(0,0,255,0))

    # Emphasize current PCA state
    x, y = transform_coordinates(current_pca_point[0], current_pca_point[1])
    draw.ellipse((x-5, y-5, x+5, y+5), fill=(255,0,0,0))

    # Combine
    combined_image = Image.new('RGB', (pil_image.width * 2, pil_image.height))
    combined_image.paste(pil_image, (0, 0))
    combined_image.paste(pca_image, (pil_image.width, 0))

    return combined_image


def LatentVideoRecorder(all_rgb_arrays, pca_states, video_directory, episode_idx, fps):

    if not os.path.exists(video_directory):
        os.makedirs(video_directory)
    
    # path
    video_filename = os.path.join(video_directory, f'latent_manifold_{episode_idx}th.mp4')
    
    writers = imageio.get_writer(video_filename, fps=fps)

    for _, (rgb_image, pca_point) in enumerate(zip(all_rgb_arrays, pca_states)):
        combined_image = create_combined_image(rgb_image, pca_states, pca_point)
        
        # add image to video
        writers.append_data(np.array(combined_image))

    writers.close()


def create_combined_image_eval(rgb_image, pca_states, current_pca_point):
    pil_image = Image.fromarray(rgb_image)
    scale = 2
    pca_image = Image.new('RGB', (pil_image.width * scale, pil_image.height * scale), (255, 255, 255))
    draw = ImageDraw.Draw(pca_image)

    width, height = pil_image.size

    # set margin (10% of width and height)
    margin_width = width * 0.1
    margin_height = height * 0.1

    # adjusted width adn height
    adjusted_width = width - 2 * margin_width
    adjusted_height = height - 2 * margin_height

    # min/ max of PCA states
    min_x, min_y = pca_states.min(axis=0)
    max_x, max_y = pca_states.max(axis=0)
    
    # scaling   
    def transform_coordinates(x, y):
        x_scaled = (x - min_x) / (max_x - min_x)
        y_scaled = (y - min_y) / (max_y - min_y)
        return scale * (margin_width + x_scaled * adjusted_width), scale * (height - (margin_height + y_scaled * adjusted_height))

    # Plot entire PCA states

    colors = ["#91DB4F", "#3CA4DC", "#F8A02C", "#FA5543"]
    for seg, c in zip(np.array_split(pca_states, 4), colors):
        for x, y in seg:
            X, Y = transform_coordinates(x, y)
            draw.ellipse((X-2*scale, Y-2*scale, X+2*scale, Y+2*scale), fill=ImageColor.getrgb(c))


    # Emphasize current PCA state
    x, y = transform_coordinates(current_pca_point[0], current_pca_point[1])
    draw.ellipse((x-8*scale, y-8*scale, x+8*scale, y+8*scale), fill=(255,0,0,0))

    pca_image = pca_image.resize(pil_image.size, Image.LANCZOS)

    # Combine
    combined_image = Image.new('RGB', (pil_image.width * 2, pil_image.height))
    combined_image.paste(pil_image, (0, 0))
    combined_image.paste(pca_image, (pil_image.width, 0))

    return combined_image


def LatentVideoRecorder_eval(
    all_rgb_arrays, pca_states, video_directory, episode_idx, fps,
    gutter=8, gutter_color=(0, 0, 0)
):
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    video_filename = os.path.join(video_directory, f'latent_manifold_{episode_idx}th.mp4')
    writers = imageio.get_writer(video_filename, fps=fps)

    for rgb_image, pca_point in zip(all_rgb_arrays, pca_states):
        combined_image = create_combined_image_eval(rgb_image, pca_states, pca_point)
        writers.append_data(np.asarray(combined_image, dtype=np.uint8))
    writers.close()

    reader = imageio.get_reader(video_filename)
    frames = [frame for frame in reader]
    reader.close()

    n = len(frames)
    quarter = n // 4
    segments = [frames[i*quarter:(i+1)*quarter] for i in range(4)]
    if n % 4 != 0:
        segments[-1].extend(frames[4*quarter:])

    min_len = min(len(s) for s in segments)

    multi_filename = os.path.join(video_directory, f'latent_manifold_{episode_idx}th_multiview.mp4')
    multi_writer = imageio.get_writer(multi_filename, fps=fps)

    for t in range(min_len):
        imgs = [np.asarray(segments[i][t], dtype=np.uint8) for i in range(4)]

        imgs = [img[:, :, :3] if img.ndim == 3 and img.shape[2] >= 3 else img for img in imgs]

        h, w = imgs[0].shape[:2]

        H, W = 2 * h + gutter, 2 * w + gutter
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:, :] = gutter_color

        canvas[0:h, 0:w] = imgs[0]
        canvas[0:h, w + gutter:w + gutter + w] = imgs[1]
        canvas[h + gutter:h + gutter + h, 0:w] = imgs[2]
        canvas[h + gutter:h + gutter + h, w + gutter:w + gutter + w] = imgs[3]

        multi_writer.append_data(canvas)

    multi_writer.close()
    return video_filename, multi_filename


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


def get_evalbatch(states_eval, radius_eval):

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


def plot_pca_fft(skill_states, dt=1.0):
    """
    Performs PCA (1D) on each skill (episode) in 'skill_states' and then computes FFT. 
    Plots the FFT amplitude spectrum (up to half of the frequency range) for all skills on one figure.
    
    Args:
        skill_states (np.ndarray or list): Shape should be (episodes, time_steps, joint_dim).
        dt (float): Sampling interval in seconds (e.g., 0.01 if time step is 10ms).
    """
    # Convert to numpy array if it's not already
    skill_states = np.array(skill_states)
    print("skill_states.shape :", skill_states.shape)  # e.g., (4, T, 6)

    # Extract dimensions: number of episodes, number of time steps, and joint dimensions
    episodes = skill_states.shape[0]
    time_steps = skill_states.shape[1]
    joint_dim = skill_states.shape[2]

    # Create a PCA object for 1D projection
    pca = PCA(n_components=1)

    # Prepare for plotting
    plt.figure(figsize=(10, 5))

    # Loop through each skill (episode)
    for skill_idx in range(episodes):
        # skill_states[skill_idx] has shape (time_steps, joint_dim)
        X_skill = skill_states[skill_idx]

        # (1) Apply PCA to project (time_steps, joint_dim) into 1D
        X_skill_1d = pca.fit_transform(X_skill).squeeze()  # shape: (time_steps,)

        # (2) Compute FFT on the 1D signal
        fft_vals = np.fft.fft(X_skill_1d)  # complex-valued result
        fft_amp = np.abs(fft_vals)        # take the amplitude

        # (3) Generate frequency axis
        freqs = np.fft.fftfreq(time_steps, d=dt)  # shape: (time_steps,)

        freq_mask = (freqs >= 0) & (freqs <= 1)

        # Since the FFT result is generally symmetric about zero for positive/negative frequencies,
        # we usually only look at the positive side.
        # The condition (freqs >= 0) is already included in freq_mask.

        # Apply the mask and plot
        plt.plot(freqs[freq_mask], fft_amp[freq_mask], label=f"Skill {skill_idx+1}")

    plt.title("FFT of 1D PCA Projection for Each Skill")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.tight_layout()
    plt.show()
