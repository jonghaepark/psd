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
        self.metra_dim = args.metra_skill_dim
        self.metra_skill_sampling = args.metra_skill_sampling
        self.pos_dim = args.pos_dim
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
        num_test_epi = 5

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
                metra_skill = generate_metra_skill(self.metra_dim, self.metra_skill_sampling)
                
                state = np.concatenate([state, radius_input, metra_skill])
                
                episode_reward = 0 
                done = False
                
                while not done:
                    action = policy.select_action(state, evaluate=True) 
                    next_state, reward, done, _ = self.env.step(action)  
                    next_state = np.concatenate([next_state, radius_input, metra_skill])
                    
                    psi_diff = psi.forward_np(next_state[self.pos_dim:]) - psi.forward_np(state[self.pos_dim:])
                    pseudo_reward = np.exp(-10 * np.linalg.norm(radius_value * np.sin(np.pi / (2 * radius_value)) - np.linalg.norm(psi_diff))**2)
                    
                    episode_reward += pseudo_reward 
                    state = next_state  
                
                sum_reward += episode_reward 
            
            average_reward[idx] = sum_reward / num_test_epi
        
        threshold = 0.9 * self.env._max_episode_steps
        
        if average_reward[0] > threshold:
            self.has_exceeded_06_lower = True
            self.radius_bound[0] -= 3
            self.radius_bound[0] = max(self.radius_bound[0], 5)

        if average_reward[1] > threshold:
            self.has_exceeded_06_upper = True
            self.radius_bound[1] += 3

        if self.has_exceeded_06_lower and average_reward[0] < 0.4 * self.env._max_episode_steps:
            self.radius_bound[0] += 3
            self.radius_bound[0] = min(self.radius_bound[0], self.radius_bound_init[0])

        if self.has_exceeded_06_upper and average_reward[1] < 0.4 * self.env._max_episode_steps:
            self.radius_bound[1] -= 3
            self.radius_bound[1] = max(self.radius_bound[1], self.radius_bound_init[1])
        
        return self.radius_bound, average_reward[0], average_reward[1]


def generate_skill_disc(dim, eval=-1):
    """
    Generate a discrete skill vector of unit norm.
    If eval is 0 or 1, generate a fixed vector with negative or positive sign respectively.
    If eval == -1, sample sign randomly.
    """
    if eval == 0:
        sign = -1
    elif eval == 1:
        sign = 1
    else:
        sign = 1 if np.random.rand() < 0.5 else -1

    value = sign / np.sqrt(dim)
    vector = np.full(dim, value)
    
    return vector


def generate_skill_disc_theta(dim=2, eval=-1):
    # Divide the full circle into `dim` equally spaced angles
    num_interval = 16
    angles = np.linspace(0, 2 * np.pi, num_interval, endpoint=False)

    # Use eval as index if it's provided (i.e., not -1)
    if eval != -1:
        idx = eval % num_interval
    else:
        idx = np.random.randint(num_interval)

    # Compute the unit vector corresponding to the selected angle
    vector = np.array([np.cos(angles[idx]), np.sin(angles[idx])])

    return vector


def generate_skill_cont(dim):

    while True:
        vector = np.random.normal(0, 1, dim)
        norm = np.linalg.norm(vector)
        if norm > 1e-6:
            break

    normalized_vector = vector / norm
    
    return normalized_vector


def generate_metra_skill(dim, sampling_mode, eval=-1):
    if sampling_mode == "continuous":
        return generate_skill_cont(dim)
    if sampling_mode == "discrete":
        return generate_skill_disc(dim, eval=eval)
    if sampling_mode == "discrete_theta":
        return generate_skill_disc_theta(dim, eval=eval)
    raise ValueError(f"Unsupported METRA skill sampling mode: {sampling_mode}")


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


def compute_scheduled_weight(cur_epi, sat_episode, start_weight, end_weight):
    if cur_epi >= sat_episode:
        return end_weight
    else:
        weight = start_weight + (end_weight - start_weight) * (cur_epi / sat_episode)
        return weight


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


def ensure_2d(points):
    """
    If 'points' is 1D (N,) or (N,1), convert it to (N,2).
    If it is already (N,2), return as is.
    """
    points = np.array(points)
    if points.ndim == 1:
        # (N,) -> (N,2)
        points = np.stack([points, np.zeros_like(points)], axis=-1)
    elif points.shape[1] == 1:
        # (N,1) -> (N,2)
        points = np.hstack([points, np.zeros_like(points)])
    return points


def create_combined_image(rgb_image, pca_states_psd, pca_states_metra, current_pca_point_psd, current_pca_point_metra):
    # --- (1) Convert input data to 2D if needed ---
    pca_states_psd = ensure_2d(pca_states_psd)
    pca_states_metra = ensure_2d(pca_states_metra)
    current_pca_point_psd = ensure_2d(current_pca_point_psd.reshape(1, -1))[0]
    current_pca_point_metra = ensure_2d(current_pca_point_metra.reshape(1, -1))[0]

    pil_image = Image.fromarray(rgb_image)
    pca_image_psd = Image.new('RGB', pil_image.size, (255, 255, 255))
    pca_image_metra = Image.new('RGB', pil_image.size, (255, 255, 255))
    draw_psd = ImageDraw.Draw(pca_image_psd)
    draw_metra = ImageDraw.Draw(pca_image_metra)

    width, height = pil_image.size

    # Set margin as 10% of width and height
    margin_width = width * 0.1
    margin_height = height * 0.1

    # Adjusted width and height for plotting
    adjusted_width = width - 2 * margin_width
    adjusted_height = height - 2 * margin_height

    # Min and max of PCA states for psd
    min_x_psd, min_y_psd = pca_states_psd.min(axis=0)
    max_x_psd, max_y_psd = pca_states_psd.max(axis=0)

    # Min and max of PCA states for metra
    min_x_metra, min_y_metra = pca_states_metra.min(axis=0)
    max_x_metra, max_y_metra = pca_states_metra.max(axis=0)

    # Scaling function for psd
    def transform_coordinates_psd(x, y):
        # If max == min, it means no variation on that axis -> fix scale to 0.5 (middle)
        x_scaled = 0.5 if (max_x_psd == min_x_psd) else (x - min_x_psd) / (max_x_psd - min_x_psd)
        y_scaled = 0.5 if (max_y_psd == min_y_psd) else (y - min_y_psd) / (max_y_psd - min_y_psd)
        
        # Convert normalized coordinates to actual image coordinates
        plot_x = margin_width + x_scaled * adjusted_width
        plot_y = height - (margin_height + y_scaled * adjusted_height)
        return plot_x, plot_y

    # Scaling function for metra
    def transform_coordinates_metra(x, y):
        # If max == min, it means no variation on that axis -> fix scale to 0.5 (middle)
        x_scaled = 0.5 if (max_x_metra == min_x_metra) else (x - min_x_metra) / (max_x_metra - min_x_metra)
        y_scaled = 0.5 if (max_y_metra == min_y_metra) else (y - min_y_metra) / (max_y_metra - min_y_metra)
        
        plot_x = margin_width + x_scaled * adjusted_width
        plot_y = height - (margin_height + y_scaled * adjusted_height)
        return plot_x, plot_y

    # Plot all PCA states for psd
    for point in pca_states_psd:
        x, y = transform_coordinates_psd(point[0], point[1])
        draw_psd.ellipse((x-2, y-2, x+2, y+2), fill=(0, 0, 255, 0))

    # Plot all PCA states for metra
    for point in pca_states_metra:
        x, y = transform_coordinates_metra(point[0], point[1])
        draw_metra.ellipse((x-2, y-2, x+2, y+2), fill=(0, 255, 0, 0))

    # Emphasize the current PCA state for psd
    x_psd, y_psd = transform_coordinates_psd(current_pca_point_psd[0], current_pca_point_psd[1])
    draw_psd.ellipse((x_psd-5, y_psd-5, x_psd+5, y_psd+5), fill=(255, 0, 0, 0))

    # Emphasize the current PCA state for metra
    x_metra, y_metra = transform_coordinates_metra(current_pca_point_metra[0], current_pca_point_metra[1])
    draw_metra.ellipse((x_metra-5, y_metra-5, x_metra+5, y_metra+5), fill=(255, 0, 0, 0))

    # Combine images horizontally
    combined_image = Image.new('RGB', (pil_image.width * 3, pil_image.height))
    combined_image.paste(pca_image_metra, (0, 0))
    combined_image.paste(pil_image, (pil_image.width, 0))
    combined_image.paste(pca_image_psd, (pil_image.width * 2, 0))

    return combined_image


def LatentVideoRecorder(all_rgb_arrays, pca_states_psd, pca_states_metra, video_directory, episode_idx, fps):
    # Create directory if it doesn't exist
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)
    
    # Generate video filename
    video_filename = os.path.join(video_directory, f'latent_manifold_{episode_idx}th.mp4')
    
    with imageio.get_writer(video_filename, fps=fps) as writers:
        for _, (rgb_image, pca_point_psd, pca_point_metra) in enumerate(zip(all_rgb_arrays, pca_states_psd, pca_states_metra)):
            combined_image = create_combined_image(
                rgb_image, 
                pca_states_psd, 
                pca_states_metra, 
                pca_point_psd, 
                pca_point_metra
            )
            # Add image to the video
            writers.append_data(np.array(combined_image))


def _make_row_image(rgb_image, pca_psd_all, pca_metra_all, 
                    current_pca_psd, current_pca_metra, pca_scale=2):
    pil_rgb = Image.fromarray(rgb_image)
    w, h = pil_rgb.size

    def make_pca_panel(pca_states_all, current_pca_point, colors, force_1d_layout=False):
        orig = np.asarray(pca_states_all)
        is_vector = (orig.ndim == 1) or (orig.ndim == 2 and orig.shape[1] == 1)

        pca_states_all = np.asarray(pca_states_all)
        if pca_states_all.ndim == 1:
            pca_states_all = np.stack([pca_states_all, np.zeros_like(pca_states_all)], axis=-1)
        elif pca_states_all.ndim == 2 and pca_states_all.shape[1] == 1:
            pca_states_all = np.hstack([pca_states_all, np.zeros_like(pca_states_all)])

        cur = np.asarray(current_pca_point)
        if cur.ndim == 0:
            cur = np.array([cur, 0.0])
        elif cur.ndim == 1:
            if cur.shape[0] == 1:
                cur = np.array([cur[0], 0.0])
            else:
                cur = np.array([cur[0], cur[1]])
        else:  # cur.ndim >= 2
            cur = cur.reshape(-1)
            if cur.shape[0] == 1:
                cur = np.array([cur[0], 0.0])
            else:
                cur = np.array([cur[0], cur[1]])

        pca_img = Image.new('RGB', (w * pca_scale, h * pca_scale), (255, 255, 255))
        draw = ImageDraw.Draw(pca_img)

        margin_w, margin_h = w * 0.1, h * 0.1
        adj_w, adj_h = w - 2 * margin_w, h - 2 * margin_h

        min_x, min_y = pca_states_all.min(axis=0)
        max_x, max_y = pca_states_all.max(axis=0)

        def x_to_canvas(x):
            xs = (x - min_x) / (max_x - min_x + 1e-12)
            return pca_scale * (margin_w + xs * adj_w)

        def to_canvas(x, y):
            xs = (x - min_x) / (max_x - min_x + 1e-12)
            ys = (y - min_y) / (max_y - min_y + 1e-12)
            X = pca_scale * (margin_w + xs * adj_w)
            Y = pca_scale * (h - (margin_h + ys * adj_h))
            return X, Y

        quarters = np.array_split(pca_states_all, 4)

        if force_1d_layout and is_vector:
            band_centers = [
                margin_h + (i + 0.5) * (adj_h / 4.0) for i in range(4)
            ]
            band_Y_canvas = [pca_scale * (h - yc) for yc in band_centers]

            for seg_idx, (seg, c) in enumerate(zip(quarters, colors)):
                col = ImageColor.getrgb(c)
                fixed_Y = band_Y_canvas[seg_idx]
                for x, _y in seg:
                    X = x_to_canvas(x)
                    r = 2 * pca_scale
                    draw.ellipse((X - r, fixed_Y - r, X + r, fixed_Y + r), fill=col)

            xs_all = pca_states_all[:, 0]
            idx_closest = int(np.argmin(np.abs(xs_all - cur[0])))
            lengths = [len(q) for q in quarters]
            cum = np.cumsum([0] + lengths)
            seg_idx_cur = max(0, min(3, np.searchsorted(cum, idx_closest, side='right') - 1))
            Xc = x_to_canvas(cur[0])
            Yc = band_Y_canvas[seg_idx_cur]
            r_cur = 8 * pca_scale
            draw.ellipse((Xc - r_cur, Yc - r_cur, Xc + r_cur, Yc + r_cur), fill=(255, 0, 0))

        else:
            for seg, c in zip(quarters, colors):
                col = ImageColor.getrgb(c)
                for x, y in seg:
                    X, Y = to_canvas(x, y)
                    r = 2 * pca_scale
                    draw.ellipse((X - r, Y - r, X + r, Y + r), fill=col)

            Xc, Yc = to_canvas(cur[0], cur[1])
            r_cur = 8 * pca_scale
            draw.ellipse((Xc - r_cur, Yc - r_cur, Xc + r_cur, Yc + r_cur), fill=(255, 0, 0))

        return pca_img.resize((w, h), Image.LANCZOS)

    palette = ["#91DB4F", "#3CA4DC", "#F8A02C", "#FA5543"]

    metra_arr = np.asarray(pca_metra_all)
    metra_is_1d = (metra_arr.ndim == 1) or (metra_arr.ndim == 2 and metra_arr.shape[1] == 1)

    pca_img_metra = make_pca_panel(pca_metra_all, current_pca_metra, palette, force_1d_layout=metra_is_1d)
    pca_img_psd   = make_pca_panel(pca_psd_all,   current_pca_psd,   palette, force_1d_layout=False)

    row = Image.new('RGB', (3 * w, h))
    row.paste(pca_img_metra, (0, 0))
    row.paste(pil_rgb,       (w, 0))
    row.paste(pca_img_psd,   (2 * w, 0))
    return row


def LatentVideoRecorder_eval(
    all_rgb_arrays, pca_states_psd, pca_states_metra,
    video_directory, video_name, fps,
    gutter=8, gutter_color=(0, 0, 0)
):
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    T = min(len(all_rgb_arrays), len(pca_states_psd), len(pca_states_metra))
    all_rgb_arrays   = all_rgb_arrays[:T]
    pca_states_psd   = pca_states_psd[:T]
    pca_states_metra = pca_states_metra[:T]

    quarter = T // 4
    idx0 = slice(0, quarter)
    idx1 = slice(quarter, 2 * quarter)
    idx2 = slice(2 * quarter, 3 * quarter)
    idx3 = slice(3 * quarter, 4 * quarter)

    segs_rgb   = [all_rgb_arrays[idx0], all_rgb_arrays[idx1], all_rgb_arrays[idx2], all_rgb_arrays[idx3]]
    segs_psd   = [pca_states_psd[idx0], pca_states_psd[idx1], pca_states_psd[idx2], pca_states_psd[idx3]]
    segs_metra = [pca_states_metra[idx0], pca_states_metra[idx1], pca_states_metra[idx2], pca_states_metra[idx3]]

    leftover = T - 4 * quarter
    if leftover > 0:
        segs_rgb[-1]   = np.concatenate([segs_rgb[-1],   all_rgb_arrays[4 * quarter:]], axis=0)
        segs_psd[-1]   = np.concatenate([segs_psd[-1],   pca_states_psd[4 * quarter:]], axis=0)
        segs_metra[-1] = np.concatenate([segs_metra[-1], pca_states_metra[4 * quarter:]], axis=0)

    min_len = min(len(s) for s in segs_rgb)

    sample_row = _make_row_image(
        segs_rgb[0][0], pca_states_psd, pca_states_metra,
        segs_psd[0][0], segs_metra[0][0]
    )
    row_w, row_h = sample_row.size
    rows = 4
    H = rows * row_h + (rows - 1) * gutter
    W = row_w

    video_filename = os.path.join(video_directory, f'latent_manifold_{video_name}.mp4')
    writer = imageio.get_writer(video_filename, fps=fps)

    for t in range(min_len):
        row_imgs = []
        for r in range(rows):
            rgb       = segs_rgb[r][t]
            cur_psd   = segs_psd[r][t]
            cur_metra = segs_metra[r][t]
            row_img = _make_row_image(rgb, pca_states_psd, pca_states_metra, cur_psd, cur_metra)
            row_imgs.append(np.asarray(row_img, dtype=np.uint8))

        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:, :] = gutter_color
        for r in range(rows):
            y = r * (row_h + gutter)
            canvas[y:y + row_h, :] = row_imgs[r]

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
