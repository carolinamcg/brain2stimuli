import torch
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation
import itertools
from mpl_toolkits.axes_grid1 import make_axes_locatable

'''
Functions for Antonia's data pre-processing and visualization. Before saving torch data to train the model.

Function to balance the classification dataset (balance_dataset) called in main_classiftraining.py
'''


def balance_dataset(train_data, train_y, num_classes, max_class):
    '''
    Takes an unbalanced classification dataset and upsamples the classes until
    all classes have the same number of samples/frames.
    Only for the training dataset.

    train_data (npy array): (timesteps, height, width) 
    train_y (npy array): (timesteps,) has the class idx for each sample
    num_classes (int): number of classes to predict
    max_class (int): the index of the most represented class
    '''
    majority_class_indices = (train_y == max_class).nonzero(as_tuple=True)[0]
    num_maj_class = len(majority_class_indices)
    balanced_indices = [majority_class_indices]
    for c in range(num_classes):
        if c != max_class:
            c_indices = (train_y == c).nonzero(as_tuple=True)[0]
            # Upsample class c to match class maj
            c_upsampled_indices = c_indices[torch.randint(0, len(c_indices), (num_maj_class,))]
            # Save indices
            balanced_indices.append(c_upsampled_indices)
            #torch.cat((class_1_indices, c_upsampled_indices))

    balanced_indices = torch.cat(balanced_indices)
    # Create balanced training set
    train_data_balanced = train_data[balanced_indices] # it's basically repeating same indexes of classes
    train_y_balanced = train_y[balanced_indices]

    # Shuffle the balanced training data and labels together
    shuffle_indices = torch.randperm(len(train_data_balanced))
    train_data = train_data_balanced[shuffle_indices]
    train_y = train_y_balanced[shuffle_indices]

    del train_data_balanced, train_y_balanced, shuffle_indices, balanced_indices, c_upsampled_indices, c_indices, majority_class_indices, num_maj_class

    return train_data, train_y






# DATA PREPARATION (before training)

## Normalization of the brain data

def normalize_temporally(data, folder_path="data", prefix=""):
    ## TODO: I can do some filter across time to remove noise (moving average filter or something)
    '''
    Normalizes each pixel in each frame between 0 and 1, across timesteps.
    Saves the file as "normalized_data.npy" in the given folder_path.
    You can add a prefix to the filename as well.
    '''
    _, height, width = data.shape
    normalized_data = np.zeros(data.shape)
    for i in range(height):
        print(f"Height pixel {i}")
        for j in range(width):
            pixel_time = data[:, i, j]
            #print(pixel_time.shape, pixel_time.min(), pixel_time.max())
            min_v, max_v = pixel_time.min(), pixel_time.max()
            if min_v== max_v:
                print(f"Constant temporal values for pixel {i},{j}")
                continue
            else:
                normalized_data[:, i, j] = (pixel_time - min_v) / (max_v - min_v)

    os.makedirs(folder_path, exist_ok=True)
    np.save(f"{folder_path}/{prefix}normalized_data.npy", normalized_data)

    return normalized_data


def normalize_per_frame(data, folder_path="data", prefix=""):
    '''
    Normalizes pixels between 0 and 1, across each frame's pixels.
    Saves the file as "normalized_per_frame_data.npy" in the given folder_path.
    You can add a prefix to the filename as well.
    '''
    timesteps, _, _ = data.shape
    normalized_data = np.zeros(data.shape)
    for t in range(timesteps):
        print(f"Timestep {t}")
        frame = data[t, :, :]
        #print(frame.shape, frame.min(), frame.max())
        min_v, max_v = frame.min(), frame.max()
        normalized_data[t, :, :] = (frame - min_v) / (max_v - min_v)
        #print(normalized_data[t,...].shape, normalized_data[t,...].max(), normalized_data[t,...].min())
        
    os.makedirs(folder_path, exist_ok=True)
    np.save(f"{folder_path}/[{prefix}normalized_per_frame_data.npy", normalized_data)
    
    return normalized_data


def torch_normalize_per_frame(data, folder_path="torchdata", prefix=""):
    '''
    Same as normalize_per_frame function, but saves the normalized data
    as torch tensors ("normalized_per_frame_data.pt") to be directly 
    used to train the model.
    '''
    timesteps, _, _ = data.shape
    normalized_data = torch.zeros(data.shape, dtype=torch.folat32)
    for t in range(timesteps):
        print(f"Timestep {t}")
        frame = torch.tensor(data[t, :, :], dtype=torch.folat32)
        #print(frame.shape, frame.min(), frame.max())
        min_v, max_v = frame.min(), frame.max()
        normalized_data[t, :, :] = (frame - min_v) / (max_v - min_v)
        #print(normalized_data[t,...].shape, normalized_data[t,...].max(), normalized_data[t,...].min())
        
    os.makedirs(folder_path, exist_ok=True)
    torch.save(f"{folder_path}/{prefix}normalized_per_frame_data.pt", normalized_data)
    
    return normalized_data

# Make labels for the 4 class classification problem (FL, FR, BL, BR)

def label_4classes(traj):
    '''
    Fish as a vision field of 270º (135º each side), which leaves 90º for the back.
    0 = front_left
    1 = front_right
    2 = back_left
    3 = back_right
    '''
    labels = []
    counts = {0: 0, 1: 0, 2: 0, 3:0}
    for t in range(traj.shape[0]):
        x, y = traj[t][0], traj[t][1]
        if x < 0: # front
            if y > 0: #right
                labels.append(1)
                counts[1] += 1
            else: #left
                labels.append(0)
                counts[0] += 1
        else:
            if torch.abs(y) > x: #still front
                if y > 0: #right
                    labels.append(1)
                    counts[1] += 1
                else: #left
                    labels.append(0)
                    counts[0] += 1
            else: # back
                if y > 0: #right
                    labels.append(3)
                    counts[3] += 1
                else: #left
                    labels.append(2)
                    counts[2] += 1
    print(len(labels))
    for k, v in counts.items():
        print(f"Class {k}: {v/len(labels)}")
    return torch.tensor(labels, dtype=torch.long)





# Brain data visualization

def normalize_array_to_image(array, RGB=False, colormap=cv2.COLORMAP_COOL):
    """
    Normalize a float 2D array to a uint8 grayscale image.
    
    :param array: 2D numpy array with float values.
    :return: 2D numpy array normalized to uint8 (0-255).
    """
    # Get min and max of the array
    min_val = np.min(array)
    max_val = np.max(array)

    # Avoid division by zero if the array is constant
    if max_val - min_val == 0:
        normalized_array = np.zeros_like(array, dtype=np.uint8)
    elif min_val == 0 and max_val == 1: # already normalized
        normalized_array = np.uint8(255*array)
    else:
        # Normalize array to the range 0-255
        normalized_array = 255 * (array - min_val) / (max_val - min_val)
        # Convert to uint8 type
        normalized_array = np.uint8(normalized_array)

    if RGB:
        # Apply the colormap
        color_image = cv2.applyColorMap(normalized_array, colormap)
        return color_image
    else:
        return normalized_array


def create_video_from_arrays(array_3D, output_filename, fps=20, RGB=False, labels=None):
    """
    Create a video from a list of 2D frames.
    
    :param array_list: List of 2D arrays (grayscale images) to be written as frames to the video.
    :param output_filename: The output file path (e.g., 'output_video.avi').
    :param fps: Frames per second for the video.
    :param RGB: if you want to add color to the video.
    :param labels: a list of labels, one for each frame, to be added as text in the video. If None, no text is written.
    """
    # Get the shape of the arrays (assuming all arrays have the same shape)
    timesteps, height, width = array_3D.shape

    # Define the codec and create VideoWriter object (using XVID codec for .avi file)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (width, height), isColor=False)

    # Iterate through each array and write to video
    for t in range(timesteps):
        # Convert the array to a format suitable for VideoWriter
        # Ensure the array is in uint8 format (0-255 pixel values)
        array = normalize_array_to_image(array_3D[t], RGB=RGB)
        frame = array

        if labels is not None:
            # Add the label text in the top right corner
            label = labels[t]
            position = (width - 170, 20)  # Position near the top-right corner
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            color = (255, 255, 255) if RGB else (255)  # White text for grayscale or RGB
            thickness = 2

            # Add the text to the frame
            cv2.putText(frame, str(label), position, font, font_scale, color, thickness)

        # Write the frame
        video_writer.write(frame)

        # if t > 1000:
        #     break

    # Release the VideoWriter
    video_writer.release()


def plot_patched_data_mean_intensity(frame,
                patch_size=16,
                cmap=plt.cm.Blues):
    """
    This function divides the image in patches, averages them and plots
    a matrix with these values.
    """

    # patch image
    height, width = frame.shape
    h_patches = int(height//patch_size)
    w_patches = int(width//patch_size)
    patch_mean_values = np.zeros((h_patches, w_patches))
    for i in range(0, height, patch_size):
        for j in range(0, width, patch_size):
            patch_values = frame[i: i+patch_size, j: j+patch_size]
            patch_mean_values[i//patch_size, j//patch_size] = patch_values.flatten().mean()

    plt.figure(figsize=(10, 10), dpi=100)

    im = plt.imshow(patch_mean_values, interpolation='nearest', cmap=cmap)

    xtick_marks = np.arange(patch_mean_values.shape[1])
    plt.xticks(xtick_marks, xtick_marks, rotation=45)
    ytick_marks = np.arange(patch_mean_values.shape[0]) #height
    plt.yticks(ytick_marks, ytick_marks)

    thresh = patch_mean_values.max() / 2.
    for i, j in itertools.product(range(patch_mean_values.shape[0]), range(patch_mean_values.shape[1])):
        plt.text(j, i, round(patch_mean_values[i, j],2),
                 horizontalalignment="center",
                 color="white" if patch_mean_values[i, j] > thresh else "black")

    plt.tight_layout()
    #plt.ylabel('Word')
    #plt.xlabel('Word')

    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)






# STIMULI VISUALIZATION

def create_stimuli_gif_wGT(trajectory, filename, folder_path="videos", diagonals=True):
    '''
    Create a gif video of the stimuli fish trajectory.

    trajectory (numpy array): (timesteps, 3), where the first to values are the x,y coordinates
        (preferably, relative to the brain data's fish) and the last one is the class index.
    filename (str): filename you want to give to the video.
    folder_path (str): folder to store de video
    diagonals (bool): If False, adds lines to divide the plot into four quadrants. If True,
        adds diagonal lines to divide the plot according to the central fish's vision field.
    '''
    # Normalize the external values to the range [0, 1]
    norm = mcolors.Normalize(vmin=0, vmax=3)
    cmap = plt.get_cmap('RdYlBu')  # Choose a colormap

    timesteps = trajectory.shape[0]
    radius = np.max(np.abs(trajectory[:, :2]))
    labels = trajectory[:, -1]

    # Set up the figure and axis
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-radius * 1.1, radius * 1.1)
    ax.set_ylim(-radius * 1.1, radius * 1.1)

    # Plot the center of the arena (assuming it's at (0, 0))
    center_marker, = ax.plot(0, 0, 'rx', lw=5, label='Center of Arena')

    line = ax.scatter([], [], s=10, label='Fish Trajectory')  # Initial color set to blue
    
    # Add lines to divide the plot into the four classes
    if diagonals: # 4 classes based on fish vision field
        ax.axhline(0, color='black', lw=0.7, linestyle="--")  # Horizontal line (X-axis)
        x_diag = np.linspace(0, radius*1.1, int(radius*1.1))
        ax.plot(x_diag, x_diag, color="blue", lw=0.7, linestyle="--")
        ax.plot(x_diag, -x_diag, color="blue", lw=0.7, linestyle="--")
    else:
        # Add lines to divide the plot into four quadrants
        ax.axhline(0, color='black', lw=1)  # Horizontal line (X-axis)
        ax.axvline(0, color='black', lw=1)  # Vertical line (Y-axis)

    # Animation function: this will be called for each frame of the animation
    def animate(i):
        # Update the scatter points up to the current time step
        line.set_offsets(trajectory[:i+1, :2])
        # Update colors based on the y-values
        line.set_facecolor(cmap(norm(labels[:i+1])))  # Set color array for scatter plot
        return line,

    # Create the animation: interval controls the speed (in milliseconds)
    anim = FuncAnimation(fig, animate, frames=timesteps, interval=0.001, blit=True)

    # Show the plot with the animation
    plt.legend(loc='upper left')
    plt.show()

    # Save the animation as an AVI file using the ffmpeg writer
    video_file = f'{folder_path}/{filename}.gif'
    anim.save(video_file, writer='ffmpeg', fps=500)

    # Display the saved video in the notebook
    #Video(video_file)  # This will display the video in a notebook cell in VS Code

    return anim





'''
        class_0_indices = (train_y == 0).nonzero(as_tuple=True)[0]
        class_1_indices = (train_y == 1).nonzero(as_tuple=True)[0]

        # Here, I know class 1 is more frequent than 0; TODO: generalize this
        # Upsample class 0 to match class 1
        num_class_1 = len(class_1_indices)
        class_0_upsampled_indices = class_0_indices[torch.randint(0, len(class_0_indices), (num_class_1,))]

        # Combine indices
        balanced_indices = torch.cat((class_1_indices, class_0_upsampled_indices))

        # Create balanced training set
        train_data_balanced = train_data[balanced_indices] # it's basically repeating sime indexes of class 0
        train_y_balanced = train_y[balanced_indices]

        # Shuffle the balanced training data and labels together
        shuffle_indices = torch.randperm(len(train_data_balanced))
        train_data = train_data_balanced[shuffle_indices]
        train_y = train_y_balanced[shuffle_indices]

        del train_data_balanced, train_y_balanced, shuffle_indices, balanced_indices, class_0_upsampled_indices, class_0_indices, class_1_indices, num_class_1

'''