import torch
import torch.nn as nn
from torch.utils.data import Dataset
import random
import copy


class MaskedIMDataset(Dataset):
    def __init__(
        self,
        frames,
        patch_size,
        BG_value=0.15,
        masking_percentage=0.15,
        consecutive_masking=False,
        normalize=False,
    ):  # times, regions,
        """ """

        self.frames = frames  # torch.load(frames_path, weights_only=True) # (timesteps, height, width)
        self.timesteps, self.height, self.width = self.frames.shape
        self.patch_size = patch_size
        self.num_patches = [self.height // patch_size, self.width // patch_size]

        self.patch_it = nn.Unfold(
            kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size)
        )
        # self.unpatch_it = nn.Fold(output_size=(self.height, self.width), kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size))
        # transpose patched frame first : (1, num_patches, patch_dim) -> (1, patch_dim, num_patches)

        self.apply_normalization = normalize
        self.consecutive_masking = consecutive_masking

        self.BG_value = BG_value  # th to mask only foreground tokens
        self.masking_percentage = (
            masking_percentage  # how many foreground tokens to mask
        )
        self.patch_template = torch.arange(
            self.num_patches[0] * self.num_patches[1], dtype=torch.long
        ).view(
            self.num_patches[0], self.num_patches[1]
        )  # template of the ordered 2d disposition of the patches.
        # unfold patches image in order from left to right, then top to bottom. So, each cell value in this
        # template corresponds to the id of the pacth in the flattened patched frame (model's input)
        # we need this if we opt by consecutive patch masking
        self.mask_token = (
            torch.ones(1, int(patch_size * patch_size)) * -1
        )  # all -1 values

    def __seqlen__(self):
        return int(self.num_patches[0] * self.num_patches[1])

    def __len__(self):
        """
        Returns the total number of items in the dataset.
        """
        return self.timesteps

    def normalize(self, frame):
        # normalize per frame between 0 and 1
        return (frame - frame.min()) / (frame.max() - frame.min())

    def __getitem__(self, timestep_idx):
        """
        Retrieves the item at the specified index and its previous timesteps
        :param idx: The index of the item.
        """
        frame = self.frames[timestep_idx]
        if self.apply_normalization:
            frame = self.normalize(frame)

        frame = self.patching(frame)  # (num_patches, patch_dim)
        if self.consecutive_masking:
            frame_masked, mask_indices = self.apply_bert_2Dconsecmasking(
                frame
            )  # (num_patches, patch_dim)
        else:
            frame_masked, mask_indices = self.apply_bert_masking(
                frame
            )  # (num_patches, patch_dim)

        if torch.all(mask_indices == 1):
            print("NO MASK INDICES for ix ", timestep_idx)
            print(frame.shape)

        return (
            frame_masked,
            mask_indices,
            frame,
        )  # input, masked patch ids, output labels

    def patching(self, frame):
        """
        frame (torch): shape = (height, width)
        """
        patched_frame = self.patch_it(frame.unsqueeze(0).unsqueeze(0)).transpose(
            1, 2
        )  # (1, 1*patch_dim, num_patches) --> (1, num_patches, patch_dim)
        # patches orders from left to right, top to bottom
        return patched_frame.squeeze(0)

    def apply_bert_masking(self, frame):
        """
        Apply BERT-style masking to 15% of the input tensor.

        Args:
            input_tensor: Tensor of shape (NUM_REGIONS * TIME_STEPS, ) where N is the total number of tokens.

        Returns:
            Tensor with BERT-style masking applied.
        """
        frame_data = copy.deepcopy(frame)  # torch.copy()
        num_tokens, patch_dim = frame.shape

        # Step 1: Randomly select 15% of the patch indices to mask from the ones that are not background
        patch_mean_values = frame.mean(1)  # (num_patches,)
        fg_pacth_indices = torch.where(patch_mean_values > self.BG_value)[0]
        num_mask = int(
            fg_pacth_indices.shape[0] * self.masking_percentage
        )  # Select 15% of the FG patches to be masked in a sequence
        mask_indices = random.sample(sorted(fg_pacth_indices), num_mask)
        mask_indices = torch.tensor(mask_indices)

        mask_token_idxs = torch.ones(num_tokens)  # num_tokens = num_patches

        # Step 2: Apply the BERT-style masking
        for idx in mask_indices:
            mask_token_idxs[idx] = 0
            rand = random.random()
            if rand < 0.8:
                # 80% of the time, replace with the [MASK] token
                frame_data[idx] = self.mask_token
                # mask_token_idxs[idx] = 0
            elif rand < 0.9:
                # 10% of the time, replace with a random token
                # Returns a tensor filled with random numbers from a uniform distribution on the interval [0,1)[0,1)
                frame_data[idx] = torch.rand(1, patch_dim)
            else:
                # 10% of the time, leave the token unchanged (no action needed)
                pass

        return frame_data, mask_token_idxs

    def get_neighborhood(self, patch_id):
        """
        Gets 8 neighborhood in the 2D patched image for the input pacth_id
        """
        i, j = torch.where(self.patch_template == patch_id)
        rows, cols = self.num_patches[0], self.num_patches[1]

        # Compute the range of indices for slicing
        row_start = max(0, i - 1)
        row_end = min(rows, i + 2)
        col_start = max(0, j - 1)
        col_end = min(cols, j + 2)

        # Extract the 3x3 region around the (i, j) cell
        neighborhood = self.patch_template[row_start:row_end, col_start:col_end]

        # Flatten the 3x3 block and remove the center cell
        return neighborhood.flatten()

    def apply_bert_2Dconsecmasking(self, frame):
        """
        Apply BERT-style masking to 10% of the input tensor.
        But, half of the times it maskes a token (either with random  values or with the masked token value), it
        masks also its neighbours in the 2D image

        Args:
            input_tensor: Tensor of shape (NUM_REGIONS * TIME_STEPS, ) where N is the total number of tokens.

        Returns:
            Tensor with BERT-style masking applied.
        """
        frame_data = copy.deepcopy(frame)  # torch.copy()
        num_tokens, patch_dim = frame.shape

        # Step 1: Randomly select 10% of the patch indices to mask from the ones that are not background
        patch_mean_values = frame.mean(1)  # (num_patches,)
        fg_pacth_indices = torch.where(patch_mean_values > self.BG_value)[0]
        num_mask = int(
            fg_pacth_indices.shape[0] * self.masking_percentage
        )  # Select 10% of the FG patches to be masked in a sequence
        #print(fg_pacth_indices.shape[0])
        mask_indices = random.sample(sorted(fg_pacth_indices), num_mask)
        mask_indices = torch.tensor(mask_indices)

        mask_token_idxs = torch.ones(num_tokens)  # num_tokens = num_patches

        # Step 2: Apply the BERT-style masking
        for idx in mask_indices:
            mask_token_idxs[idx] = 0
            rand = random.random()
            if rand < 0.8:
                # 80% of the time, replace with the [MASK] token
                if rand < 0.4:
                    frame_data[idx] = self.mask_token
                    # mask_token_idxs[idx] = 0
                else:
                    # half of 80% of the times it masks consecutive tokens
                    neighborhood = self.get_neighborhood(idx)
                    frame_data[neighborhood] = self.mask_token.expand(
                        neighborhood.shape[0], -1
                    )
                    mask_token_idxs[neighborhood] = torch.zeros(neighborhood.shape[0])
            elif rand < 0.9:
                # 10% of the time, replace with a random token
                # Returns a tensor filled with random numbers from a uniform distribution on the interval [0,1)[0,1)
                if rand < 0.45:
                    frame_data[idx] = torch.rand(1, patch_dim)
                else:
                    # half of 80% of the times it masks consecutive tokens
                    neighborhood = self.get_neighborhood(idx)
                    frame_data[neighborhood] = torch.rand(
                        neighborhood.shape[0], patch_dim
                    )
                    mask_token_idxs[neighborhood] = torch.zeros(neighborhood.shape[0])
            else:
                # 10% of the time, leave the token unchanged (no action needed)
                pass

        return frame_data, mask_token_idxs



class ClassifIDataset(Dataset):
    def __init__(
        self,
        frames,
        labels,
        patch_size,
        normalize=False,
    ): 
        """ """
        self.frames = frames  # torch.load(frames_path, weights_only=True) # (timesteps, height, width)
        self.labels = labels # (timesteps,)
        self.timesteps, self.height, self.width = self.frames.shape
        self.patch_size = patch_size
        self.num_patches = [self.height // patch_size, self.width // patch_size]

        self.patch_it = nn.Unfold(
            kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size)
        )
        # self.unpatch_it = nn.Fold(output_size=(self.height, self.width), kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size))
        # transpose patched frame first : (1, num_patches, patch_dim) -> (1, patch_dim, num_patches)

        self.apply_normalization = normalize

    def __seqlen__(self):
        return int(self.num_patches[0] * self.num_patches[1])

    def __len__(self):
        """
        Returns the total number of items in the dataset.
        """
        return self.timesteps

    def normalize(self, frame):
        # normalize per frame between 0 and 1
        return (frame - frame.min()) / (frame.max() - frame.min())

    def __getitem__(self, timestep_idx):
        """
        Retrieves the item at the specified index and its previous timesteps
        :param idx: The index of the item.
        """
        frame = self.frames[timestep_idx]
        if self.apply_normalization:
            frame = self.normalize(frame)
        frame = self.patching(frame)  # (num_patches, patch_dim)

        # if self.labels.dim() > 1: #saved labels with trajectory, shape=(timesteps, 3)
        #     y = self.labels[timestep_idx, -1].long()
        # else:
        y = self.labels[timestep_idx]
        return (
            frame,
            y.long()
        )  # input, output labels

    def patching(self, frame):
        """
        frame (torch): shape = (height, width)
        """
        patched_frame = self.patch_it(frame.unsqueeze(0).unsqueeze(0)).transpose(
            1, 2
        )  # (1, 1*patch_dim, num_patches) --> (1, num_patches, patch_dim)
        # patches orders from left to right, top to bottom
        return patched_frame.squeeze(0)
    



'''
class MaskedLMDataset(Dataset):
    def __init__(self, tokens, num_regions=10, history=5):  # times, regions,
        """ """
        self.dim = tokens.size(-1)
        self.num_regions = num_regions
        self.history = history

        ## to normalize the whole dataset between 0 and 1
        ## ATTENTION: normalizing per dimension
        self.min_value, _ = tokens.view(-1, self.dim).min(0)
        self.max_value, _ = tokens.view(-1, self.dim).max(0)

        self.tokens = self.normalize(tokens)  # (timesteps, num_regions, 3)
        # self.times = times
        # self.regions = regions

        del tokens
        ## Masking
        self.mask_token = (
            torch.ones(1, self.dim) * -1
        )  # all -1 values (out of the normalized range)
        ## TODO: one can make the random tokens attributed in masking learnable
        # Initialize a random token embedding space to simulate "random token replacement" as BERT does
        # self.random_token_space = nn.Parameter(torch.randn(100, 3))  # 100 possible random tokens (for example)

    def __len__(self):
        """
        Returns the total number of items in the dataset.
        """
        return self.tokens.size(0) - self.history

    def normalize(self, tokens):
        return (tokens - self.min_value) / (self.max_value - self.min_value)

    def __getitem__(self, timestep_idx):
        """
        Retrieves the item at the specified index and its previous timesteps
        :param idx: The index of the item.
        """
        tokens = torch.cat(
            [
                self.tokens[timestep_idx : self.history + timestep_idx, r, :]
                for r in range(self.num_regions)
            ],
            axis=0,
        )  # (self.history*self.num_regions, 3)

        if tokens.shape[0] < self.history * self.num_regions:
            print("FUCK ", timestep_idx)

        # print(tokens.shape)
        # tokens = (
        #     self.tokens[:, timestep_idx : self.history + timestep_idx, :]
        #     .contiguous()
        #     .view(-1, self.dim)
        # )
        # times_ids = self.times[timestep_idx: self.history+timestep_idx] #(self.history*self.num_regions, )
        # region_ids = self.regions[timestep_idx: self.history+timestep_idx] #(self.history*self.num_regions, )

        # tokens = self.normalize(tokens)
        tokens_masked, mask_indices = self.apply_bert_masking(tokens)

        if torch.all(mask_indices == 1):
            print("NO MASK INDICES for ix ", timestep_idx)
            print(tokens.shape)

        return tokens_masked, mask_indices, tokens

    def apply_bert_masking(self, tokens):
        """
        Apply BERT-style masking to 15% of the input tensor.

        Args:
            input_tensor: Tensor of shape (NUM_REGIONS * TIME_STEPS, ) where N is the total number of tokens.

        Returns:
            Tensor with BERT-style masking applied.
        """
        tokens_data = copy.deepcopy(tokens)  # torch.copy()
        num_tokens = tokens_data.size(0)
        num_mask = int(
            num_tokens * 0.15
        )  # Select 15% of the tokens to be masked in a sequence

        # Step 1: Randomly select 15% of the indices to mask, avoiding consecutive indices
        # mask_indices = set()
        # while len(mask_indices) < num_mask:
        #     candidate_index = random.randint(0, num_tokens - 1)

        #     # Avoid selecting consecutive indices
        #     if candidate_index - 1 not in mask_indices and candidate_index + 1 not in mask_indices:
        #         mask_indices.add(candidate_index)

        # mask_indices = torch.tensor(list(mask_indices), dtype=torch.long)

        # Step 1: Randomly select 15% of the indices to mask
        mask_indices = random.sample(range(num_tokens), num_mask)
        mask_indices = torch.tensor(mask_indices)

        mask_token_idxs = torch.ones(num_tokens)

        # Step 2: Apply the BERT-style masking
        for idx in mask_indices:
            mask_token_idxs[idx] = 0
            rand = random.random()
            if rand < 0.8:
                # 80% of the time, replace with the [MASK] token
                tokens_data[idx] = self.mask_token
                # mask_token_idxs[idx] = 0
            elif rand < 0.9:
                # 10% of the time, replace with a random token
                # Returns a tensor filled with random numbers from a uniform distribution on the interval [0,1)[0,1)
                tokens_data[idx] = torch.rand(1, self.dim)
            else:
                # 10% of the time, leave the token unchanged (no action needed)
                pass

        return tokens_data, mask_token_idxs

'''