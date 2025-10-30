import torch
from torch.utils.data import DataLoader
import os
import logging
from sklearn.model_selection import train_test_split

# import torch.nn as nn
# import matplotlib.pyplot as plt

from model import ViTransformer
from dataloader import MaskedIMDataset
from train_eval import MaskedIMTraining

params = {
    "D_MODEL": 64,
    "HEADS": 4,
    # print(D_MODEL / HEADS)
    "L": 1,
    "FF": 128,
    "p": 0,
    "patch_size": 8,
    # Training
    "val_size": 0.1,
    "BATCH_SIZE": 32,
    "lr": 0.001,
    "betas": (0.9, 0.98),
    "eps": 1e-9,
    "weight_decay": 0.0,
    "epochs": 50,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_dir = os.getcwd()
LOG_FILENAME = r"training.log"
model_name = "test" # "SingleMaskedImage_wval_ConsecMasking"

if __name__ == "__main__":
    # config log
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file

    data_path = os.path.join(base_dir, "torchdata/normalized_per_frame_data.pt")
    dataset = torch.load(data_path, weights_only=True)
    # split
    train_data, val_data = train_test_split(
        dataset, test_size=params["val_size"], random_state=42
    )

    train_dataset = MaskedIMDataset(
        train_data,
        params["patch_size"],
        BG_value=0.3,
        masking_percentage=0.05,
        consecutive_masking=True,
        normalize=False,
    )

    # save_masks_dir = os.path.join(base_dir, "consec_masks")
    # os.makedirs(save_masks_dir, exist_ok=True)
    # unpactch_it = nn.Fold(output_size=(256, 512), kernel_size=(8, 8), stride=(8, 8))
    # for i in range(10):
    #     frame_masked, _, _ =train_dataset.__getitem__(i)
    #     predicted_full_img = unpactch_it(frame_masked.transpose(0,1).unsqueeze(0)).squeeze(0).squeeze(0)
    #     plt.imshow(predicted_full_img.cpu().numpy(), cmap="inferno")
    #     plt.savefig(os.path.join(save_masks_dir, f"masked{i}.png"))
    #     plt.close()

    val_dataset = MaskedIMDataset(
        val_data,
        params["patch_size"],
        BG_value=0.3,
        masking_percentage=0.05,
        consecutive_masking=True,
        normalize=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=params["BATCH_SIZE"],
        shuffle=True,
    )
    val_loader = DataLoader(val_dataset, batch_size=params["BATCH_SIZE"], shuffle=True)
    del train_data, val_data, dataset

    num_patches = train_dataset.__seqlen__()

    model = ViTransformer(
        d_model=params["D_MODEL"],
        patch_dim=params["patch_size"] ** 2,
        num_patches=num_patches,
        num_layers=params["L"],
        num_heads=params["HEADS"],
        ff_hidden_size=params["FF"],
        att_dropout_rate=params["p"],
        dropout_rate=params["p"],
        standard1Dpe=True,
    )
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        betas=params["betas"],
        eps=params["eps"],
        weight_decay=params["weight_decay"],
    )

    training = MaskedIMTraining(
        model,
        model_name=model_name,
        optimizer=optimizer,
        scheduler=False,
        step_size=5,
        gamma=0.1,
        base_path=os.path.join(base_dir, "results/"),
        debug=False,  # save weights 10 in 10 epochs
    )

    # config logger
    logger = logging.getLogger("")
    logger.setLevel(logging.DEBUG)
    logger.propagate = 0

    # Format for our loglines
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    # Setup console logging
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    # Setup file logging as well
    # create file handler which logs even debug messages
    fh = logging.FileHandler(
        os.path.join(os.path.join(base_dir, f"results/{model_name}"), LOG_FILENAME)
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    for k, v in params.items():
        logger.info(f"{k}: {str(v)}")

    logger.info(training.print_parameters())

    training.train(
        params["epochs"],
        train_loader,
        valid_loader=val_loader,
        checkpoint_metric="train_Loss",
        save_plots=True,
    )

    # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
    logger.removeHandler(fh)
    fh.close()
    logger.removeHandler(ch)
    ch.close()
