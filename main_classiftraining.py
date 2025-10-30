import torch
from torch.utils.data import DataLoader
import os
import logging
from sklearn.model_selection import train_test_split

from utils import balance_dataset
from model import ClassifViT
from dataloader import ClassifIDataset
from train_eval import ClassifTraining


params = {
    "D_MODEL": 64,
    "HEADS": 4,
    # print(D_MODEL / HEADS)
    "L": 1,
    "FF": 128,
    "p": 0,
    "patch_size": 8,
    "num_classes": 4,
    "stimuli_dataset": "stimuli_FLFRBLBR_labels_wtraj",
    "pretrain_weights": "results/pretrained_model/weights/best_model.pth",
    # Training
    "val_size": 0.2,
    "balance_data": True,
    "BATCH_SIZE": 64,
    "lr": 0.001,
    "betas": (0.9, 0.98),
    "eps": 1e-9,
    "weight_decay": 0.0,
    "scheduler": False,
    "step_size": None, #150, # 10,
    "gamma": None, #0.1, #0.1,
    "early_stop_patience": 20,
    "min_delta": 0,
    "epochs": 300,
}

seed_value = 42
torch.manual_seed(seed_value)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_dir = os.getcwd()
LOG_FILENAME = r"training.log"
model_name = "4classes_pretrained_balanced" # "SingleMaskedImage_wval_ConsecMasking"
max_class = 1 #front_right

if __name__ == "__main__":
    # config log
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file

    data_path = os.path.join(base_dir, "torchdata/normalized_per_frame_data.pt")
    labels_path = os.path.join(base_dir, "torchdata/{}.pt".format(params["stimuli_dataset"]))
    dataset = torch.load(data_path, weights_only=True)
    labels = torch.load(labels_path, weights_only=True)
    if labels.dim() > 1:
        labels = labels[:, -1]
        
    # split
    train_data, val_data, train_y, val_y = train_test_split(
        dataset, labels, test_size=params["val_size"], random_state=42, shuffle=True, stratify=labels #maintains the same % that exists in the full dataset in each subset
    )

    if params["balance_data"]: #balancing train dataset by UPSAMPLING, if dataset is imabalanced
        train_data, train_y = balance_dataset(train_data, train_y, params["num_classes"], max_class)

    train_dataset = ClassifIDataset(
        train_data,
        train_y,
        params["patch_size"],
        normalize=False,
    )

    val_dataset = ClassifIDataset(
        val_data,
        val_y,
        params["patch_size"],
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

    model = ClassifViT(
        d_model=params["D_MODEL"],
        patch_dim=params["patch_size"] ** 2,
        num_patches=num_patches,
        num_layers=params["L"],
        num_heads=params["HEADS"],
        ff_hidden_size=params["FF"],
        att_dropout_rate=params["p"],
        dropout_rate=params["p"],
        standard1Dpe=True,
        class_token=True,
        num_classes=params["num_classes"],
        pretrain_weights= None if params["pretrain_weights"] is None else os.path.join(base_dir,params["pretrain_weights"])
    )
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        betas=params["betas"],
        eps=params["eps"],
        weight_decay=params["weight_decay"],
    )

    training = ClassifTraining(
        model,
        model_name=model_name,
        optimizer=optimizer,
        scheduler=params["scheduler"],
        step_size=params["step_size"],
        gamma=params["gamma"],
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
        checkpoint_metric="val_Loss",
        save_plots=True,
    )

    # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
    logger.removeHandler(fh)
    fh.close()
    logger.removeHandler(ch)
    ch.close()
