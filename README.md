This repo has code for a simple Vision Transformer pre-trained on 2D images of zebrafish brain activity and later finetuned to classify each of these images according to the stimuli (if a neighbour fish is on the right, left, front or back of the target fish). It also has code to analyse/visualize the model's attention weights.



Open a terminal and run the following:

1. Clone the repo:
> git clone https://gitlab.com/polavieja_lab/private/brain2stimuli.git

2. Set up a conda environment with all the needed requirements:
> conda env create -f fish_transformer.yml



Now you can start playing with the code. 

Here's a description of the **python notebooks**:

* HandlingAntoniaData: just an introduction to Antonia's data.

* evaluate_pretrainedmodel: evaluates performance of the pre-trained model.

* evaluate_4classifmodel: evaluates performance of teh classification one (finetuned model). Functions to plot transformer's attention as an attempt to interpret the model (e.g: where's the model looking at (in the brain image) when it predicts that the stimuli fish is on the left?)




Here's a description of the **python files**:

* torchdata: folder with the antonia's data already preprocessed to train the model (only from one experiment).
    - normalized_per_frame_data: 12000 frames of zebrafish brain imaging data, each normalized between 0 and 1. Shape of each frame = (256, 512).
    - stimuli data files have 12000 rows with 3 values each: the x,y coordinate of the stimuli fish and the corresponfing class index:
        > [0, 1, 2, 3] for the FLFRBLBR (for front/back-left/right classification task); 
        > [0, 1] for the LR (for left or right classification task).
    - README.md has more information about the labels dataset (composition,...).

* results: folder where the trained models are saved, including weights, training plots and also evaluation results.

* main: pyhton file that trains the pre-traine model for a self-supervised task (no need for external labels, just uses the brain data): Image Masking task.

* main_classiftraining: trains a model for the classification task. Here, you can set the *model_name* (it would be teh folder inside *results*) and  **hyperparameters** for your model including number of classes to predict, if you want to initialize it with the pre-trained model's weights, optimizer,...

* model: the different model architectures. They all use a transformer as an encoder (calls it from transformer.py), but differ in the final layer (task layer and loss).

* dataloader: dataset classes for both pre-training task (MaskedIMDataset) and classification one (ClassifIDataset). Dataset can be stored (and preprocessed, if needed) here. From here, samples are called to make the batches for training.

* train_eval: functions to train and eval your model.

* metrics: metrics class called during training for the classification model (accuracy, precision, recall, F1-score).

* utils: functions for balancing the classes in training data, normalize and visualize antonia's data (brain data and stimuli data).

