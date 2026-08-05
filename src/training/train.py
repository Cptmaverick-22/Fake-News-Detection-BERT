"""
BERT Fine-tuning pipeline for Fake News Detection
"""

import os
import random

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader

from sklearn.model_selection import train_test_split

from transformers import get_linear_schedule_with_warmup


from training.config import (
    DATA_PATH,
    MODEL_DIR,
    TRAIN_BATCH_SIZE,
    VALID_BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    TEST_SIZE,
    RANDOM_STATE,
    DEVICE
)

from model.dataset import FakeNewsDataset
from model.bert_classifier import BertClassifier
from tokenizer.bert_tokenizer import load_tokenizer


def set_seed(seed=42):
    """
    Ensure reproducible experiments.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data():
    """
    Load dataset from CSV file.
    """

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Dataset size:", df.shape)

    return df


def split_data(df):
    """
    Split dataset into training and validation sets.
    """

    train_df, val_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))

    return train_df, val_df


def create_dataloaders(train_df, val_df):
    """
    Create PyTorch dataloaders.
    """

    print("Loading tokenizer...")

    tokenizer = load_tokenizer()

    print("Creating datasets...")

    train_dataset = FakeNewsDataset(
        dataframe=train_df,
        tokenizer=tokenizer
    )

    val_dataset = FakeNewsDataset(
        dataframe=val_df,
        tokenizer=tokenizer
    )

    print("Training dataset:", len(train_dataset))
    print("Validation dataset:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=VALID_BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader, tokenizer


def initialize_model():
    """
    Initialize BERT classifier model.
    """

    print("Initializing BERT model...")

    model = BertClassifier(
        num_classes=2
    )

    model.to(DEVICE)

    print("Model loaded on:", DEVICE)

    return model


def create_optimizer(model):
    """
    Create AdamW optimizer.
    """

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    return optimizer


def create_scheduler(optimizer, train_loader):
    """
    Create learning rate scheduler.
    """

    total_steps = (
        len(train_loader) *
        EPOCHS
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )

    return scheduler


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    scheduler,
    device
):
    """
    Train model for one epoch.
    """

    model.train()

    total_loss = 0
    correct_predictions = 0
    total_samples = 0

    loss_function = CrossEntropyLoss()

    progress_bar = tqdm(
        data_loader,
        desc="Training"
    )

    for batch in progress_bar:

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["label"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        loss = loss_function(
            outputs,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        scheduler.step()

        total_loss += loss.item()

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

        progress_bar.set_postfix(
            loss=loss.item()
        )

    accuracy = (
        correct_predictions /
        total_samples
    )

    average_loss = (
        total_loss /
        len(data_loader)
    )

    return average_loss, accuracy


def evaluate(
    model,
    data_loader,
    device
):
    """
    Evaluate model on validation data.
    """

    model.eval()

    total_loss = 0
    correct_predictions = 0
    total_samples = 0

    loss_function = CrossEntropyLoss()

    with torch.no_grad():

        for batch in tqdm(
            data_loader,
            desc="Validation"
        ):

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = loss_function(
                outputs,
                labels
            )

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    accuracy = (
        correct_predictions /
        total_samples
    )

    average_loss = (
        total_loss /
        len(data_loader)
    )

    return average_loss, accuracy

def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    device
):

    best_accuracy = 0


    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }


    for epoch in range(EPOCHS):

        print(
            f"\nEpoch {epoch+1}/{EPOCHS}"
        )


        print("-" * 40)


        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device
        )


        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            device
        )


        print(
            f"Train Loss: {train_loss:.4f}"
        )

        print(
            f"Train Accuracy: {train_accuracy:.4f}"
        )


        print(
            f"Validation Loss: {val_loss:.4f}"
        )

        print(
            f"Validation Accuracy: {val_accuracy:.4f}"
        )


        history["train_loss"].append(
            train_loss
        )

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_accuracy"].append(
            val_accuracy
        )


        # Save best model

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy


            torch.save(
                model.state_dict(),
                os.path.join(
                    MODEL_DIR,
                    "best_model.pt"
                )
            )


            print(
                "Best model saved!"
            )


    return history


def run_training():

    set_seed()


    df = load_data()


    train_df, val_df = split_data(
        df
    )


    train_loader, val_loader, tokenizer = create_dataloaders(
        train_df,
        val_df
    )


    model = initialize_model()


    optimizer = create_optimizer(
        model
    )


    scheduler = create_scheduler(
        optimizer,
        train_loader
    )


    history = train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        DEVICE
    )


    return history