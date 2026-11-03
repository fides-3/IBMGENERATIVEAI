import torchtext
import pandas as pd
from torch.utils.data import Dataset,DataLoader
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from torchtext.datasets import multi30k,Multi30k
from typing import Iterable,List
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from torchdata.datapipes.iter import IterableWrapper,Mapper
import torchtext
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

sentences=[
    "If you want to know what a man's like, take a good look at how he treats his inferiors, not his equals.",
    "Fame's a fickle friend,Harry",
    "It is our choices, Harry, that show what we truly are, far more than our abilities.",
    "Soon we must all face the choice between what is right and what is easy",
    "Youth can not know how age thinks and feels.But  old men are guilty if they forget what it was to be young.",
    "You are awesome!"

]
# it inherits from Pytorchs Dataset class, which is a standard way to represent datasets in PyTorch. The CustomDataset class takes a list of sentences as input and implements the required methods __len__ and __getitem__. The __len__ method returns the number of sentences in the dataset, while the __getitem__ method returns a specific sentence based on the provided index.

# Define a custom dataset
# this is a constructor and runs when you create  an instance of a class
class CustomDataset(Dataset):
    def __init__(self,sentences):
        # Stores the sentences inside the dataset object.
        # Here, self.sentences refers to the data stored in this particular dataset.
        self.sentences=sentences

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self,idx):
        return self.sentences[idx]


# create an instance of your custom dataset
custom_dataset=CustomDataset(sentences)

# Define batch size
batch_size=2

# create a dataloader
dataloader=DataLoader(custom_dataset,batch_size=batch_size,shuffle=True)

# Iterate through the DataLoader 
for batch in dataloader:
    print(batch)