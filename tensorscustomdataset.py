# The data set consists of a list of sentences, and your goal is to preprocess these sentences, tokenize them, and convert them into tensors of token indices for use in NLP models. Let's break down the code step by step.

import torch
import pandas as pd
from torch.utils.data import Dataset,DataLoader
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from typing import Iterable,List
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

import torchtext
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

sentences = [
    "If you want to know what a man's like, take a good look at how he treats his inferiors, not his equals.",
    "Fame's a fickle friend, Harry.",
    "It is our choices, Harry, that show what we truly are, far more than our abilities.",
    "Soon we must all face the choice between what is right and what is easy.",
    "Youth can not know how age thinks and feels. But old men are guilty if they forget what it was to be young.",
    "You are awesome!"
]

# define custom dataset class
class CustomDataset(Dataset):
    def __init__(self,sentences,tokenizer,vocab):
        self.sentences=sentences
        self.tokenizer=tokenizer
        self.vocab=vocab

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self,idx):

        # self.sentences[idx]: Retrieves the sentence at the specified index.
        # self.tokenizer(): Takes that sentence and splits it into smaller units called tokens.
        # tokens: Stores the resulting tokens.This line below performs tokenization

        tokens=self.tokenizer(self.sentences[idx])

        # This line converts each token into a numerical index using your vocabulary.
        # self.vocab[token]:looks up the numerical index of each token 
        # "For every token in the tokens list, find its numerical index in the vocabulary and put that index into a new list."
        tensor_indices=[self.vocab[token] for token in tokens]

        # This converts the list of numerical indices into a PyTorch tensor.
        return torch.tensor(tensor_indices)

    
# tokenizer
tokenizer=get_tokenizer("basic_english")

# build vocabulary
vocab=build_vocab_from_iterator(map(tokenizer,sentences))


# instance of thr custom dataset
custom_dataset=CustomDataset(sentences,tokenizer,vocab)

print("Custom Dataset Length:",len(custom_dataset))
print ("Sample Items:")
for i in range (6):
    sample_item=custom_dataset[i]
    print(f"Item{i+1}:{sample_item}")

batch_size=2
# dataloader=DataLoader(custom_dataset,batch_size=batch_size,shuffle=True)

# # itrerate through the dataloader
# for batch in dataloader:
#     print(batch)


# You will encounter an error when attempting to create batches for the tensors. This error arises because the tensor batches have unequal lengths. The data loader is using the default collate function

# its purpose is to pad sequences within a batch to have equal lengths, which is a common preprocessing step in NLP tasks.

# create a custom collate function

def collate_fn(batch):
    padded_batch=pad_sequence(batch,batch_first=True,padding_value=0)
    return padded_batch


# create a data loader with the custom collate function
dataloader=DataLoader(custom_dataset,batch_size=batch_size,collate_fn=collate_fn)

# Iterate through the dataloader
for batch in dataloader:
    for row in batch:
        for idx in row:
            words=[vocab.get_itos()[idx] for idx in row ]
        print(words)    


