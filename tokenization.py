import numpy as np
import warnings
warnings.filterwarnings("ignore")

# compatibility aliases for older NLP libraries
if not hasattr(np,"long"):
    np.long=np.int64

if not hasattr(np,"ulong"):
    np.ulong=np.uint64

import pandas as pd
import random
import nltk
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist
from nltk.util import ngrams
import spacy
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset,DataLoader
from torch.nn.utils.rnn import pad_sequence

import torchtext
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

from torchdata.datapipes.iter import IterableWrapper,Mapper
from transformers import BertTokenizer
from transformers import XLNetTokenizer
from typing import Iterable,List

import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')

# word based tokenizer
# using nltk
text="This is a sample sentence for word tokenization"
tokens=word_tokenize(text)
print(tokens)

text = "I couldn't help the dog. Can't you do it? Don't be afraid if you are."
tokens = word_tokenize(text)
print(tokens)

# using  spacy
text="I couldn't help  the dog. Can't you do it? Don't be afraid if you are."

# this loads a pretrained language model
# "en_core_web_sm" is a small English model that includes vocabulary, syntax, and entities
nlp=spacy.load("en_core_web_sm")
doc=nlp(text)

# list of tokens
# means go through each token in the doc and get its text representation
token_list=[token.text for token in doc]
print("Tokens:",token_list)

# showing token details
# token.pos_ Returns the grammatical category of the token.
# token.dep_ Returns the syntactic dependency relation of the token.
# This tells you the grammatical relationship between a word and another word in the sentence.
for token in doc:
    print(token.text,token.pos_,token.dep_)


text="Unicorns are real.I saw a unicorn yesterday."
token=word_tokenize(text)
print(token)


# subword-based tokenizer
# output 'ibm': "IBM" is tokenized as 'ibm'. BERT converts tokens into lowercase, as it does not retain the case information when using the "bert-base-uncased" model.
# 'taught', 'me', '.': These tokens are the same as the original words or punctuation, just lowercased (except punctuation).
# 'token', '##ization': "Tokenization" is broken into two tokens. "Token" is a whole word, and "##ization" is a part of the original word. The "##" indicates that "ization" should be connected back to "token" when detokenizing (transforming tokens back to words).
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
tokenizer.tokenize("IBM taught me tokenization.")
print(tokenizer.tokenize("IBM taught me tokenization."))


# unigram and sentence piece
tokenizer = XLNetTokenizer.from_pretrained("xlnet-base-cased")
tokenizer.tokenize("IBM taught me tokenization.")
print(tokenizer.tokenize("IBM taught me tokenization."))




