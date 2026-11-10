# This project introduces language modeling by focusing on generating pop song lyrics. You will implement histogram N-gram models using the Natural Language Toolkit (NLTK) to analyze and understand word frequencies and distributions

import warnings
from tqdm import tqdm
warnings.simplefilter('ignore')
import time
from collections import OrderedDict
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import string
import time

from sklearn.manifold import TSNE

# to suppress warnings
def warn(*args,**kwargs):
    pass
import warnings
warnings.warn=warn

warnings.filterwarnings('ignore')


# defining helper functions
# remove all non-word characters(everything ecept numbers and letters)

def preprocess_string(s):
    # # Remove all non-word characters (everything except numbers and letters)
    s = re.sub(r"[^\w\s]", '', s)
    # # Replace all runs of whitespace with a single space
    s=re.sub(r"\s+",'',s)
    # replace digits with no space
    s=re.sub(r"\d",'',s)
    return s

song= """We are no strangers to love
You know the rules and so do I
A full commitments what Im thinking of
You wouldnt get this from any other guy
I just wanna tell you how Im feeling
Gotta make you understand
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Weve known each other for so long
Your hearts been aching but youre too shy to say it
Inside we both know whats been going on
We know the game and were gonna play it
And if you ask me how Im feeling
Dont tell me youre too blind to see
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Weve known each other for so long
Your hearts been aching but youre too shy to say it
Inside we both know whats been going on
We know the game and were gonna play it
I just wanna tell you how Im feeling
Gotta make you understand
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you"""


# NLTK-Natural Language Toolkit is indeed a widely-used open-source library in Python that is specifically designed for various natural language processing (NLP) tasks. It provides a comprehensive set of tools, resources, and algorithms that aid in the analysis and manipulation of human language data.

# tokenize
from nltk.tokenize import word_tokenize
def preprocess(words):
    tokens=word_tokenize(words)
    tokens=[preprocess_string(w) for w in tokens]
    return [w.lower() for w in tokens if len(w)!=0 and (w not in string.punctuation)]
tokens=preprocess(song)
print(tokens)


# Utilize NLTK's FreqDistto transform a frequency distribution of words. The outcome is a Python dictionary where the keys correspond to words, and the values indicate the frequency of each word's appearance

# create a frequency distribution of words
fdist=nltk.FreqDist(tokens)
fdist

# plot frequency of first ten
plt.bar(list(fdist.keys())[0:10],list(fdist.values())[0:10])


# Unigram model: A unigram model is a type of language model that predicts the probability of a word based solely on its own occurrence, without considering any context or preceding words. In this model, each word is treated independently, and the probability of a word is estimated based on its frequency in the training data.EG i like tiramisu ut i love cheese cake more.P('I')=count('i')/total words=2/8=0.250

# total count of each word
C=sum(fdist.values())
C

# find the probability of the word you wish eg strangers
fdist['strangers']/C

vocabulary=set(tokens)

# Bigram model: A bigram model is a type of language model that predicts the probability of a word based on the occurrence of the previous word. In this model, the probability of a word is conditioned on the word that precedes it, allowing for the capture of some contextual information. The bigram model estimates the likelihood of a word given its immediate predecessor, which can help in generating more coherent and contextually relevant text.

bigrams=nltk.bigrams(tokens)
bigrams

# Convert a generator into a list, where each element of the list is a bigram.
my_bigrams=list(nltk.bigrams(tokens))

# first ten bigrams
my_bigrams[0:10]


# Compute the frequency distribution of the bigram C(Wt,Wt-1) 
#  using the NLTK functionbigrams.
freq_bigrams=nltk.FreqDist(nltk.bigrams(tokens))
freq_bigrams

freq_bigrams[('we','are')]

for my_bigram in my_bigrams[0:10]:
    print(my_bigram)
    print(freq_bigrams[my_bigram])

# Here, you can generate the conditional distribution by normalizing the frequency distribution of unigrams. In this case, you are doing it for the word 'strangers' and then sorting the results:
word='strangers'
vocab_probabilities={}
for next_word in vocabulary:
    vocab_probabilities[next_word]=freq_bigrams[(word,next_word)]/fdist[word]

vocab_probabilities=sorted(vocab_probabilities.items(),key=lambda x:x[1],reverse=True)    

vocab_probabilities[0:4]


def make_predictions(my_words, freq_grams, normlize=1, vocabulary=vocabulary):
    """
    Generate predictions for the conditional probability of the next word given a sequence.

    Args:
        my_words (list): A list of words in the input sequence.
        freq_grams (dict): A dictionary containing frequency of n-grams.
        normlize (int): A normalization factor for calculating probabilities.
        vocabulary (list): A list of words in the vocabulary.

    Returns:
        list: A list of predicted words along with their probabilities, sorted in descending order.
    """

    vocab_probabilities = {}  # Initialize a dictionary to store predicted word probabilities

    context_size = len(list(freq_grams.keys())[0])  # Determine the context size from n-grams keys

    # Preprocess input words and take only the relevant context words
    my_tokens = preprocess(my_words)[0:context_size - 1]

    # Calculate probabilities for each word in the vocabulary given the context
    for next_word in vocabulary:
        temp = my_tokens.copy()
        temp.append(next_word)  # Add the next word to the context

        # Calculate the conditional probability using the frequency information
        if normlize!=0:
            vocab_probabilities[next_word] = freq_grams[tuple(temp)] / normlize
        else:
            vocab_probabilities[next_word] = freq_grams[tuple(temp)] 
    # Sort the predicted words based on their probabilities in descending order
    vocab_probabilities = sorted(vocab_probabilities.items(), key=lambda x: x[1], reverse=True)

    return vocab_probabilities 
 # Return the sorted list of predicted words and their probabilities

#  Set $W_{t-1}$ to 'i' and then calculate all the values of $P(W_t | W_{t-1}=i)$.

my_words="are"
vocab_probabilities=make_predictions(my_words,freq_bigrams,normlize=fdist['are'])

vocab_probabilities[0:10]

vocab_probabilities[0][0]

my_song=""
for w in tokens[0:100]:
    my_word=make_predictions(w,freq_bigrams)[0][0]
    my_song+=" "+my_word

my_song

# Trigram model: A trigram model is a type of language model that predicts the probability of a word based on the occurrence of the two preceding words. In this model, the probability of a word is conditioned on the two words that come before it, allowing for a more nuanced understanding of context and word relationships. The trigram model estimates the likelihood of a word given its immediate two predecessors, which can help in generating more coherent and contextually relevant text.

freq_trigrams=nltk.FreqDist(nltk.trigrams(tokens))
freq_trigrams

# find the probability for each of the next words
make_predictions("so do",freq_trigrams,normlize=freq_bigrams[('do','i')])[0:10]

my_song=""
w1=tokens[0]
for w2 in tokens[0:100]:
    gram=w1+' '+w2
    my_word=make_predictions(gram,freq_trigrams)[0][0]
    my_song+=" "+my_word
    w1=w2
my_song    