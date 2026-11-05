from tqdm import tqdm
import numpy as np
import pandas as pd
from itertools import accumulate
import matplotlib.pyplot as plt
from torchtext.data.utils import get_tokenizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchtext.datasets import AG_NEWS
from IPython.display import Markdown as md
from torchtext.vocab import build_vocab_from_iterator
from torch.utils.data.dataset import random_split
from torchtext.data.functional import to_map_style_dataset
from sklearn.manifold import TSNE
import plotly.graph_objs as go
from sklearn.model_selection import train_test_split
from torchtext.data.utils import get_tokenizer
def warn(*args,**kwargs):
    pass
import warnings
warnings.warn=warn
warnings.filterwarnings('ignore')


# Defining helper functions
# Use this section to define any helper functions to help the notebook's code readability:

def plot(COST,ACC):
    fig,ax1=plt.subplots()
    color='tab:red'
    ax1.plot(COST,color=color)
    ax1.set_xlabel('epoch',color=color)
    ax1.set_ylabel('total loss',color=color)
    ax1.tick_params(axis='y',color=color)

    ax2=ax1.twinx()
    color='tab:blue'
    ax2.set_ylabel('accuracy',color=color)
    ax2.plot(ACC,color=color)
    ax2.tick_params(axis='y',color=color)
    fig.tight_layout()

    plt.show()

# import blank dataset
# Load the AG_NEWS dataset for the train split and split it into input text and corresponding labels:
train_iter=iter(AG_NEWS(split="train"))

y,text=next((train_iter))
print(y,text)

# Find the label of the sample.
ag_news_label={1:"World",2:"Sports",3:"Business",4:"Sci/Tec"}
ag_news_label[y]

num_class=len(set([label for (label,text) in train_iter]))
num_class

# reinitialize train_iter
train_iter=AG_NEWS(split="train")

# define tokenizer and yiled tokens
tokenizer=get_tokenizer('basic_english')

def yield_tokens(data_iter):
    for _, text in data_iter:
        # lowercase conversion for consistency
         yield tokenizer(text.lower())

# build vocabulary
vocab=build_vocab_from_iterator(yield_tokens(train_iter),specials=["<unk>"])

vocab.set_default_index(vocab["<unk>"])

# print the vocabulary size and sample tokens
print(f"vocabulary size:{len(vocab)}")
print(f"sample tokens:{list(vocab.get_stoi().keys())[:10]}")

# split dataset into training and testing iterators
train_iter,test_iter=AG_NEWS()

# convert the training and testing iteratorsinto map-style datasets
train_dataset=to_map_style_dataset(train_iter)
test_dataset=to_map_style_dataset(test_iter)

# determine the number of samples to be used for training and validation val=5%
num_train=int(len(train_dataset)*0.95)

# Randomly split the training dataset into training and validation datasets using `random_split`.
# The training dataset will contain 95% of the samples, and the validation dataset will contain the remaining 5%.
split_train_, split_valid_ = random_split(train_dataset, [num_train, len(train_dataset) - num_train])

# The code checks if a CUDA-compatible GPU is available in the system using PyTorch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device

# Dataloader
def text_pipeline(x):
    return vocab(tokenizer(x))

def label_pipeline(x):
    return int(x) - 1


def collate_batch(batch):
    label_list, text_list, offsets = [], [], [0]
    for _label, _text in batch:
        label_list.append(label_pipeline(_label))
        processed_text = torch.tensor(text_pipeline(_text), dtype=torch.int64)
        text_list.append(processed_text)
        offsets.append(processed_text.size(0))
    label_list = torch.tensor(label_list, dtype=torch.int64)
    offsets = torch.tensor(offsets[:-1]).cumsum(dim=0)
    text_list = torch.cat(text_list)
    return label_list.to(device), text_list.to(device), offsets.to(device)



# Convert the dataset objects to a data loader by applying the collate function.
BATCH_SIZE=64
train_dataloader=DataLoader(split_train_,batch_size=BATCH_SIZE,shuffle=True,collate_fn=collate_batch)

valid_dataloader=DataLoader(split_valid_,batch_size=BATCH_SIZE,shuffle=True,collate_fn=collate_batch)

test_dataloader=DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=True,collate_fn=collate_batch)


# You can observe the output sequence when you have the label, text, and offsets for each batch.

label, text, offsets=next(iter(valid_dataloader ))
label, text, offsets

# neural network
from torch import nn

class TextClassificationModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_class):
        super().__init__()

        self.embedding = nn.EmbeddingBag(
            vocab_size,
            embed_dim,
            sparse=False
        )

        self.fc = nn.Linear(embed_dim, num_class)

        self.init_weights()

    def init_weights(self):
        initrange = 0.5
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.fc.weight.data.uniform_(-initrange, initrange)
        self.fc.bias.data.zero_()

    def forward(self, text, offsets):
        embedded = self.embedding(text, offsets)
        return self.fc(embedded)

emsize=64


# You need the vocabulary size to determine the number of embeddings

vocab_size=len(vocab)
vocab_size

# number of classes for the output layer
num_class

# creating the model
model=TextClassificationModel(vocab_size,emsize,num_class).to(device)
model

predicted_label=model(text,offsets)

predicted_label.shape

def predict(text,text_pipeline):
    with torch.no_grad():
        text=torch.tensor(text_pipeline(text))
        output=model(text,torch.tensor([0]))
        return ag_news_label[output.argmax(1).item()+1]

predict("I like sports",text_pipeline)

def evaluate(dataloader):
    model.eval()
    total_acc,total_count=0,0

    with torch.no_grad():
        for idx,(label,text,offsets) in enumerate (dataloader):
            predicted_label=model(text,offsets)
            total_acc+=(predicted_label.argmax(1)==label).sum().item()
            total_count+=label.size(0)
            return total_acc/total_count
evaluate(test_dataloader)

# train the model
# Set the learning rate (LR) to 0.1, which determines the step size at which the optimizer updates the model's parameters during training.

LR=0.1

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1.0, gamma=0.1)

EPOCHS = 10
cum_loss_list=[]
acc_epoch=[]
acc_old=0

for epoch in tqdm(range(1, EPOCHS + 1)):
    model.train()
    cum_loss=0
    for idx, (label, text, offsets) in enumerate(train_dataloader):
        optimizer.zero_grad()
        predicted_label = model(text, offsets)
        loss = criterion(predicted_label, label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        cum_loss+=loss.item()

    cum_loss_list.append(cum_loss)
    accu_val = evaluate(valid_dataloader)
    acc_epoch.append(accu_val)

    if accu_val > acc_old:
      acc_old= accu_val
      torch.save(model.state_dict(), 'my_model.pth')

plot(cum_loss_list,acc_epoch)
evaluate(test_dataloader)


# This code snippet provides a summary for generating a 3D t-SNE visualization of embeddings using Plotly. 

batch = next(iter(valid_dataloader))

# Extract the text and offsets from the batch
label, text, offsets = batch

# Send the data to the device (GPU if available)
text = text.to(device)
offsets = offsets.to(device)

# Get the embeddings bag output for the batch
embedded = model.embedding(text, offsets)

# Convert the embeddings tensor to a numpy array
embeddings_numpy = embedded.detach().cpu().numpy()

# Perform t-SNE on the embeddings to reduce their dimensionality to 3D.
X_embedded_3d = TSNE(n_components=3).fit_transform(embeddings_numpy)

# Create a 3D scatter plot using Plotly
trace = go.Scatter3d(
    x=X_embedded_3d[:, 0],
    y=X_embedded_3d[:, 1],
    z=X_embedded_3d[:, 2],
    mode='markers',
    marker=dict(
        size=5,
        color=label.numpy(),  # Use label information for color
        colorscale='Viridis',  # Choose a colorscale
        opacity=0.8
    )
)

layout = go.Layout(title="3D t-SNE Visualization of Embeddings",
                   scene=dict(xaxis_title='Dimension 1',
                              yaxis_title='Dimension 2',
                              zaxis_title='Dimension 3'))

fig = go.Figure(data=[trace], layout=layout)
fig.show()

article="""Canada navigated a stiff test against the Republic of Ireland on a rain soaked evening in Perth, coming from behind to claim a vital 2-1 victory at the Women’s World Cup.
Katie McCabe opened the scoring with an incredible Olimpico goal – scoring straight from a corner kick – as her corner flew straight over the despairing Canada goalkeeper Kailen Sheridan at Perth Rectangular Stadium in Australia.
Just when Ireland thought it had safely navigated itself to half time with a lead, Megan Connolly failed to get a clean connection on a clearance with the resulting contact squirming into her own net to level the score.
Minutes into the second half, Adriana Leon completed the turnaround for the Olympic champion, slotting home from the edge of the area to seal the three points."""

result=predict(article,text_pipeline)

markdown_content=f'''
<div style="background-color: lightgray; padding:10px;">
<h3>{article}</h3>
<h4>The category of the news article:{result}</h4>
</div>
'''
md(markdown_content)