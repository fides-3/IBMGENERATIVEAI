from IPython.display import Image,display
import numpy as np

# this is the secong image with many hidden layers and many nodes in the output layer...code begins at build a neural network comment
display(Image(url="http://cocl.us/general_neural_network" , width="600px"))

# In order to code an automatic way of making predictions, let's generalize our network. A general network would take n inputs, would have many hidden layers, each hidden layer having m nodes, and would have an output layer. Although the network is showing one hidden layer, but we will code the network to have many hidden layers. Similarly, although the network shows an output layer with one node, we will code the network to have more than one node in the output layer.

# build a neural network
# defining the structure of the network
# number of inputs
# n=2
# # number of hidden layers
# num_hidden_layers=2
# # number of nodes in each hidden layer
# m=[2,2]
# # number of nodes in the output layer
# num_nodes_ouput=1

# # number of nodes in the previous layer, for the first hidden layer, the previous layer is the input layer, so the number of nodes in the previous layer is n. For the second hidden layer, the previous layer is the first hidden layer, so the number of nodes in the previous layer is m[0]. For the output layer, the previous layer is the last hidden layer, so the number of nodes in the previous layer is m[-1].
# num_nodes_previous_layer=n

# # initialize the network on an empty dictionary
# network={}


# # loop through each layer and randomly initialize the weights and biases associated with each node
# # notice how we are adding 1 to the number of hidden layers in order to include the output layer
# # for layer in range(3)....means layer=0,1,2...layer=0 is the first hidden layer, layer=1 is the second hidden layer, and layer=2 is the output layer
# for layer in range(num_hidden_layers + 1): 
    
#     # determine name of layer
#     # layer=0 0==2 ..false...else...layer_name=layer_1...num_nodes=m[0]
#     if layer == num_hidden_layers:
#         layer_name = 'output'
#         num_nodes = num_nodes_output
#     else:
#         layer_name = 'layer_{}'.format(layer + 1)
#         num_nodes = m[layer]
    
#     # initialize weights and biases associated with each node in the current layer
#     network[layer_name] = {}

#     # for node in range 2.....node_name= node[0+1]...node 1.......node_name=node[1+1]..node 2 
#     for node in range(num_nodes):
#         node_name = 'node_{}'.format(node+1)

#     #     network = {
#     # 'layer_1': {
#     #     'node_1': {},
#     #     'node_2': {}
# #     }
# # } this is the structure of the network dictionary, where each layer is a key in the dictionary, and each node is a key in the layer dictionary. The weights and biases associated with each node are stored as a dictionary within the node dictionary.
#         network[layer_name][node_name] = {
#             'weights': np.around(np.random.uniform(size=num_nodes_previous), decimals=2),
#             'bias': np.around(np.random.uniform(size=1), decimals=2),
#         }
    
#     num_nodes_previous = num_nodes
    
# print(network) # print network


# Awesome! So now with the above code, we are able to initialize the weights and the biases pertaining to any network of any number of hidden layers and number of nodes in each layer. But let's put this code in a function so that we are able to repetitively execute all this code whenever we want to construct a neural network.
def initialize_network(num_inputs, num_hidden_layers, num_nodes_hidden, num_nodes_output):
    
    num_nodes_previous = num_inputs # number of nodes in the previous layer

    network = {}
    
    # loop through each layer and randomly initialize the weights and biases associated with each layer
    for layer in range(num_hidden_layers + 1):
        
        if layer == num_hidden_layers:
            layer_name = 'output' # name last layer in the network output
            num_nodes = num_nodes_output
        else:
            layer_name = 'layer_{}'.format(layer + 1) # otherwise give the layer a number
            num_nodes = num_nodes_hidden[layer] 
        
        # initialize weights and bias for each node
        network[layer_name] = {}
        for node in range(num_nodes):
            node_name = 'node_{}'.format(node+1)
            network[layer_name][node_name] = {
                'weights': np.around(np.random.uniform(size=num_nodes_previous), decimals=2),
                'bias': np.around(np.random.uniform(size=1), decimals=2),
            }
    
        num_nodes_previous = num_nodes

    return network # return the network

# takes 5 inputs
# has three hidden layers
# has 3 nodes in the first layer, 2 nodes in the second layer, and 3 nodes in the third layer
# has 1 node in the output layer

small_network=initialize_network(5,3,[3,2,3],1)

# Compute Weighted Sum at Each Node
def compute_weighted_sum(inputs, weights, bias):
    return np.sum(inputs * weights) + bias

# Let's generate 5 inputs that we can feed to small_network
from random import seed
import numpy as np

np.random.seed(12)
inputs = np.around(np.random.uniform(size=5), decimals=2)

print('The inputs to the network are {}'.format(inputs))


# Use the compute_weighted_sum function to compute the weighted sum at the first node in the first hidden layer.
node_weights = small_network['layer_1']['node_1']['weights']
node_bias = small_network['layer_1']['node_1']['bias']

weighted_sum = compute_weighted_sum(inputs, node_weights, node_bias)
print('The weighted sum at the first node in the hidden layer is {}'.format(np.around(weighted_sum[0], decimals=4)))

# Compute Node Activation
def node_activation(weighted_sum):
    return 1.0 / (1.0 + np.exp(-1 * weighted_sum))

node_activation_value = node_activation(weighted_sum)
print('The activation at the first node in the hidden layer is {}'.format(np.around(node_activation_value[0], decimals=4)))



# forward propagation function
# Start with the input layer as the input to the first hidden layer.
# Compute the weighted sum at the nodes of the current layer.
# Compute the output of the nodes of the current layer.
# Set the output of the current layer to be the input to the next layer.
# Move to the next layer in the network.
# Repeat steps 2 - 5 until we compute the output of the output layer.

def forward_propagate(network, inputs):
    
    layer_inputs = list(inputs) # start with the input layer as the input to the first hidden layer
    
    for layer in network:
        
        layer_data = network[layer]
        
        layer_outputs = [] 
        for layer_node in layer_data:
        
            node_data = layer_data[layer_node]
        
            # compute the weighted sum and the output of each node at the same time 
            node_output = node_activation(compute_weighted_sum(layer_inputs, node_data['weights'], node_data['bias']))
            layer_outputs.append(np.around(node_output[0], decimals=4))
            
        if layer != 'output':
            print('The outputs of the nodes in hidden layer number {} is {}'.format(layer.split('_')[1], layer_outputs))
    
        layer_inputs = layer_outputs # set the output of this layer to be the input to next layer

    network_predictions = layer_outputs
    return network_predictions

predictions = forward_propagate(small_network, inputs)
print('The predicted value by the network for the given input is {}'.format(np.around(predictions[0], decimals=4)))

my_network = initialize_network(5, 3, [2, 3, 2], 3)

inputs = np.around(np.random.uniform(size=5), decimals=2)
predictions = forward_propagate(my_network, inputs)
print('The predicted values by the network for the given input are {}'.format(predictions))