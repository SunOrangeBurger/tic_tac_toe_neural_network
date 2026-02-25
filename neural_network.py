import numpy as np
import pickle
import os

class Layer:
    """Single neural network layer"""
    def __init__(self, input_size, output_size, activation='relu'):
        self.weights = np.random.randn(input_size, output_size) * 0.01
        self.bias = np.zeros((1, output_size))
        self.activation = activation
        
    def forward(self, X):
        self.input = X
        self.z = np.dot(X, self.weights) + self.bias
        
        if self.activation == 'relu':
            self.output = np.maximum(0, self.z)
        elif self.activation == 'sigmoid':
            self.output = 1 / (1 + np.exp(-np.clip(self.z, -500, 500)))
        elif self.activation == 'softmax':
            exp_z = np.exp(self.z - np.max(self.z, axis=1, keepdims=True))
            self.output = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        else:
            self.output = self.z
            
        return self.output
    
    def backward(self, grad_output, learning_rate):
        if self.activation == 'relu':
            grad_activation = (self.z > 0).astype(float)
        elif self.activation == 'sigmoid':
            grad_activation = self.output * (1 - self.output)
        elif self.activation == 'softmax':
            grad_activation = 1
        else:
            grad_activation = 1
            
        grad_z = grad_output * grad_activation
        grad_input = np.dot(grad_z, self.weights.T)
        grad_weights = np.dot(self.input.T, grad_z)
        grad_bias = np.sum(grad_z, axis=0, keepdims=True)
        
        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_bias
        
        return grad_input

class NeuralNetwork:
    """Feedforward neural network"""
    def __init__(self, layer_sizes, activations, loss='mse'):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Layer(layer_sizes[i], layer_sizes[i+1], activations[i]))
        self.loss_type = loss
        
    def forward(self, X):
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output
    
    def compute_loss(self, y_pred, y_true):
        if self.loss_type == 'mse':
            return np.mean((y_pred - y_true) ** 2)
        elif self.loss_type == 'cross_entropy':
            epsilon = 1e-15
            y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
            return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    
    def loss_gradient(self, y_pred, y_true):
        if self.loss_type == 'mse':
            return 2 * (y_pred - y_true) / y_true.shape[0]
        elif self.loss_type == 'cross_entropy':
            return (y_pred - y_true) / y_true.shape[0]
    
    def backward(self, y_pred, y_true, learning_rate):
        grad = self.loss_gradient(y_pred, y_true)
        for layer in reversed(self.layers):
            grad = layer.backward(grad, learning_rate)
    
    def train(self, X, y, epochs, learning_rate, verbose=True):
        losses = []
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.compute_loss(y_pred, y)
            losses.append(loss)
            self.backward(y_pred, y, learning_rate)
            
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}, Loss: {loss:.6f}")
        return losses
    
    def save(self, filepath):
        """Save model weights to file"""
        model_data = {
            'layers': []
        }
        for layer in self.layers:
            model_data['layers'].append({
                'weights': layer.weights,
                'bias': layer.bias,
                'activation': layer.activation
            })
        model_data['loss_type'] = self.loss_type
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, filepath):
        """Load model weights from file"""
        if not os.path.exists(filepath):
            return False
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.loss_type = model_data['loss_type']
        self.layers = []
        
        for layer_data in model_data['layers']:
            input_size, output_size = layer_data['weights'].shape
            layer = Layer(input_size, output_size, layer_data['activation'])
            layer.weights = layer_data['weights']
            layer.bias = layer_data['bias']
            self.layers.append(layer)
        
        return True
