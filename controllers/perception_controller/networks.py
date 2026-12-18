import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch
from torch.autograd import Variable
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

""" Stores classes for networks and training functions. """

class LeNet(nn.Module):
  def __init__(self):
    '''
    Init function to define the layers
    '''
    super().__init__()
    #Todo 2.1
    ###########################################################################
    # Student code begin
    ###########################################################################

    self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=0)
    self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0)
    self.conv3 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=5, stride=1, padding=0)
    self.linear1 = nn.Linear(120, 84)
    self.linear2 = nn.Linear(84, 10)
    self.relu = nn.ReLU()
    self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2)

    ###########################################################################
    # Student code end
    ###########################################################################

  def forward(self, x):
    '''
    Performs forward pass with the network

    Args:
        x: input image of shape (N,C,H,W)
    Returns:
        model_output: the output (raw scores) of shape (N,10)
    '''
    model_output = None
    # Todo 2.2
    ###########################################################################
    # Student code begin
    ###########################################################################

    x = self.avgpool(self.relu(self.conv1(x)))   # (N, 6, 14, 14)
    x = self.avgpool(self.relu(self.conv2(x)))   # (N, 16, 5, 5)
    x = self.relu(self.conv3(x))                 # (N, 120, 1, 1)
    x = x.reshape(x.shape[0], -1)                # (N, 120)
    x = self.relu(self.linear1(x))               # (N, 84)
    model_output = self.linear2(x)               # (N, 10)

    ###########################################################################
    # Student code end
    ###########################################################################
    return model_output

def plot_losses(train_losses, test_losses):
    """
    Plots train and test loss curves.
    Note: use matplotlib or any library to plot the graph
          Include title, x/y labels, and legend in the plot
    Args:
        train_losses: list of train losses by epoch
        test_losses: list of test losses by epoch
    """

    ###############################################################################
    #                             START OF YOUR CODE                              #
    ###############################################################################

    epochs = np.arange(1, len(train_losses) + 1)
    train = [float(l) for l in train_losses]
    test = [float(l) for l in test_losses]
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, train, 'o-', label='Train loss')
    plt.plot(epochs, test, 's-', label='Test loss')
    plt.title('Train and Test Loss vs. Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Cross-entropy loss')
    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

    ###############################################################################
    #                              END OF YOUR CODE                               #
    ###############################################################################

class ImageClassifier:
    """
    A class that wraps a saved LeNet model and provides a method to classify an image.
    """
    def __init__(self, model_path = None):
        """
        Initialize the ImageClassifier.  A wrapper around a trained LeNet model that provides infrastructure for classification.
        """
        self.model = LeNet()
        if model_path:
            try:
                self.model.load_state_dict(load_model(model_path))
            except Exception as e:
                print(f"Error loading model: {e}")
                raise FileNotFoundError(f"Model not found at {model_path}")
            self.model.eval() # turn off gradients
        else:
            print("[WARNING] no model path specified, inference will not work.")

        # Find Device to use
        self.device = torch.device('cpu')
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            self.device = torch.device('mps')

        self.model.to(self.device)

        # MNIST: class index i is the handwritten digit i
        self.labels_dict = {i: str(i) for i in range(10)}

    def preprocess_image(self, numpy_image):
        """
        Preprocess the image for the model.  We receive a numpy array image from Webots robot camera, 
        and we need to convert it to a tensor that the model can use.  


        Tips:
        - We have an rgb image but our model works on grayscale
        - We need a torch tensor for the model input
        - We need to add a channel and batch dimension for network inference
        - Input to network needs to be a float32
        Args:
            numpy_image: (numpy.ndarray) Image in RGB format (H, W, 3) from Webots robot camera
        Returns:
            (torch.Tensor) preprocessed image of shape (1, 1, 32, 32)
        """
        preprocessed_image = None
        ##############################################################
        #                             START OF YOUR CODE             #
        ##############################################################
        img = np.asarray(numpy_image)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        if img.ndim == 3:
            img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if img.shape != (32, 32):
            img = cv2.resize(img.astype(np.uint8), (32, 32), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0      # same [0, 1] range as transforms.ToTensor()
        preprocessed_image = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1, 1, 32, 32)

        ##############################################################
        #                              END OF YOUR CODE              #
        ##############################################################
        return preprocessed_image

    def single_inference(self, image):
        """
        Classify a single image from Webots robot camera.

        Tips:
        - We need to send the image to the device
        Args:
            image: (numpy.ndarray) Image in RGB format (H, W, 3) from Webots robot camera
        Returns:
            (int) predicted class index
        """
        predicted_class_index = None
        ##############################################################
        #                             START OF YOUR CODE             #
        ##############################################################
        x = self.preprocess_image(image).to(self.device)
        self.model.eval()
        with torch.no_grad():
            scores = self.model(x)
        predicted_class_index = int(torch.argmax(scores, dim=1).item())
        ##############################################################
        #                              END OF YOUR CODE              #
        ##############################################################
        return predicted_class_index

    def class_to_character(self, class_index):
        """
        Convert a class index to a character.
        Args:
            class_index: (int) predicted class index
        Returns:
            (str) predicted character
        """
        character = None
        ##############################################################
        #                             START OF YOUR CODE             #
        ##############################################################
        character = self.labels_dict[int(class_index)]
        ##############################################################
        #                              END OF YOUR CODE              #
        ##############################################################
        return character

    def inference(self, image):
        """
        Classify a single image from Webots robot camera.
        """
        predicted_class_index = self.single_inference(image)
        character = self.class_to_character(predicted_class_index)
        print(f"Predicted character: {character}, class index: {predicted_class_index}")
        return character

##### TRAINING HELPER FUNCTIONS DEFINED BY STAFF #####

from IPython.display import HTML, display
class ProgressMonitor(object):   
    tmpl = """
        <p>Loss: {loss:0.4f}   {value} / {length}</p>
        <progress value='{value}' max='{length}', style='width: 100%'>{value}</progress>
    """
 
    def __init__(self, length):
        self.length = length
        self.count = 0
        self.display = display(self.html(0, 0), display_id=True)
        
    def html(self, count, loss):
        return HTML(self.tmpl.format(length=self.length, value=count, loss=loss))
        
    def update(self, count, loss):
        self.count += count
        self.display.update(self.html(self.count, loss))


def train_iter(model, train_dataloader, optimizer, criterion, dataset_sizes, device):
    """ One iteration of training through the entire dataset.
    """
    running_loss = 0.0

    # set model to training mode
    model.train()

    # create a progress bar
    progress = ProgressMonitor(length=dataset_sizes["train"])

    for data in train_dataloader:
        inputs, labels  = data
        batch_size = inputs.shape[0]
      
        inputs = Variable(inputs.to(device))
        labels = Variable(labels.to(device))

        # zero out previous gradients
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()
                    
        running_loss += loss.data * batch_size
        # update progress bar
        progress.update(batch_size, running_loss)
    
    return running_loss


def test_iter(model, test_dataloader, optimizer, criterion, device):
    """ Test the current model on the test dataset.
    """
    # set model to evaluation mode
    model.eval()
    # Do not need gradients for testing
    test_loss = 0.0
    with torch.no_grad():
        for data in test_dataloader:
            inputs, labels  = data
            batch_size = inputs.shape[0]

            inputs = Variable(inputs.to(device))
            labels = Variable(labels.to(device))
            outputs = model(inputs)

            # calculate the loss
            optimizer.zero_grad()
            loss = criterion(outputs, labels)
    
            # update running loss value
            test_loss += loss.data * batch_size
    return test_loss

def train_and_test(model, criterion, optimizer, num_epochs, dataloaders, dataset_sizes, device, first_epoch=1):
    """ Train and test the neural network on the specified dataset for several iterations.
    """
    best_epoch = -1
    last_train_loss = -1
    plot_train_loss = []
    plot_test_loss = []

    model.to(device)
  
    for epoch in range(first_epoch, first_epoch + num_epochs):
        print('\nEpoch', epoch)
        
        # training
        running_loss = train_iter(model, dataloaders[0], optimizer, criterion, dataset_sizes, device)
  
        epoch_loss = running_loss / dataset_sizes["train"]
        print('Training loss:', epoch_loss.item())
        plot_train_loss.append(epoch_loss.cpu())
  
        # testing
        test_loss = test_iter(model, dataloaders[-1], optimizer, criterion, device)
  
        epoch_test_loss = test_loss / dataset_sizes["test"]
        print('Testing loss:', epoch_test_loss.item())
        plot_test_loss.append(epoch_test_loss.cpu())

    return plot_train_loss, plot_test_loss, model

def accuracy(loader, model, train=True, device=torch.device('cpu')):
    """
    Calculates prediction accuracy of the model on data
    
    Args:
        loader: (Dataloader) contains data and labels
        model: neural network model
        train (boolean): True if training, False if testing
    """
    num_correct = num_samples = 0
    model.eval()
    with torch.no_grad():
        for data in loader:
            inputs, labels  = data
            
            inputs = Variable(inputs.to(device))
            labels = Variable(labels.to(device))
            outputs = model(inputs)
            # prediction with the top score
            _, preds = outputs.max(1)
            num_correct += (preds == labels).sum()
            num_samples += preds.size(0)
    accuracy = (num_correct.item()/num_samples)*100
    
    if train:
        print("Model Predicted {} correctly out of {} from training dataset, Accuracy : {:.2f}".format(num_correct.item(), num_samples, accuracy))
    else:
        print("Model Predicted {} correctly out of {} from testing dataset, Accuracy : {:.2f}".format(num_correct.item(), num_samples, accuracy))

def load_model(model_path):
    '''
    Load the model from the disk if it exists. Returns the model state dictionary.
    '''
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path)
        return checkpoint['model_state_dict']
    else:
        raise FileNotFoundError(f"Model not found at {model_path}")
