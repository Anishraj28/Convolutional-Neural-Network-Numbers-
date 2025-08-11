import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt




# Create a Model Class that inherits nn.Module
class Model(nn.Module):
    # Input Layer (4 feacters of flower) --> 
    # defHidden Layer1 (number of neurons) --> H2 (n) --> output (3 classes of flower)
    def __init__(self, in_features = 4, h1=8, h2=9, out_features=3):
        super().__init__() # instantiate our nn.Module
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, out_features)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        
        return x
    
# Pick a manual seed for randomization
torch.manual_seed(100)
# Create an instance of model 
model = Model()



url = 'https://gist.githubusercontent.com/curran/a08a1080b88344b0c8a7/raw/0e7a9b0a5d22642a06d3d5b9bcbad9890c8ee534/iris.csv'
my_df = pd.read_csv(url)

# Change last column from strings to integers
pd.set_option('future.no_silent_downcasting', True) # This is so that we dont get warning of futer deprection
my_df['species'] = my_df['species'].replace({
    'setosa': 0,
    'versicolor': 1, 
    'virginica': 2,
}).astype(int) # To change data from objects to integers

'''
numeric_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
plt.plot(my_df[numeric_columns])
plt.legend(numeric_columns
'''
my_df

# Train Test Split! Set X, Y
X = my_df.drop('species', axis = 1)
y = my_df['species']

# Convert these to numpy arrays
X = X.values
y = y.values


from sklearn.model_selection import train_test_split

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=100)


# Convert X Features to float tensors
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)

# Convert y labels to long tensors
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# Set the criterion of model to measure the error, how far off the perdictions are from data
criterion = nn.CrossEntropyLoss()

# Choose Adam Optimizer, lr = learning rate (if error doesnt go down after a bunch of iterations, might have to lower lr)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

#Train MODEL!!
# Epochs? (one run through all the training data in our network)
epoch = 100
losses = []

for i in range(epoch):
    # Go forward and get a perdiction
    y_pred = model.forward(X_train) # Get perdicted results
    
    # Measure Loss/error, gonna be high at first
    loss = criterion(y_pred, y_train) # perdicted values vs the y_train
    
    # Do some back propagation: take the error rate of forward propagatuon and feed it back to the network to fine tune the weights

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    
    # Keep track of our losses
    losses.append(loss.detach().numpy())
    
    # Print every 10 epoch (10 rounds)
    if i % 10 ==0:
        print(f'Epoch: {i} and loss: {loss}')


# Graph it out!
'''
plt.plot(range(epoch), losses)
plt.ylabel("loss/error")
plt.xlabel('Epoch')
print(plt.show())
'''

# Evaluate Model on Test Data Set (validate model on test set)
with torch.no_grad(): #Basically turn off back propagation
    y_eval = model.forward(X_test) # X_test are features from our test set, y_eval will be our perdictions
    loss = criterion(y_eval, y_test) # Find the loss and error

loss

correct = 0
with torch.no_grad():
    for i, data in enumerate(X_test):
        y_val = model.forward(data)
        
        # Will tell us what type of flower class our network thinks it is
        print(f'{i+1}.) {str(y_val)} \t {y_test[i]} \t {y_val.argmax().item() == y_test[i]}')
        
        # Correct or not
        if y_val.argmax().item() == y_test[i]:
            correct += 1
            
correct


# to enter new data
new_iris = torch.tensor([4.7, 3.2, 1.3, 0.7])
with torch.no_grad():
    print(model(new_iris))
    
# Save our NN Model
torch.save(model.state_dict(), 'my_first_model.pt')

# Load the Saved Model
new_model = Model()
new_model.load_state_dict(torch.load('my_first_model.pt'))

# Make sure it loaded correctly
print(new_model.eval())