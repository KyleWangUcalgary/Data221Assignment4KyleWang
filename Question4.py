from tensorflow.keras import layers, models
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

scaler = StandardScaler() #create scaler
feature_matrix_x,target_vector_y = load_breast_cancer(return_X_y=True) #load data in feature and target matrix/vectors
x_train,x_test,y_train,y_test = train_test_split(feature_matrix_x,target_vector_y, test_size = 0.2,stratify = target_vector_y,random_state = 42)
#create train and tests.
x_scaled_train = scaler.fit_transform(x_train)
x_scaled_test = scaler.transform(x_test)
#create scaled data

model = models.Sequential([#create neural network layers
    layers.Input(shape = (30,)),
    layers.Dense(16,activation = "relu"),
    layers.Dense(8, activation = "relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer = "adam", loss ="binary_crossentropy",metrics =["accuracy"])
#configure model for training

model.fit(x_scaled_train,y_train,validation_split =0.1,epochs = 10 ,batch_size = 32)
#train model

test_predicted_labels = (model.predict(x_scaled_test) > 0.5).astype(int).flatten()
train_predicted_labels = (model.predict(x_scaled_train) > 0.5).astype(int).flatten()
#predict

print("training data accuracy:",accuracy_score(y_train,train_predicted_labels))
print("test data accuracy:",accuracy_score(y_test,test_predicted_labels))
#print accuracies


#feature scaling is important to normalize data ranges, in order to make sure that large data values do not
#disporportionately influence model training.

#an epoch is the amount of times a dataset is passed through a machine learning model to improve accuracy.