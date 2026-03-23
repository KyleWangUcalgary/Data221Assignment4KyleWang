from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
from sklearn.metrics import accuracy_score
import tensorflow as tf

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data() #load data
x_train = x_train.astype("float32")/255.0
x_test = x_test.astype("float32")/255.0 #turn range from 0-1

x_train = x_train[..., None]
x_test = x_test[..., None] #add axis

model = models.Sequential([ #create neural network
    layers.Input(shape = (28,28,1)),
    layers.Conv2D(16,3,padding = "same", activation = "relu"),
    layers.MaxPool2D(),
    layers.Conv2D(32,3, padding = "same", activation = "relu"),
    layers.MaxPool2D(),
])

model.add(layers.Flatten()) #add layers
model.add(layers.Dense(128, activation = "relu"))
model.add(layers.Dropout(0.3))
model.add(layers.Dense(10,activation = "softmax"))

model.compile(optimizer = "adam", loss ="sparse_categorical_crossentropy",metrics =["accuracy"]) #configure model for training
model.fit(x_train,y_train,validation_split =0.1,epochs =15 ,batch_size =64) #fit model
predictions = model.predict(x_test) #make prediction
predicted_labels = tf.argmax(predictions, axis = 1).numpy()

print(accuracy_score(y_test,predicted_labels)) #print accuracy score

#CNNs are preferred for image data because they preserve spatial information,
#helps to learn local visual patterns and features.

#convolution layer is learning visual features from the images, such as edges, corners, outlines and simple clothing patterns

