import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import tensorflow as tf

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data() #load data
x_train = x_train.astype("float32")/255.0 #make the range 0-1
x_test = x_test.astype("float32")/255.0

labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat","Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
#labels of types of clothing



x_train = x_train[..., None]
x_test = x_test[..., None] #adds a new dimension

model = models.Sequential([ #create neural network
    layers.Input(shape = (28,28,1)),
    layers.Conv2D(16,3,padding = "same", activation = "relu"),
    layers.MaxPool2D(),
    layers.Conv2D(32,3, padding = "same", activation = "relu"),
    layers.MaxPool2D(),
])

model.add(layers.Flatten())
model.add(layers.Dense(128, activation = "relu"))
model.add(layers.Dropout(0.3))
model.add(layers.Dense(10,activation = "softmax"))
#add layers

model.compile(optimizer = "adam", loss ="sparse_categorical_crossentropy",metrics =["accuracy"]) #configure model for training
model.fit(x_train,y_train,validation_split =0.1,epochs =15 ,batch_size =64) #create/fit model
predictions = model.predict(x_test) #predict
predicted_labels = tf.argmax(predictions, axis = 1).numpy()

cm_img_neural = confusion_matrix(y_test,predicted_labels) #create confusion matrix
display = ConfusionMatrixDisplay(confusion_matrix = cm_img_neural, display_labels=labels) #turns numerical confusion matrix into matplotlib
display.plot() #plots display
plt.title("CNN Confusion matrix") #confusion matrix
plt.show() #show the confusion matrix

shown_misclassified_images = 0
for i in range(len(predicted_labels)): #go through all the images,and find the misclassified images
    if shown_misclassified_images < 3:
        if predicted_labels[i] != y_test[i]:
            shown_misclassified_images+=1
            plt.imshow(x_test[i].reshape(28,28),cmap = "gray")
            plt.title(f"True label: {labels[y_test[i]]} \nPredicted label: {labels[predicted_labels[i]]}")
            plt.show()
    else:
        break

#A pattern I observed in the misclassifications is that clothing which have similar visual characteristics
#are often confused with each other, such as a shirt, pullover and a coat.

#A method to improve the CNN performance is by increasing epochs with the side effect of increasing the amount of time
#spent training the model