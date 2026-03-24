from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras import layers, models
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler() #scaler
feature_matrix_x,target_vector_y = load_breast_cancer(return_X_y=True) #feature matrix x and target matrix y
data = load_breast_cancer() #load data for just data(to find target name later)
x_train,x_test,y_train,y_test = train_test_split(feature_matrix_x,target_vector_y, test_size = 0.2,stratify = target_vector_y,random_state = 42)


x_scaled_train = scaler.fit_transform(x_train) #scale the x_train matrix
x_scaled_test = scaler.transform(x_test) #scale the x_test matrix
model = models.Sequential([ #create neural network
    layers.Input(shape = (30,)),
    layers.Dense(16,activation = "relu"),
    layers.Dense(8, activation = "relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer = "adam", loss ="binary_crossentropy",metrics =["accuracy"])  #configure model for training
model.fit(x_scaled_train,y_train,validation_split =0.1,epochs = 10 ,batch_size = 32) #fit/train model
test_predicted_labels = (model.predict(x_scaled_test) > 0.5).astype(int).flatten() #find the labels for all the predictions
cm_neural = confusion_matrix(y_test,test_predicted_labels) #create confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix = cm_neural, display_labels=data.target_names) #turn numerical into confusion matrix
disp.plot()
plt.title("neural network CM") #create title
plt.show() #display neural network confusion matrix

feature_matrix_x,target_vector_y = load_breast_cancer(return_X_y=True)#configure model for training
decision_tree_classifier = DecisionTreeClassifier(criterion='entropy',max_depth = 5, random_state = 42)# create classifier
decision_tree_classifier.fit(x_train,y_train) #fit/train decision tree
test_predicted_labels = decision_tree_classifier.predict(x_test) #predict
cm_tree = confusion_matrix(y_test,test_predicted_labels) #create CM
disp = ConfusionMatrixDisplay(confusion_matrix = cm_tree, display_labels=data.target_names) #convert from numerical into matplot
disp.plot() #plot
plt.title("decision tree CM") #create title
plt.show() #display decision tree confusion matrix

#For this task I would prefer the decision tree model because although the neural network was successful at
#diagnosing all malignant cases, it failed every single benign case, making it unreliable at predicting cases.
#(at the time of doing this question, the neural network had 72 predicted malignant, true label benign, and 42
# predicted malignant and true label malignant)

#The decision tree classifier,although not very accurate in comparison to the ideal model, was able to
#classify both malignant and benign cases.

