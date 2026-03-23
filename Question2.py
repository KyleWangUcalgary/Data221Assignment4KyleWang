from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

feature_matrix_x,target_vector_y = load_breast_cancer(return_X_y=True) #grab feature and target vector
x_train,x_test,y_train,y_test = train_test_split(feature_matrix_x,target_vector_y, test_size = 0.2,stratify = target_vector_y, random_state = 42)
#train test split

decision_tree_classifier = DecisionTreeClassifier(criterion='entropy') #decision tree classifier
decision_tree_classifier.fit(x_train,y_train) #fit the model

test_predicted_labels = decision_tree_classifier.predict(x_test) #grab prediction for test
train_predicted_labels = decision_tree_classifier.predict(x_train) #grab prediction for train


print("training data accuracy:",accuracy_score(y_train,train_predicted_labels)) #print accuracies
print("test data accuracy:",accuracy_score(y_test,test_predicted_labels))

#entropy represents the amount of uncertainty you have of an outcome at a any certain split, the more splits in a
#decision tree the more entropy there will be. Decision trees attempt to reduce entropy as much as possible by trying to get
#as much information gain as possible in every class partition

#the observed results suggest overfitting because the training data accuracy is 100% while the test data accuracy is 91%,
#this means that the model is fitted perfectly for the training data and is too specific towards it, and is not general
#enough to properly predict the test data.