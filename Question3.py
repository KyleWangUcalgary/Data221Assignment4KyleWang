from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

feature_matrix_x,target_vector_y = load_breast_cancer(return_X_y=True) #load brest cancer dataset
x_train,x_test,y_train,y_test = train_test_split(feature_matrix_x,target_vector_y, test_size = 0.2,stratify = target_vector_y,random_state = 42)
#train test split
decision_tree_classifier = DecisionTreeClassifier(criterion='entropy',max_depth = 5, random_state = 42)
#decision tree classifier
decision_tree_classifier.fit(x_train,y_train)
#fit the treee classifier

test_predicted_labels = decision_tree_classifier.predict(x_test)
train_predicted_labels = decision_tree_classifier.predict(x_train)
#predict the test and train labels.

print("training data accuracy:",accuracy_score(y_train,train_predicted_labels))# print training data prediction accuracy
print("test data accuracy:",accuracy_score(y_test,test_predicted_labels)) #print test data prediction accuracy

feature_importance = decision_tree_classifier.feature_importances_ #find all feature importances
feature_importance = [round(float(importance),10) for importance in feature_importance] #make all feature importances floats instead of numpy and round it to 10 digits for consistency
names_of_features = load_breast_cancer().feature_names #print feature names
important_features = {} #make a dictionary to store all the feature importances and names so it can be sorted later
for index in range(len(feature_importance)): #for loop to put all importances and names into the dictionary
    if feature_importance[index] not in important_features:
        important_features[feature_importance[index]] = [names_of_features[index]]
    else:
        important_features[feature_importance[index]].append(names_of_features[index])
sorted_important_features = sorted(important_features.items(), reverse = True) #sort dict for importances
counter = 0
for importance,featureNames in sorted_important_features: #print out the importance names and importance values
    for name in featureNames:
        if counter != 5:
            print(f"{name}: {importance} ")
            counter += 1
        else:
            break

#the controlling model complexity affects overfitting because the more limitations and restrictions are added on,
#the more the tree will be forced to learn more general patterns

#feature importance improves interpretability of decision trees because it shows which variables contributes most
# to the model's decisions. this makes decision trees easier to explain than many other models.
