from sklearn.datasets import load_breast_cancer

feature_matrix_x,target_vector_y = load_breast_cancer(return_X_y=True) #load the data set into a target and feature matrix
print("feature matrix X shape:", feature_matrix_x.shape) #print the feature matrix shape
print("target vector y:",target_vector_y.shape) #print the target matrix shape

print("number of samples in class 0:", len(target_vector_y[target_vector_y == 0])) #print the amount of samples in the "0" class
print("number of samples in class 1:", len(target_vector_y[target_vector_y == 1])) #print the amount of samples in the "1" class

# this dataset is imbalanced because there are more samples in class 1(357) than in class 0(212)

# class balance is an important consideration for classification models to favor the majority class, since if
# they classify most classes as the majority class, they will have a higher accuracy since most of the samples are
# the majority class, but they will have a poor detection of the minority class.