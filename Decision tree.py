import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd 

dataset = pd.read_csv(r"D:\FSDS  with   GEN AI   And Agent AI\Self Material\27[03]---\Social_Network_Ads.csv")
X = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, -1].values

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.20, random_state = 0)



from sklearn.tree import DecisionTreeClassifier
classifier = DecisionTreeClassifier()
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)

bias = classifier.score(X_train, y_train)

variance = classifier.score(X_test, y_test)
variance