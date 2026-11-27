from sklearn.model_selection import  train_test_split
from sklearn.linear_model import LinearRegression 


# sklearn: Scikit-learn package.
# model_selection: Module used for selecting and splitting data.
# train_test_split: Function used to divide data.   
# linear_model: Module containing linear models.
# LinearRegression: Algorithm used for predicting numerical values.


x=[[1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10]]

y=[20,30,40,50,60,
   70,80,90,100,110]


x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)


model= LinearRegression()

model.fit(x_train, y_train)

prediction =model.predict([[11]])
print(prediction)

accuracy=model.score(x_test, y_test)
print(accuracy) 