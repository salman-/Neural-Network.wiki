# Project goal

We have two classes of circles (in a 2-d space) with blue and red colors. We are going to predict the class of any given `(x,y)`.

# Datasets

We use the [make_circle dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_circles.html) from `scikit-learn` library by calling the following method:

```
        coordinates, label = make_circles(n_sample, noise=0.03, random_state=42)
        self.dt = pd.DataFrame({"Coordinate_X": coordinates[:, 0], "Coordinate_Y": coordinates[:, 1], "Label": label})
```

The above code provide a pandas Dataframe with three columns, the `Coordinate_X` and `Coordinate_Y` are the `float` coordinates of the circles and the Label column specifies the class of the circle. Here is the scatter plot of the circles:

![Scatter plot of the circles](https://user-images.githubusercontent.com/4312244/142767057-4a498842-c3f3-4f24-b3a2-7a13bebd7cee.png)

## Neural-network architect

As we have only two inputs (`Coordinate_X` and `Coordinate_Y`) on the input layer we have two respective nodes and on the last layer, there is only one node. Additionally, as the problem is about `binary classification` the activation method on the output layer is `sigmoid` and the `loss` is `BinaryCrossentropy`. The `metric` is `Accuracy` as we are interested to the number of correct predictions.

```
# Create Neural-Network

model = tf.keras.models.Sequential()
model.add(Input(shape=(2,)))
model.add(Dense(100, activation="relu"))
model.add(Dense(10, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

# -------------------------------------------------
# Compile the network

model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(),
    optimizer=tf.keras.optimizers.Adam(),
    metrics=["accuracy"]
)
```

## Result

After 100 epochs, the `accuracy=1.0` and the `BinaryCrossentropy = 0.01` for both train and test dataset. The below line chart shows, how the value of the loss and metric was changed during each epochs.

![Metric and loss vs epochs](https://user-images.githubusercontent.com/4312244/142768604-130a09ac-bef7-4eb2-bd9b-52462e6ad2b0.png)


We use the `model.predict(dt.test)` to predict the labels for the test_data. Although, the `predict()` method returns an array of `probabilities`, we can apply a theresholdto obtain the labels of each pair coordinates as below:

`predicted_label = (predicted_label < 0.5)`

# Visualization of predictions

We changed the labels of the whole dataset to four different labels such as `"Test-External Circle"`, `"Test-Internal Circle"`,`"Train-Internal Circle"`, and `"Train-External Circle"` and then tried to draw an scatter plot of the whole dataset. We expect that the circles from **test datasets** and with **internal** label lays over the internal circles of the **train dataset** with **internal label** and same for the external circles.


As our accuracy=1.0 we can see that, all the predictions from the below image is correct.
![test data vs train data](https://user-images.githubusercontent.com/4312244/142769099-61ca2ba3-47c5-4b17-a5f4-72444bc6a4c9.png)