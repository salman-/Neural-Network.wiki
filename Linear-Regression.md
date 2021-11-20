## Project goal

We would like to have neural network which for every given `x` can predict a `y` in linear expression. 

## Dataset explanation

We define a _**linear**_ expression (`y=mx+b`) and feed it with an array of `0 <x < 2500` and the obtained array of `y` is the "**target feature**". The goal of the project is to predict the `y` value based on a given `x`. The whole data is splitted into `train` and `test` with the proportion of `4` to `1`.

## Architecture of neural-network

The input layer of the network has only one input as our linear expression has only one parameter (`x`) and in the second layer we have ten nodes which work by `activation="relu"`. Finally in the last layer, our output is obtained by a single node. Also, the `loss` and `metric` of this network are both `Mean Absolute Error (mae)`

Here is the visualization of of our netowrk:

![Architecture of a neural-network for linear regression](https://user-images.githubusercontent.com/4312244/142725081-fe797288-cff1-4d81-a6cc-f97ea63bdb97.png)

## Output and the visualization of output

After **250** epochs of training (on train data), the model loss and metric is equal **0.1250** and the result over the test-data is also as good as the train data (`metric and loss are almost 0.0`)

As we spend 80% of the whole data to train the model, the blue line which `0<x<2000` is the train result and we expect the predicted values for the `test_data (2000<x)` has the same **slope** and the **y-intercept** and the below line-chart confirms that the model can predict the `y` values accurately. 

Note that, although we have the labels for the test_data (as the **red** line), we are interested to obtain the **prediction** of the `y` values using the `model.predict(test_x)` and we expect that the red line (the true values for test_data) and the cutted green line (the predicted values) cover each other.

![Linear regression result](https://user-images.githubusercontent.com/4312244/142723813-a5bb1baf-099b-4f13-847b-c696f88c3593.png)