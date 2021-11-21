## Project goal

The goal of the project is to predict the cost of insurance for every person based on some his/her features such as `age`, `bmi`, `geographical location` and etc.

## Dataset

The dataset is downloaded from [Medical Cost Personal Datasets](https://www.kaggle.com/mirichoi0218/insurance) from the Kaggle. 

### Dataset columns

The field on the dataset are as following:

1. **age:** age of primary beneficiary
2. **sex:** insurance contractor gender, (female, male)
3. **bmi:** [Body mass index](https://en.wikipedia.org/wiki/Body_mass_index)
4. **children:** Number of children covered by health insurance
5. **smoker:** Smoking (True, False)
6. **region:** the beneficiary's residential area in the US, (northeast, southeast, southwest, northwest).

### Target feature

**charges:** Individual medical costs billed by health insurance, this column is the ```target feature``` for our neural-network. 
| Parameter of Charges | Value |
| ------------- | ------------- |
| min | 1121 |
| Max | 63770 |
| Standard deviation | 12105.48 |
| mean | 13269.93 |
|median|9381.5|

and the histogram of the charges is as below:

![Histogram of insurance charges](https://user-images.githubusercontent.com/4312244/142762030-6225c05a-e0e3-4388-840a-9fa14852696b.png)

### Pre-processing of dataset

Before we train our model using the dataset, we must:
1. Encode all the categorical features using `onehot` technique 
2. Scale all the numerical features so that, all of the have the same effect on the predictions.

We can meet both of the above goals using the following method on the `Dataset` class:
```    
   def process_data(x):
        column_transformer = self.get_column_transformer()
        column_transformer.fit(X=x)
        return column_transformer.transform(x)

    def get_column_transformer():
        return make_column_transformer(
            (MinMaxScaler(), ["age", "bmi", "children"]),                                    # Scale numerical features, except the target
            (OneHotEncoder(handle_unknown="ignore"), ["sex", "smoker", "region"])            # Encode the categorical features using Onehot  
        )
```

_**Note**_: that after applying the _**onehot**_ method, the number of fields are increased to _**11**_.

### Split data into train and test category

After, preprocessing the dataset, we break the dataset into **train** and **test** by the proportion of `.8` (for train) and `.2` (for test). The _**Scikit-learn library**_ facilitate it using the `train_test_split()` method. Here is the code which benefits the same method in our project:

```
from sklearn.model_selection import train_test_split

TEST_TRAIN_PORTION = 0.2

def get_train_test_datasets(x, target):
   return train_test_split(x, target, test_size=TEST_TRAIN_PORTION, random_state=42)

train_x, test_x, train_y, test_y = get_train_test_datasets(all_features_except_target, target_feature)
```


## Neural-Network

### Neural-Network architect

The number of hiden layers of the neural-network is obtained based on lots of experiments to get the best result. As we have `11` features, on the input layer, we have 11 nodes. Also, there is a single node on the output layer as well. All the nodes in the hiden layers work by `relu` function. Also, the `loss` and the `metrics` are both calculated based on `mae` and the **optimizer** is `Adamax`

### Callbacks

The maximum number of epochs is 10,000 but the number of epochs are managed using the `EarlyStopping((monitor='loss', patience=100)`. So, `loss` value is constantly monitored and incase in 100 consecutive epochs, the loss is not improved, then the training phase will be stopped. 

Additionally, the `ModelCheckpoint` save the trained model based on some intervals, so that the model can be loaded and used later.

```
callbacks = [tf.keras.callbacks.EarlyStopping(monitor='loss', patience=100),
             tf.keras.callbacks.ModelCheckpoint(filepath='./insurance-predictor.h5')]
history = insurance_model.fit(train_x, train_y, epochs=10000, callbacks=callbacks)
```

## Visualization of result

After almost 6,100 epochs the mae on train and test data is about 1200 

![MAE changes based on epochs](https://user-images.githubusercontent.com/4312244/142740618-52934719-75ae-408d-a0e7-47c730de2ad3.png)