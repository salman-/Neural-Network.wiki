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
7. **charges:** Individual medical costs billed by health insurance, this column is the ```target feature``` for our neural-network.

### Pre-processing of dataset

Before we train our model using the dataset, we must:
1. Encode all the categorical features using `onehot` technique 
2. Scale all the numerical features so that, all of the have the same effect on the predictions.

We can meet both of the above goals using the following method on the `Dataset` class:
```def get_column_transformer(self):
        return make_column_transformer(
            (MinMaxScaler(), ["age", "bmi", "children"]),                                   # Scale all numerical features, except target
            (OneHotEncoder(handle_unknown="ignore"), ["sex", "smoker", "region"]))          # Encode the categorical features by Onehot  
```

### Split data into train and test category

After, preprocessing the dataset, we break the dataset into **train** and **test** by the proportion of `.8` (for train) and `.2` (for test). The _**Scikit-learn library**_ facilitate it using the `train_test_split()` method. Here is the code which benefits the same method in our project:

```
from sklearn.model_selection import train_test_split

TEST_TRAIN_PORTION = 0.2

def get_train_test_datasets(x, target):
   return train_test_split(x, target, test_size=TEST_TRAIN_PORTION, random_state=42)

train_x, test_x, train_y, test_y = get_train_test_datasets(all_features_except_target, target_feature)
```


## Neural-Network architect

## Visualization of result