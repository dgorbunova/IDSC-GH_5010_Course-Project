
# Predicting Hotel Booking Cancellations Using Machine Learning

Group members: Mariam AlMheiri, Lara Jaber, Daria Gorbunova, Jeneel Farrell

## Project Overview

This project investigates whether hotel reservations can be classified as cancelled or not cancelled using booking characteristics, and which factors are most useful for predicting cancellations. The goal is to help hotels identify reservations that may need follow-up.

The analysis uses the Hotel Booking Demand dataset, covering 119,390 reservations from a city hotel and a resort hotel in Portugal between 2015 and 2017. After cleaning, 118,563 records remain. The target variable is `is_canceled`.

We use chronological training (82,994 bookings), validation (17,784), and test (17,785) splits. Models and hyperparameters are selected using validation data, while the test set is reserved for final evaluation.

## Dataset

Source: [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), based on the dataset published by António, Almeida and Nunes (2019).

The original dataset is stored at `data/hotel_bookings.csv`.

The `data/` folder also contains:

- `hotel_bookings_cleaned.csv` : cleaned dataset.
- `train.csv` : training dataset.
- `val.csv` : validation dataset.
- `test.csv` : final testing dataset.

## Requirements

The project uses Python and Jupyter Notebook.

Install the required packages using:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyter ipykernel
```

The notebooks can be executed using VS Code with the Python and Jupyter extensions, or through Jupyter Notebook.

## Project Structure

```text
IDSC-GH_5010_Course-Project/
├── data/
│   ├── hotel_bookings.csv
│   ├── hotel_bookings_cleaned.csv
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_information_gain.ipynb
│   ├── 04_baselines.ipynb
│   ├── 05_logistic_regression.ipynb
│   ├── 06_knn.ipynb
│   ├── 07_full_decision_tree.ipynb
│   ├── 08_gradient_boosting_classifier.ipynb
│   ├── 09_kmeans.ipynb
│   ├── 10_final_evaluation.ipynb
│   └── 11_feature_engineering_comparison.ipynb
├── results/
├── src/
│   ├── data_preparation.py
│   ├── model_setup.py
│   ├── final_evaluation.py
│   └── parameter_grid_search_gb.py
└── README.md
```

## Running the Project

Open the project folder in VS Code or Jupyter Notebook.

Run the notebooks in numerical order, executing each notebook from top to bottom.

1. `01_data_preparation.ipynb` : Explore and clean the raw dataset, including missing values, duplicates and invalid records.

2. `02_feature_engineering.ipynb` : Create additional booking features and prepare the chronological training, validation and test splits.

3. `03_information_gain.ipynb` : Analyse feature relationships and information gain to identify potentially useful predictors.

4. `04_baselines.ipynb` : Evaluate three baseline approaches: majority class, rule-based classification and a decision stump.

5. `05_logistic_regression.ipynb` : Train and evaluate logistic regression models.

6. `06_knn.ipynb` : Train and evaluate K-nearest neighbors models.

7. `07_full_decision_tree.ipynb` : Train, tune and interpret a decision tree classifier.

8. `08_gradient_boosting_classifier.ipynb` : Investigate gradient boosting hyperparameters and evaluate the final selected model.

9. `09_kmeans.ipynb` : Explore booking clusters using K-Means and assess cluster characteristics and stability.

10. `10_final_evaluation.ipynb` : Compare validation results, evaluate all supervised models on the test set and simulate hotel follow-up strategies.

11. `11_feature_engineering_comparison.ipynb` : Compare Gradient Boosting performance with and without engineered features using validation data.

## Gradient Boosting Grid Search

The comprehensive gradient boosting grid search is implemented separately in:

`src/parameter_grid_search_gb.py`

We evaluated 240 hyperparameter configurations across maximum tree depth, learning rate, minimum samples per leaf and number of estimators.

The grid search results are saved in:

`results/gradient_boosting_grid.csv`

To reproduce the grid search, first run the data preparation and feature engineering notebooks, then execute the following command from the project root:

```bash
python src/parameter_grid_search_gb.py
```

The grid search is computationally expensive and does not need to be rerun if the saved results are available.

The selected configuration is fitted and evaluated in Notebook 08.

## Model Evaluation

We compare three baselines against four supervised machine learning models:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Gradient Boosting

Models are evaluated using accuracy, precision, recall, F1-score and ROC-AUC.

Hyperparameter tuning and model selection are performed using validation data. For final evaluation, the selected model configurations are refitted using training and validation data, then evaluated on the held-out test set.

K-Means is evaluated separately because it is an unsupervised clustering algorithm rather than a cancellation classifier.

## Results and Outputs

The `results/` folder contains the saved model results, figures and evaluation outputs.

Important files include:

- `04_baselines.csv` — baseline validation results.
- `05_logistic_regression.csv` — logistic regression validation results.
- `06_knn.csv` — KNN validation results.
- `07_decision_tree.csv` — decision tree validation results.
- `08_gradient_boosting.csv` — gradient boosting validation results.
- `gradient_boosting_grid.csv` — comprehensive grid search results.
- `final_validation_comparison.csv` — validation comparison across models and baselines.
- `final_test_comparison.csv` — final test performance comparison.
- `final_test_confusion_matrix.png` — confusion matrix for the final gradient boosting model.
- `follow_up_simulation.csv` — hotel follow-up simulation results.

## Hotel Follow-Up Simulation

To assess the practical usefulness of the selected model, we simulate a hotel that can follow up with 20% of its bookings. The model ranks reservations according to their predicted cancellation probabilities and selects the highest-risk 20%. We compare this strategy against randomly selecting the same number of reservations. The evaluation measures how many actual cancellations are identified, the precision among flagged bookings and the proportion of all cancellations captured. The 20% capacity is an illustrative assumption rather than an observed hotel policy. The simulation evaluates the model's ability to identify high-risk bookings. It does not establish whether contacting those guests would prevent cancellations.

## Limitations

The dataset contains historical hotel reservations from 2015–2017, so model performance may differ when applied to other hotels or periods. Some reservation characteristics may only be available close to check-in rather than at the original booking date. The analysis identifies predictive relationships between booking characteristics and cancellations, but these associations do not establish causation. The dataset also does not contain the monetary costs needed to quantify the financial benefits of model-based hotel interventions.
