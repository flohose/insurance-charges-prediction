## Goal

Can I predict how much a person's medical care will cost in a year, using only basic facts about them: their age, sex, BMI, number of children, whether they smoke, and where they live?

## Work log

### November 2 – Part 1: Prepare the data (`Src/01_prepare_data.py`)

- Loaded the raw data: 1,338 rows (one per person) and 7 columns, no missing values, 1 duplicate row.
- Removed the duplicate row: 1,338 → 1,337 rows.
- Converted `sex`, `smoker` and `region` to 0/1 columns with `get_dummies` (`drop_first=True`): 1,337 rows × 9 columns.
  - Reference groups: female, non-smoker and northeast.
  - A person with 0 in all three region columns is from the northeast.
- Saved the cleaned data as `Data/insurance_clean.csv`.

### November 3 – Part 2: Train the models (`Src/02_train_models.py`)

- Imported pandas (read the data), NumPy (math), matplotlib (figures) and scikit-learn (split, models, scores).
- Separated the data into:
  - **X** = the clues: age, bmi, children, sex_male, smoker_yes, region_northwest, region_southeast, region_southwest (1,337 × 8).
  - **y** = the answer to predict: yearly `charges` (1,337 values).
  - `charges` is kept out of X, so the model never sees the answer while it learns.
- Split the data randomly into:
  - **Training set, 70% (935 people):** the model learns from their clues and charges.
  - **Test set, 30% (402 people):** hidden while the model learns, then used to check its guesses against the real charges.
- I chose 70/30 instead of the usual 80/20 to get a bigger test set (402 people instead of 268), which gives a fairer check on people the model has never seen.
- The split is random because the rows have no dates or time order. `random_state=42` makes the split the same every run, so the results can be repeated.