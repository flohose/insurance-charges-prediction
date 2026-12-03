# Predicting Medical Insurance Charges

*CSC 576 · Report 2 · Francine Lohose · Fall 2026*

## The question

Could I estimate how much someone's medical care will cost in a year from just a few basic facts about them?

The facts I used were age, sex, BMI, number of children, whether the person smokes, and which region they live in. The thing I'm predicting, `charges`, is a dollar amount, which makes this a regression problem.

## The short answer

Yes, fairly well. My best model, a random forest, was off by about **$2,600** per person on average. Guessing the average cost for everyone was off by about **$9,400**.

The biggest factor by far was **smoking**. After that came BMI and age. Sex, region and number of children barely mattered.

## The data

I used the [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) from Kaggle. Each row is one person with an insurance plan.

- 1,338 people and 7 columns
- No missing values
- One duplicate row, which I removed, leaving 1,337 people

The raw file is included as `Data/insurance_charges_prediction.csv`.

## Try it yourself

From the project folder, run:

    pip install -r requirements.txt
    python Src/01_prepare_data.py
    python Src/02_train_models.py

The first script cleans the data. The second trains the models and saves the results and figures. I ran it twice and got the same results both times.

## What's in here

    Data/       the raw data and the cleaned version (insurance_clean.csv)
    Src/        01_prepare_data.py and 02_train_models.py
    results/    model_results.csv: scores for every model
    figures/    charts of the data and the results

## Results

I tested each model on 402 people it had never seen during training.

| Model | Average miss (MAE) | RMSE | R² |
|---|---|---|---|
| Baseline: guess the average | $9,424 | $13,106 | 0.00 |
| Linear regression | $4,182 | $6,240 | 0.77 |
| Random forest | **$2,632** | **$4,832** | **0.86** |

The random forest won on every measure. It explains about 86% of the variation in what people pay.

## What I found

**Costs are lopsided.** Most people pay under about $15,000 a year. A small group pays far more, up to about $63,770, which gives the chart a long tail to the right.

![Distribution of charges](figures/charges_distribution.png)

**The model gets most people right, but it misses some by a lot.** Most predictions land close to the actual cost. The biggest misses are people who actually paid between about $15,000 and $35,000 but were predicted much lower. Those large misses are why RMSE, which punishes big errors more, is higher than MAE.

![Predicted vs. actual charges](figures/fig1_predicted_vs_actual.png)

**Smoking matters more than anything else.** Smoking alone accounts for 61% of the model's feature importance. BMI adds 21% and age adds 14%, so together these three make up about 96%.

![Feature importance](figures/fig2_feature_importance.png)

## How I did it

### Cleaning the data (Nov 2–3)

`Src/01_prepare_data.py`

- Loaded the data and checked it. Nothing was missing, and I removed one duplicate row.
- Turned the text columns (`sex`, `smoker` and `region`) into 0/1 columns so the models could use them. I used `get_dummies` with `drop_first=True`.
  - The reference groups are female, non-smoker and northeast. For example, someone with a 0 in all three region columns lives in the northeast.
- Saved a histogram of charges and the cleaned data (1,337 rows × 9 columns).

### Splitting the data (Nov 3)

`Src/02_train_models.py`

- Separated the **inputs** (age, BMI, children, sex, smoker and region) from the **answer** (`charges`). The model never sees the answer while it learns.
- Split people at random: 70% for training (935 people) and 30% for testing (402 people).
  - I picked 70/30 instead of the usual 80/20 to get a bigger test group, which gives a fairer check on people the model hasn't seen.
  - A random split works here because the data has no dates or time order. `random_state=42` keeps the split the same every run.

### Training the models (Nov 10)

- **Baseline:** predicted the training average ($13,035) for everyone. This is the score to beat.
- **Linear regression:** cut the average miss to $4,182.
- **Random forest** (`random_state=42`): cut it to $2,632, the best of the three.
- Saved all scores to `results/model_results.csv`.

### Making the figures (Nov 12)

- Plotted the distribution of charges, predicted vs. actual costs, and feature importance.
- Re-ran everything twice to confirm the results stay the same.
