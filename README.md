# Student Outcome Prediction

Estimate dropout, continued enrollment, and graduation from first-semester academic records.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AsmonFanKnowCodes/student-outcome-prediction/blob/main/student_outcomes.ipynb)

| Model | Test accuracy | Macro F1 | Dropout recall |
| --- | ---: | ---: | ---: |
| Logistic regression | 69.17% | 64.08% | 62.55% |
| Histogram gradient boosting | 70.60% | 64.96% | 66.18% |

The test set contains 840 records from one Portuguese institution. Identical profiles stay in the same split. Use the estimates for exploration only.

Run `npm ci` and `npm run dev` to open the [local app](http://127.0.0.1:4410/). Run `python student_model.py` to retrain after installing `requirements.txt`.

[Data and license](data/SOURCE.md)
