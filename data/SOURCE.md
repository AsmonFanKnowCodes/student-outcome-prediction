# Student outcomes

[Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). Predict Students' Dropout and Academic Success. UCI Machine Learning Repository.](https://doi.org/10.24432/C5MC89) Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The included CSV is a modified subset. Columns were selected and renamed. It keeps the original course codes, schedule, first-semester totals, grade on the source's 0–20 scale, and outcome at the end of the normal program duration. Daytime is recorded as 1 and evening as 0. Each course code maps to one schedule. Enrolled means still registered at the observation date.

To reproduce the subset, extract [the source archive](https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip) and run `python prepare_data.py path/to/data.csv`.

[Study and definitions](https://www.mdpi.com/2306-5729/7/11/146) · [Kaggle mirror with different course codes](https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention).
