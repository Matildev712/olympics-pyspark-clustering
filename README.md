# Olympic Athlete Profiles with PySpark: PCA and Clustering

Using Apache Spark to explore historical Olympic Games data and to group athletes' participations into profiles based on physical characteristics, events and medals.

> Big Data Processing · BSc in Data Science, ISCTE · 2025/26
>
> **My contribution:** wrote the analysis code: data preparation in PySpark, PCA and clustering.

## What we did
1. **Data preparation in PySpark:** duplicates, data types, missing values; checks on athletes who competed in summer and winter Games or in several sports.
2. **Feature engineering:** one row per athlete × year × sport, with number of events, gold/silver/bronze medals, BMI, one-hot encoded sex and season, and standardised variables.
3. **PCA (Spark ML):** adequacy checks, choice of the number of components (explained variance, Kaiser criterion, elbow) and validation.
4. **Clustering:** K-Means with k chosen by silhouette score, cluster profiles by country, sport, sex and period, and separate clusterings for three historical periods.

![Silhouette score by number of clusters](figures/shilhouette_clusters.png)

## Repository structure
```
olympics_analysis.ipynb   final analysis notebook
olympics_analysis.py      same analysis as a Python script
experiments/              two alternative units of analysis (participation vs. athlete career)
figures/                  exploratory plots, PCA loadings and clustering evaluation
Dockerfile                Spark 3.5 + PySpark environment used in the course
```
The Olympics dataset (`olympics.csv`, about 36 MB) is not included.

## How to run
```bash
docker build -t course-spark .
docker run --rm -it -v "$PWD:/BigData" course-spark spark-submit olympics_analysis.py
```

## Tech stack
PySpark · Spark ML (PCA, K-Means) · pandas · NumPy · Plotly · Docker
