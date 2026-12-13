
# # Configuração do ambiente

from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("JupyterPySparkTest")
    .master("local[*]")
    .getOrCreate()
)

print("Spark is ready")
print("Spark version:", spark.version)


spark.sparkContext.setLogLevel("ERROR")
log4j = spark.sparkContext._jvm.org.apache.log4j
log4j.LogManager.getRootLogger().setLevel(log4j.Level.ERROR)
from pyspark.sql import functions as F
import plotly.express as px
import pandas as pd
import numpy as np
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.feature import PCA
from pyspark.ml.feature import StandardScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pyspark.ml.clustering import BisectingKMeans
from pyspark.ml.evaluation import ClusteringEvaluator
import plotly.graph_objects as go
import pandas as pd




spark.catalog.clearCache()

# # Carregamento e exploração inicial dos dados

df_olympics = spark.read.csv(
    "/BigData/Projecto/data/olympics.csv", 
    header=True, 
    inferSchema=True, 
    quote='"',           
    escape='"',          
    multiLine=True,      
    ignoreLeadingWhiteSpace=True, 
    ignoreTrailingWhiteSpace=True 
)
df_olympics.show()
df_olympics.count()

# ### remoção dos duplicados

df_clean = df_olympics.dropDuplicates()
df_clean.count()

# ### passar para "integer" as colunas com variáveis numéricas

df_clean.printSchema()
df_clean = df_clean.withColumn("age", F.col("age").cast("int"))
df_clean = df_clean.withColumn("weight", F.col("weight").cast("int"))
df_clean = df_clean.withColumn("height", F.col("height").cast("int"))

df_clean.printSchema()
print(f"Linhas: {df_clean.count()} | Colunas: {len(df_clean.columns)}")

# ### tratar valores omissos

# Estatísticas descritivas das colunas numéricas
df_clean.select("Age", "Height", "Weight").describe().show()

# Contar nulos por coluna
null_counts = df_clean.select([
    F.count(F.when(F.col(c).isNull() | F.isnan(c), c)).alias(c)
    for c in ["Age", "Height", "Weight", "Sex", "Sport"]
])

null_counts.union(
    null_counts.select([
        F.round(F.col(c) / df_clean.count() * 100, 2).alias(c)
        for c in ["Age", "Height", "Weight", "Sex", "Sport"]
    ])
).show()

df_clean.groupBy("sex").count().show()
df_clean.groupBy("season").count().show()
df_clean.groupBy("medal").count().show()
# Substitui "sport" pelo nome exato da tua coluna (ex: "Sport", "desporto", etc.)
total_desportos = df_clean.select(F.countDistinct("sport")).collect()[0][0]

print(f"\nTotal de desportos:{total_desportos}")

# Substitui "sport" pelo nome exato da tua coluna (ex: "Sport", "desporto", etc.)
total_eventos = df_clean.select(F.countDistinct("event")).collect()[0][0]

print(f"\nTotal de eventos: {total_eventos}")

# Substitui "sport" pelo nome exato da tua coluna (ex: "Sport", "desporto", etc.)
total_equipas = df_clean.select(F.countDistinct("team")).collect()[0][0]

print(f"\nTotal de equipas: {total_equipas}")

# Substitui "sport" pelo nome exato da tua coluna (ex: "Sport", "desporto", etc.)
total_pais = df_clean.select(F.countDistinct("noc")).collect()[0][0]

print(f"\nTotal de paises: {total_pais}")

# Substitui "sport" pelo nome exato da tua coluna (ex: "Sport", "desporto", etc.)
total_jogos = df_clean.select(F.countDistinct("games")).collect()[0][0]

print(f"\nTotal de jogos: {total_jogos}")

#número de linhas com pelo menos 1 valor nulo
df_clean.filter(
    F.col("Age").isNull() | F.col("Height").isNull() | F.col("Weight").isNull()
).count()

total_por_ano = df_clean.groupBy("Year").count()

nulos_por_ano = df_clean.filter(
    F.col("Age").isNull() | F.col("Height").isNull() | F.col("Weight").isNull()
).groupBy("Year").count()

total_por_ano.join(nulos_por_ano, on="Year", how="left") \
    .select(
        F.col("Year"),
        F.coalesce(nulos_por_ano["count"], F.lit(0)).alias("nulos"),
        total_por_ano["count"].alias("total"),
        F.round(F.coalesce(nulos_por_ano["count"], F.lit(0)) / total_por_ano["count"] * 100, 2).alias("nulos_%")
    ).orderBy("Year").show(100)

# Criar coluna de década
df_clean = df_clean.withColumn("Decade", (F.col("Year") / 10).cast("int") * 10)

# Calcular medianas por Sport + Sex + Decade
medians = df_clean.groupBy("Sport", "Sex", "Decade").agg(
    F.percentile_approx("Age", 0.5).alias("med_Age"),
    F.percentile_approx("Height", 0.5).alias("med_Height"),
    F.percentile_approx("Weight", 0.5).alias("med_Weight")
)

# Imputar
df_imputed = df_clean.join(medians, on=["Sport", "Sex", "Decade"], how="left") \
    .withColumn("Age",    F.when(F.col("Age").isNull(),    F.col("med_Age")).otherwise(F.col("Age"))) \
    .withColumn("Height", F.when(F.col("Height").isNull(), F.col("med_Height")).otherwise(F.col("Height"))) \
    .withColumn("Weight", F.when(F.col("Weight").isNull(), F.col("med_Weight")).otherwise(F.col("Weight"))) \
    .drop("med_Age", "med_Height", "med_Weight")

# Verificar nulos restantes
df_imputed.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in ["Age", "Height", "Weight"]
]).show()

df_imputed.filter(
    F.col("Age").isNull() | F.col("Height").isNull() | F.col("Weight").isNull()
).count()

total_por_ano = df_imputed.groupBy("Year").count()

nulos_por_ano = df_imputed.filter(
    F.col("Age").isNull() | F.col("Height").isNull() | F.col("Weight").isNull()
).groupBy("Year").count()

total_por_ano.join(nulos_por_ano, on="Year", how="left") \
    .select(
        F.col("Year"),
        F.coalesce(nulos_por_ano["count"], F.lit(0)).alias("nulos"),
        total_por_ano["count"].alias("total"),
        F.round(F.coalesce(nulos_por_ano["count"], F.lit(0)) / total_por_ano["count"] * 100, 2).alias("nulos_%")
    ).orderBy("Year").show(100)

df_preprocessed = df_imputed.dropna(subset=["Age", "Height", "Weight"])
df_preprocessed.count()


df_preprocessed.filter(
    F.col("Age").isNull() | F.col("Height").isNull() | F.col("Weight").isNull()
).count()

# Estatísticas descritivas das colunas numéricas depois do pre-processamento
df_preprocessed.select("Age", "Height", "Weight").describe().show()

# Contar nulos por coluna
null_counts = df_preprocessed.select([
    F.count(F.when(F.col(c).isNull() | F.isnan(c), c)).alias(c)
    for c in ["Age", "Height", "Weight", "Sex", "Sport"]
])

# # Gráficos de apoio à análise exploratória

# 1. Calcular a Média e Desvio Padrão por Ano e Sexo
df_stats_tempo = df_preprocessed.groupBy("year", "sex").agg(
    F.avg(F.col("height").cast("float")).alias("media_altura"),
    F.stddev(F.col("height").cast("float")).alias("desvio_altura")
).orderBy("year")

# 2. Converter para Pandas
pdf_tempo = df_stats_tempo.toPandas()

# 3. Criar o Gráfico de Linha Interativo
fig = px.line(pdf_tempo, 
              x="year", 
              y="media_altura", 
              color="sex",
              title="Evolução da Altura Média dos Atletas (1896-2016)",
              labels={"year": "Ano da Edição", "media_altura": "Altura Média (cm)", "sex": "Sexo"},
              markers=True)

# 4. Linha vertical em 1994
fig.add_vline(
    x=1994,
    line_dash="dash",
    line_color="grey",
    annotation=dict(
        text="1994: início da alternância Verão/Inverno",
        font=dict(size=12, color="black"),
        yref="paper",
        y=0.6,
        xanchor="left"
    )
)

# 5. Anotação em 1920 sem linha
fig.add_annotation(
    x=1912,
    y=pdf_tempo[pdf_tempo["year"] == 1912]["media_altura"].mean(),
    text="1912",
    showarrow=False,
    xanchor="left",
    yanchor="bottom",
    font=dict(size=12, color="black")
)

fig.write_html("grafico_ev_altura.html", auto_open=False)
fig.show()

# 1. Agrupar por Ano e Sexo
genero_ano = df_preprocessed.groupBy("year", "sex").count().orderBy("year").toPandas()

# 2. Gráfico de Barras Empilhadas
fig = px.bar(genero_ano, x="year", y="count", color="sex",
             title="Evolução da Participação Feminina vs Masculina",
             labels={"year": "Ano", "count": "Total de Atletas", "sex": "Sexo"},
             barmode="stack") # "stack" para empilhar, "group" para barras lado a lado
fig.show()


df_preprocessed = df_preprocessed.withColumn(
    "medalhista",
    F.when(F.col("medal").isNull() | (F.col("medal") == "NA"), 
           "Sem medalha").otherwise("Com medalha")
)

medal_dist = df_preprocessed.groupBy("medalhista").count().toPandas()
total = medal_dist["count"].sum()
medal_dist["pct"] = (medal_dist["count"] / total * 100).round(1)
medal_dist["label"] = medal_dist["pct"].astype(str) + "%"

fig = px.bar(medal_dist.sort_values("count", ascending=False),
             x="medalhista", y="count",
             text="label",
             title="Distribuição de participações por resultado competitivo",
             labels={"medalhista": "", "count": "Nº participações"},
             color="medalhista",
             color_discrete_map={
                 "Sem medalha": "#4a90d9",
                 "Com medalha": "gold"
             })

fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False)
fig.write_html("distribuicao_medalhas.html", auto_open=False)
fig.show()


total = df_preprocessed.count()
sem_medalha = df_preprocessed.filter(
    F.col("medal").isNull() | (F.col("medal") == "NA")
).count()
print(f"Sem medalha: {sem_medalha} ({round(sem_medalha/total*100, 1)}%)")
print(f"Com medalha: {total - sem_medalha} ({round((total - sem_medalha)/total*100, 1)}%)")
print(f"Total: {total}")

# Mediana global
global_median = df_preprocessed.agg(F.percentile_approx("age", 0.5)).collect()[0][0]

# Mediana por desporto
age_by_sport = df_preprocessed.groupBy("sport") \
    .agg(F.percentile_approx("age", 0.5).alias("mediana_idade")) \
    .toPandas()

# Diferença em relação à mediana global
age_by_sport["diff"] = age_by_sport["mediana_idade"] - global_median

# Top 5 acima e top 5 abaixo
top5_above = age_by_sport.nlargest(5, "diff")
top5_below = age_by_sport.nsmallest(5, "diff")
df_plot = pd.concat([top5_above, top5_below]).sort_values("diff")

colors = ["#d62728" if d > 0 else "#1f77b4" for d in df_plot["diff"]]

fig = go.Figure()

# Linhas (de 0 até ao ponto)
for i, row in df_plot.iterrows():
    fig.add_shape(type="line",
                  x0=0, x1=row["diff"],
                  y0=row["sport"], y1=row["sport"],
                  line=dict(color="#aaaaaa", width=2))

# Pontos
fig.add_trace(go.Scatter(
    x=df_plot["diff"],
    y=df_plot["sport"],
    mode="markers+text",
    marker=dict(color=colors, size=14),
    text=df_plot["mediana_idade"].astype(int).astype(str) + " anos",
    textposition="middle right",
    showlegend=False
))

fig.add_vline(x=0, line_dash="dash", line_color="black", line_width=1.5,
              annotation_text=f"Mediana global: {int(global_median)} anos",
              annotation_position="top")

fig.update_layout(
    title="Desportos com atletas mais jovens e mais velhos face à mediana global",
    xaxis_title="Diferença à mediana global (anos)",
    yaxis_title="Desporto",
    height=500,
    plot_bgcolor="white"
)

fig.show()


# Mediana global
global_median_weight = df_preprocessed.agg(F.percentile_approx("weight", 0.5)).collect()[0][0]

# Mediana por desporto
weight_by_sport = df_preprocessed.groupBy("sport") \
    .agg(F.percentile_approx("weight", 0.5).alias("mediana_peso")) \
    .toPandas()

# Diferença em relação à mediana global
weight_by_sport["diff"] = weight_by_sport["mediana_peso"] - global_median_weight

# Top 5 acima e top 5 abaixo
top5_above = weight_by_sport.nlargest(5, "diff")
top5_below = weight_by_sport.nsmallest(5, "diff")
df_plot = pd.concat([top5_above, top5_below]).sort_values("diff")

colors = ["#d62728" if d > 0 else "#1f77b4" for d in df_plot["diff"]]

fig = go.Figure()

for i, row in df_plot.iterrows():
    fig.add_shape(type="line",
                  x0=0, x1=row["diff"],
                  y0=row["sport"], y1=row["sport"],
                  line=dict(color="#aaaaaa", width=2))

fig.add_trace(go.Scatter(
    x=df_plot["diff"],
    y=df_plot["sport"],
    mode="markers+text",
    marker=dict(color=colors, size=14),
    text=df_plot["mediana_peso"].round(1).astype(str) + " kg",
    textposition="middle right",
    showlegend=False
))

fig.add_vline(x=0, line_dash="dash", line_color="black", line_width=1.5,
              annotation_text=f"Mediana global: {round(global_median_weight, 1)} kg",
              annotation_position="top")

fig.update_layout(
    title="Desportos com atletas mais pesados e mais leves face à mediana global",
    xaxis_title="Diferença à mediana global (kg)",
    yaxis_title="Desporto",
    height=500,
    plot_bgcolor="white"
)

fig.show()

# # Preparação e tranformação dos dados

# verificar se há atletas que tenham participado em jogos de verão e de inverno

athletes_both = df_preprocessed.groupBy("name") \
    .agg(F.collect_set("season").alias("seasons")) \
    .filter(F.array_contains(F.col("seasons"), "Summer") & 
            F.array_contains(F.col("seasons"), "Winter"))

print(f"Atletas que competiram em ambas as épocas: {athletes_both.count()}")
athletes_both.show(20, truncate=False)

# verificar se há atletas que tenham participado em mais do que um deporto diferente
athletes_multisport = df_preprocessed.groupBy("id") \
    .agg(F.first("name").alias("name"),
         F.collect_set("sport").alias("sports"),
         F.size(F.collect_set("sport")).alias("n_sports")) \
    .filter(F.col("n_sports") > 1) \
    .orderBy(F.col("n_sports").desc())

print(f"Atletas que competiram em mais de 1 desporto: {athletes_multisport.count()}")
athletes_multisport.show(20, truncate=False)

# verificar se há desportos comuns aos jogos de verão e de inverno




summer_sports = df_preprocessed.filter(F.col("season") == "Summer").select("sport").distinct()
winter_sports = df_preprocessed.filter(F.col("season") == "Winter").select("sport").distinct()

common_sports = summer_sports.intersect(winter_sports)

print(f"Desportos comuns: {common_sports.count()}")
common_sports.show(truncate=False)

common_sports_list = [row["sport"] for row in common_sports.collect()]

df_preprocessed.filter(F.col("sport").isin(common_sports_list)) \
    .groupBy("sport", "year", "season") \
    .count() \
    .orderBy("sport", "year", "season") \
    .show(100, truncate=False)

# ### preparação da bd para PCA

# criação das colunas number_events, gold, silver, bronze, medals_acc, BMI e agrupamento de linhas por atleta, por ano, por desporto

df_athletes = df_preprocessed.groupBy("id", "name", "year", "season", "sport", "sex") \
    .agg(
        F.first("age").alias("age"),
        F.first("height").alias("height"),
        F.first("weight").alias("weight"),
        F.first("team").alias("team"),
        F.first("noc").alias("noc"),
        F.first("city").alias("city"),
        F.countDistinct("event").alias("number_events"),
        F.count(F.when(F.col("medal") == "Gold", 1)).alias("gold"),
        F.count(F.when(F.col("medal") == "Silver", 1)).alias("silver"),
        F.count(F.when(F.col("medal") == "Bronze", 1)).alias("bronze")
    ) \
    .orderBy("id", "year")

from pyspark.sql.window import Window

window = Window.partitionBy("id", "sport").orderBy("year").rowsBetween(Window.unboundedPreceding, Window.currentRow)

df_athletes = df_athletes \
    .withColumn("medals_acc", F.sum(F.col("gold") + F.col("silver") + F.col("bronze")).over(window)) \
    .withColumn("BMI", F.round(F.col("weight") / ((F.col("height") / 100) ** 2), 2))

print(f"Linhas: {df_athletes.count()}")
df_athletes.show()

# one hot encoding das variáveis sex e season
df_encoded = df_athletes \
    .withColumn("Summer", F.when(F.col("season") == "Summer", 1).otherwise(0)) \
    .withColumn("Winter", F.when(F.col("season") == "Winter", 1).otherwise(0)) \
    .withColumn("Male",   F.when(F.col("sex") == "M", 1).otherwise(0)) \
    .withColumn("Female", F.when(F.col("sex") == "F", 1).otherwise(0)) \
    .drop("season", "sex")

df_encoded.show()


df_encoded.select(
    F.sum("Summer").alias("Summer"),
    F.sum("Winter").alias("Winter"),
    F.sum("Male").alias("Male"),
    F.sum("Female").alias("Female")
).show()

# remoção da categoria de referência
df_encoded = df_encoded.drop("Summer", "Male")
df_encoded.show()

# dataset de perfil e dataset de input
df_profile = df_athletes.select("id", "name", "sport", "team", "noc", "city")

df_input = df_encoded.select("year", "age", "height", "weight", 
                              "number_events", "gold", "silver", "bronze", 
                              "medals_acc", "BMI", "Winter", "Female")

print(f"df_profile: {df_profile.count()} linhas | {len(df_profile.columns)} colunas")
print(f"df_input: {df_input.count()} linhas | {len(df_input.columns)} colunas")

df_input.show()


# Estatísticas descritivas das colunas numéricas depois do pre-processamento
df_athletes.select("age", "height", "weight", "BMI").describe().show()


feature_cols = ["age", "height", "weight", "year", "number_events", "gold", "silver", "bronze", "medals_acc", "BMI", "Winter", "Female"]
corr_pd = df_encoded.select(feature_cols).toPandas()
corr_matrix = corr_pd.corr()

fig = go.Figure(data=go.Heatmap(
    z=corr_matrix.values,
    x=corr_matrix.columns.tolist(),
    y=corr_matrix.index.tolist(),
    text=corr_matrix.round(2).values,
    texttemplate="%{text}",
    textfont=dict(size=14),
    colorscale="RdBu_r",
    zmin=-1, zmax=1,
    reversescale=False
))
fig.update_layout(
    title="Matriz de Correlações",
    width=1000,
    height=1000,
    xaxis=dict(tickfont=dict(size=19), tickangle=45),
    yaxis=dict(tickfont=dict(size=18))
)
fig.update_traces(textfont_size=16)

# standartização do peso e da altura

# Estatísticas por sexo + sport + decade (coluna temporária)
df_std = df_encoded.withColumn("decade_tmp", (F.col("year") / 10).cast("int") * 10)

# Estatísticas por sexo + sport + decade
stats = df_std.groupBy("Female", "sport", "decade_tmp").agg(
    F.mean("height").alias("mean_height"),
    F.stddev("height").alias("std_height"),
    F.mean("weight").alias("mean_weight"),
    F.stddev("weight").alias("std_weight"),
    F.mean("BMI").alias("mean_BMI"),
    F.stddev("BMI").alias("std_BMI")
)
df_std = df_std.join(stats, on=["Female", "sport", "decade_tmp"], how="left") \
    .withColumn("height_std", F.round((F.col("height") - F.col("mean_height")) / F.col("std_height"), 3)) \
    .withColumn("weight_std", F.round((F.col("weight") - F.col("mean_weight")) / F.col("std_weight"), 3)) \
    .withColumn("BMI_std",    F.round((F.col("BMI")    - F.col("mean_BMI"))    / F.col("std_BMI"),    3)) \
    .drop("mean_height", "std_height", "mean_weight", "std_weight", "mean_BMI", "std_BMI")

# Fallback 1: sexo + sport
stats_fallback = df_std.groupBy("Female", "sport").agg(
    F.mean("height").alias("mean_height_fb"),
    F.stddev("height").alias("std_height_fb"),
    F.mean("weight").alias("mean_weight_fb"),
    F.stddev("weight").alias("std_weight_fb"),
    F.mean("BMI").alias("mean_BMI_fb"),
    F.stddev("BMI").alias("std_BMI_fb")
)
df_std = df_std.join(stats_fallback, on=["Female", "sport"], how="left") \
    .withColumn("height_std",
        F.when(F.col("height_std").isNull() | F.isnan("height_std"),
               F.round((F.col("height") - F.col("mean_height_fb")) / F.col("std_height_fb"), 3))
        .otherwise(F.col("height_std"))) \
    .withColumn("weight_std",
        F.when(F.col("weight_std").isNull() | F.isnan("weight_std"),
               F.round((F.col("weight") - F.col("mean_weight_fb")) / F.col("std_weight_fb"), 3))
        .otherwise(F.col("weight_std"))) \
    .withColumn("BMI_std",
        F.when(F.col("BMI_std").isNull() | F.isnan("BMI_std"),
               F.round((F.col("BMI") - F.col("mean_BMI_fb")) / F.col("std_BMI_fb"), 3))
        .otherwise(F.col("BMI_std"))) \
    .drop("mean_height_fb", "std_height_fb", "mean_weight_fb", "std_weight_fb", "mean_BMI_fb", "std_BMI_fb")

# Fallback 2: só por sexo
stats_fallback2 = df_std.groupBy("Female").agg(
    F.mean("height").alias("mean_height_fb2"),
    F.stddev("height").alias("std_height_fb2"),
    F.mean("weight").alias("mean_weight_fb2"),
    F.stddev("weight").alias("std_weight_fb2"),
    F.mean("BMI").alias("mean_BMI_fb2"),
    F.stddev("BMI").alias("std_BMI_fb2")
)
df_std = df_std.join(stats_fallback2, on="Female", how="left") \
    .withColumn("height_std",
        F.when(F.col("height_std").isNull() | F.isnan("height_std"),
               F.round((F.col("height") - F.col("mean_height_fb2")) / F.col("std_height_fb2"), 3))
        .otherwise(F.col("height_std"))) \
    .withColumn("weight_std",
        F.when(F.col("weight_std").isNull() | F.isnan("weight_std"),
               F.round((F.col("weight") - F.col("mean_weight_fb2")) / F.col("std_weight_fb2"), 3))
        .otherwise(F.col("weight_std"))) \
    .withColumn("BMI_std",
        F.when(F.col("BMI_std").isNull() | F.isnan("BMI_std"),
               F.round((F.col("BMI") - F.col("mean_BMI_fb2")) / F.col("std_BMI_fb2"), 3))
        .otherwise(F.col("BMI_std"))) \
    .drop("mean_height_fb2", "std_height_fb2", "mean_weight_fb2", "std_weight_fb2", "mean_BMI_fb2", "std_BMI_fb2") \
    .drop("decade_tmp")

df_std = df_std.select("year", "age", "height_std", "weight_std",
                       "number_events", "gold", "silver", "bronze",
                       "medals_acc", "BMI_std", "Winter", "Female")
df_std.show()

# standartização do IMC e do ano

# Standardizar year globalmente
stats_global = df_std.agg(
    F.mean("year").alias("mean_year"),
    F.stddev("year").alias("std_year")
).collect()[0]

df_std = df_std \
    .withColumn("year_std", F.round((F.col("year") - stats_global["mean_year"]) / stats_global["std_year"], 3))

df_std.show()

# Standardizar as restantes variáveis globalmente
cols_to_std = ["age", "number_events", "gold", "silver", "bronze", "medals_acc"]

stats_remaining = df_std.agg(
    *[F.mean(c).alias(f"mean_{c}") for c in cols_to_std],
    *[F.stddev(c).alias(f"std_{c}") for c in cols_to_std]
).collect()[0]

for c in cols_to_std:
    df_std = df_std.withColumn(
        f"{c}_std",
        F.round((F.col(c) - stats_remaining[f"mean_{c}"]) / stats_remaining[f"std_{c}"], 3)
    )

df_std = df_std.drop("age", "number_events", "gold", "silver", "bronze", "medals_acc")
df_std = df_std.cache()
df_std.show()

# # PCA

# ### verificar se a nossa base de dados é adequada para PCA
pdf_std = df_std.toPandas()

feature_cols = ["age", "height", "weight", "year", "number_events", "gold", "silver", "bronze", "medals_acc", "BMI", "Winter", "Female"]
pdf_input = df_encoded.select(feature_cols).toPandas()

# ---- Teste de Bartlett ----
def bartlett_sphericity(df):
    n = df.shape[0]
    p = df.shape[1]
    corr = df.corr().values
    det = np.linalg.det(corr)
    chi2 = -((n - 1) - (2 * p + 5) / 6) * np.log(det)
    dof = p * (p - 1) / 2
    # p-value com distribuição chi2 implementada com numpy
    from math import gamma, exp, log
    def chi2_sf(x, k):
        # Aproximação para p-value
        return 1 - (1 - exp(-x/2) * sum([(x/2)**i / gamma(i+1) for i in range(int(k//2))]))
    p_value = chi2_sf(chi2, dof)
    return chi2, p_value

# ---- Teste KMO ----
def kmo(df):
    corr = df.corr().values
    corr_inv = np.linalg.inv(corr)
    nvar = corr.shape[0]

    A = np.zeros((nvar, nvar))
    for i in range(nvar):
        for j in range(nvar):
            A[i, j] = -(corr_inv[i, j] / np.sqrt(corr_inv[i, i] * corr_inv[j, j]))
    np.fill_diagonal(A, 1)

    kmo_num = np.sum(corr ** 2) - np.sum(np.diag(corr) ** 2)
    kmo_den = kmo_num + np.sum(A ** 2) - np.sum(np.diag(A) ** 2)
    return kmo_num / kmo_den

chi2, p_value = bartlett_sphericity(pdf_input)
kmo_value = kmo(pdf_input)

print(f"Teste de Bartlett:")
print(f"  Chi2:    {chi2:.4f}")
print(f"  p-value: {p_value:.6f}")
print(f"  Resultado: {'✓ Rejeita H0 — correlações significativas' if p_value < 0.05 else '✗ Não rejeita H0'}")

print(f"\nKMO: {kmo_value:.4f}")
if kmo_value >= 0.9:
    print("  Interpretação: Excelente")
elif kmo_value >= 0.8:
    print("  Interpretação: Bom")
elif kmo_value >= 0.7:
    print("  Interpretação: Médio")
elif kmo_value >= 0.6:
    print("  Interpretação: Medíocre")
else:
    print("  Interpretação: Inaceitável para PCA")


def kmo_per_variable(df):
    corr = df.corr().values
    corr_inv = np.linalg.inv(corr)
    nvar = corr.shape[0]

    A = np.zeros((nvar, nvar))
    for i in range(nvar):
        for j in range(nvar):
            A[i, j] = -(corr_inv[i, j] / np.sqrt(corr_inv[i, i] * corr_inv[j, j]))
    np.fill_diagonal(A, 1)

    kmo_per_var = []
    for i in range(nvar):
        kmo_i = (np.sum(corr[:, i]**2) - corr[i, i]**2) / \
                (np.sum(corr[:, i]**2) - corr[i, i]**2 + np.sum(A[:, i]**2) - A[i, i]**2)
        kmo_per_var.append(kmo_i)

    return pd.DataFrame({
        "variavel": df.columns.tolist(),
        "KMO": [round(k, 4) for k in kmo_per_var]
    }).sort_values("KMO")

kmo_per_variable(pdf_std).to_string(index=False)
print(kmo_per_variable(pdf_input).to_string(index=False))

# ### determinar o nº adequado de componentes


feature_cols = ["year_std", "age_std", "height_std", "weight_std", "number_events_std",
                "gold_std", "silver_std", "bronze_std", "medals_acc_std", "BMI_std", "Winter", "Female"]

# Montar vetor de features
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df_assembled = assembler.transform(df_std)

# PCA
pca = PCA(k=12, inputCol="features", outputCol="pca_features")
pca_model = pca.fit(df_assembled)

#variância explicada
explained_variance = pca_model.explainedVariance
for i, var in enumerate(explained_variance):
    print(f"PC{i+1}: {round(var*100, 2)}% | Acumulada: {round(sum(explained_variance[:i+1])*100, 2)}%")
# Critério de Kaiser (eigenvalues > 1)
n_vars = len(feature_cols)
eigenvalues = [var * n_vars for var in explained_variance]

print("Critério de Kaiser (eigenvalue > 1):")
for i, (ev, var) in enumerate(zip(eigenvalues, explained_variance)):
    kaiser = "✓" if ev > 1 else "✗"
    print(f"  PC{i+1}: eigenvalue = {round(ev, 4)} {kaiser} | variância = {round(var*100, 2)}%")

n_kaiser = sum(1 for ev in eigenvalues if ev > 1)
print(f"\nNúmero de componentes a reter (Kaiser): {n_kaiser}")

# Scree Plot
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=[f"PC{i+1}" for i in range(n_vars)],
    y=eigenvalues,
    mode="lines+markers",
    marker=dict(size=10, color="#1f77b4"),
    line=dict(width=2),
    name="Eigenvalue"
))

fig.add_hline(y=1, line_dash="dash", line_color="red",
              annotation_text="Kaiser (eigenvalue = 1)",
              annotation_position="top right")

fig.update_layout(
    title="Scree Plot — Critério de Kaiser",
    xaxis_title="Componente Principal",
    yaxis_title="Eigenvalue",
    plot_bgcolor="white",
    height=500
)

fig.show()

# variância explicada -> 5 componentes
# 
# critério de kaiser -> 6 componentes
# 
# cotovelo -> inconclusivo

# ### Validação


def get_loadings(pca_model, feature_cols, k):
    loadings = pca_model.pc.toArray()
    df_loadings = pd.DataFrame(
        loadings[:, :k],
        index=feature_cols,
        columns=[f"PC{i+1}" for i in range(k)]
    )
    return df_loadings

# Testar com 3, 5 e 6 componentes
for k in [4,5, 6]:
    print(f"\n{'='*60}")
    print(f"Loadings com {k} componentes:")
    print(f"{'='*60}")
    print(get_loadings(pca_model, feature_cols, k).round(3).to_string())




def varimax(loadings, max_iter=1000, tol=1e-6):
    """Rotação Varimax"""
    n, k = loadings.shape
    rotation = np.eye(k)
    
    for _ in range(max_iter):
        old_rotation = rotation.copy()
        for i in range(k):
            for j in range(i+1, k):
                x = loadings @ rotation
                u = x[:, i]**2 - x[:, j]**2
                v = 2 * x[:, i] * x[:, j]
                A = np.sum(u)
                B = np.sum(v)
                C = np.sum(u**2 - v**2)
                D = 2 * np.sum(u * v)
                num = D - 2*A*B/n
                den = C - (A**2 - B**2)/n
                theta = np.arctan2(num, den) / 4
                rot = np.eye(k)
                rot[i, i] = np.cos(theta)
                rot[j, j] = np.cos(theta)
                rot[i, j] = -np.sin(theta)
                rot[j, i] = np.sin(theta)
                rotation = rotation @ rot
        
        if np.max(np.abs(rotation - old_rotation)) < tol:
            break
    
    return loadings @ rotation

# Extrair loadings completos
loadings_full = pca_model.pc.toArray()

for k in [4,5, 6]:
    print(f"\n{'='*60}")
    print(f"Loadings Varimax com {k} componentes:")
    print(f"{'='*60}")
    
    loadings_k = loadings_full[:, :k]
    loadings_rotated = varimax(loadings_k)
    
    df_loadings = pd.DataFrame(
        loadings_rotated,
        index=feature_cols,
        columns=[f"PC{i+1}" for i in range(k)]
    )
    print(df_loadings.round(3).to_string())

# Extrair loadings com 5 componentes e aplicar Varimax
loadings_full = pca_model.pc.toArray()
loadings_k = loadings_full[:, :4]
loadings_rotated = varimax(loadings_k)

df_loadings_4 = pd.DataFrame(
    loadings_rotated,
    index=feature_cols,
    columns=[f"PC{i+1}" for i in range(4)]
)

print("Loadings Varimax com 4 componentes:")
print(df_loadings_4.round(3).to_string())

# Aplicar a rotação ao dataset
loadings_rotated_spark = loadings_rotated.T
df_pca = pca_model.transform(df_assembled)

# Extrair as 5 componentes e aplicar rotação varimax
from pyspark.ml.functions import vector_to_array

df_pca = df_pca.withColumn("pca_array", vector_to_array("pca_features")) \
    .select(
        "*",
        *[F.col("pca_array")[i].alias(f"PC{i+1}") for i in range(5)]
    ).drop("pca_array", "pca_features", "features")

df_pca.show(5)

# ── Extrair loadings com 4 componentes e aplicar Varimax ──────────────────────
# Fixar explicitamente k=4 antes de aplicar ao dataset
loadings_k = loadings_full[:, :4]
loadings_rotated = varimax(loadings_k)
loadings_rotated_spark = loadings_rotated.T

# Só depois aplicas ao df_pca

df_loadings_4 = pd.DataFrame(
    loadings_rotated,
    index=feature_cols,
    columns=["PC1", "PC2", "PC3", "PC4"]
)

# ── Heatmap ───────────────────────────────────────────────────────────────────
fig = px.imshow(
    df_loadings_4,
    text_auto=".2f",          # mostra os valores nas células
    color_continuous_scale="RdBu_r",   # vermelho=positivo, azul=negativo
    zmin=-1, zmax=1,          # escala simétrica
    aspect="auto",
    title="Loadings dos 4 Componentes Principais (Varimax)"
)

fig.update_layout(
    xaxis_title="Componente Principal",
    yaxis_title="Variável",
    coloraxis_colorbar=dict(title="Loading"),
    width=750,
    height=520
)

fig.show()

df_athletes.groupBy("year").agg(
    F.avg("number_events").alias("avg_events")
).orderBy("year").show(50)




df_preprocessed.groupBy("medal").agg(
    F.round(F.avg("age"),    2).alias("avg_age"),
    F.round(F.avg("height"), 2).alias("avg_height"),
    F.round(F.avg("weight"), 2).alias("avg_weight"),
    F.round(F.avg("year"),   2).alias("avg_year"),
    F.count("*").alias("n")
).orderBy("medal").show()

# # Clustering K-means

# ### Testar ks de 2 a 10 não incluido


log4j = spark.sparkContext._jvm.org.apache.log4j
log4j.LogManager.getRootLogger().setLevel(log4j.Level.ERROR)

# Colunas das componentes principais (já criadas na célula anterior)
pca_cols = ["PC1", "PC2", "PC3", "PC4"]

# Montar vetor de features com as 5 PCs
from pyspark.ml.feature import VectorAssembler
assembler_cluster = VectorAssembler(inputCols=pca_cols, outputCol="features_cluster")
df_cluster = assembler_cluster.transform(df_pca)

# Valores de k a testar
k_values = list(range(2, 10))

evaluator = ClusteringEvaluator(
    featuresCol="features_cluster",
    predictionCol="prediction",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

results = []
for k in k_values:
    model = KMeans(
        k=k, seed=42,
        featuresCol="features_cluster",
        predictionCol="prediction"
    ).fit(df_cluster)
    
    df_tmp = model.transform(df_cluster)
    training_cost = float(model.summary.trainingCost)
    silhouette = float(evaluator.evaluate(df_tmp))
    results.append((k, training_cost, silhouette))

for r in results:
    print(f"k={r[0]}, trainingCost={r[1]:.4f}, silhouette={r[2]:.4f}")

results_df = spark.createDataFrame(results, ["k", "training_cost", "silhouette"])
p_df = results_df.orderBy("k").toPandas()

fig_cost = px.line(p_df, x="k", y="training_cost", markers=True,
                   title="Método do Cotovelo",
                   labels={"k": "Número de clusters (k)", "training_cost": "Training cost"})
fig_cost.show()

fig_silhouette = px.line(p_df, x="k", y="silhouette", markers=True,
                         title="Silhouette Score",
                         labels={"k": "Número de clusters (k)", "silhouette": "Silhouette score"})
fig_silhouette.show()

# ### K-Means com K=8

# Definir k com base nos gráficos acima
k_selected = 8  # ajustar após análise dos gráficos

kmeans = KMeans(
    k=k_selected, seed=42,
    featuresCol="features_cluster",
    predictionCol="prediction"
)
kmeans_model = kmeans.fit(df_cluster)
df_kmeans = kmeans_model.transform(df_cluster)

# Distribuição por cluster
df_kmeans.groupBy("prediction").count().orderBy("prediction").show()

# Centróides no espaço PCA
centroids = kmeans_model.clusterCenters()
for i, c in enumerate(centroids):
    print(f"Centroid {i}: {c}")

# ### Medias dos clusters

numeric_cols = ["year_std", "age_std", "height_std", "weight_std",
                "number_events_std", "gold_std", "silver_std",
                "bronze_std", "medals_acc_std", "BMI_std"]

df_com_cluster = df_kmeans.select(*pca_cols, "prediction", *numeric_cols)

df_com_cluster.groupBy("prediction") \
    .avg(*numeric_cols) \
    .select("prediction", *[F.round(F.col(f"avg({c})"), 3).alias(c) for c in numeric_cols]) \
    .orderBy("prediction") \
    .show(truncate=False)

# ###  Avaliar qualidade dos clusters

# Distâncias intra e inter-cluster completas

centroids = kmeans_model.clusterCenters()

df_eval = df_kmeans.withColumn("features_array", vector_to_array("features_cluster"))

def dist_to_centroid(features, centroid):
    return float(np.sqrt(sum((a - b)**2 for a, b in zip(features, centroid))))

# Intra-cluster (coesão)
print("=" * 50)
print("Distâncias intra-cluster (coesão):")
print("=" * 50)
intra = {}
for c in range(8):
    centroid = centroids[c]
    avg_dist = df_eval.filter(F.col("prediction") == c).rdd.map(
        lambda row: dist_to_centroid(row["features_array"], centroid)
    ).mean()
    intra[c] = avg_dist
    print(f"  Cluster {c}: {avg_dist:.4f}")

# Inter-cluster (separação)
print("\n" + "=" * 50)
print("Distâncias inter-cluster (separação):")
print("=" * 50)
inter = {}
for i in range(8):
    for j in range(i+1, 8):
        dist = float(np.sqrt(sum((a-b)**2 for a,b in zip(centroids[i], centroids[j]))))
        inter[(i,j)] = dist
        print(f"  Cluster {i} <-> Cluster {j}: {dist:.4f}")

# Rácio separação/coesão (quanto maior melhor)
print("\n" + "=" * 50)
print("Rácio inter/intra (quanto maior melhor):")
print("=" * 50)
for i in range(8):
    for j in range(i+1, 8):
        racio = inter[(i,j)] / ((intra[i] + intra[j]) / 2)
        print(f"  Cluster {i} <-> Cluster {j}: {racio:.4f}")


# ### avaliar variaveis de prefil nos clusters

# df_athletes tem id na mesma ordem que df_kmeans
# adiciona id ao df_std antes da PCA — só precisas de repetir a linha do select

df_std_com_id = df_encoded.select(
    "id", "year", "age", "height", "weight",
    "number_events", "gold", "silver", "bronze",
    "medals_acc", "BMI", "Winter", "Female"
)


from pyspark.sql.types import LongType

# Adicionar índice determinístico
def add_index(df):
    return df.rdd.zipWithIndex() \
        .map(lambda x: x[0] + (x[1],)) \
        .toDF(df.columns + ["_idx"])

df_kmeans_idx  = add_index(df_kmeans)
df_profile_idx = add_index(df_profile)

df_final = df_kmeans_idx.join(
    df_profile_idx.select("_idx", "noc", "sport"),
    on="_idx",
    how="left"
)

# Confirmar que não há nulos
df_final.filter(F.col("noc").isNull()).count()

# distribuição geogrfaica




# países por cluster
df_final.groupBy("prediction", "noc").count() \
    .orderBy("prediction", F.col("count").desc()).show(30)


# distribuição por desportos




# desportos por cluster
df_final.groupBy("prediction", "sport").count() \
    .orderBy("prediction", F.col("count").desc()).show(60)

# Evolução ao longo do tempo




df_kmeans.groupBy("year_std", "prediction").count() \
    .orderBy("year_std", "prediction").show(100)

# Genero por cluster




df_kmeans.groupBy("prediction", "Female").count() \
    .orderBy("prediction", "Female").show()

# % de cada pais num cluster




# Total de participações por país
total_por_pais = df_final.groupBy("noc").count().withColumnRenamed("count", "total")

# Participações no cluster 1 (medalhistas) por país
cluster1_por_pais = df_final.filter(F.col("prediction") == 1) \
    .groupBy("noc").count().withColumnRenamed("count", "no_cluster1")

# Juntar e calcular taxa
taxa_elite = total_por_pais.join(cluster1_por_pais, on="noc", how="left") \
    .fillna(0, subset=["no_cluster1"]) \
    .withColumn("taxa_elite", F.round(F.col("no_cluster1") / F.col("total") * 100, 1)) \
    .filter(F.col("total") > 100) \
    .orderBy(F.col("taxa_elite").desc())

taxa_elite.show(20)




# Cluster dominante por desporto
from pyspark.sql.window import Window

w = Window.partitionBy("sport")

df_sport_cluster = df_final.groupBy("sport", "prediction").count() \
    .withColumn("total_sport", F.sum("count").over(w)) \
    .withColumn("pct", F.round(F.col("count") / F.col("total_sport") * 100, 1)) \
    .orderBy("sport", F.col("count").desc())

df_sport_cluster.show(60)

# Confirmar se desporto e pais não influenciam os clusters




def chi_square_cramers(df, cluster_col, var_col, label):
    contingency = df.groupBy(cluster_col, var_col).count().toPandas()
    pivot = contingency.pivot(index=cluster_col, columns=var_col, values='count').fillna(0)
    
    observed = pivot.values
    row_totals = observed.sum(axis=1, keepdims=True)
    col_totals = observed.sum(axis=0, keepdims=True)
    total = observed.sum()
    expected = (row_totals @ col_totals) / total
    
    chi2 = np.sum((observed - expected)**2 / np.where(expected > 0, expected, 1))
    r, c = observed.shape
    df_stat = (r-1) * (c-1)
    v = np.sqrt(chi2 / (total * (min(r,c) - 1)))
    
    print(f"\n=== {label} ===")
    print(f"Chi2 = {chi2:.2f} | gl = {df_stat}")
    print(f"V de Cramér = {v:.4f}")
    if v < 0.1:
        print("→ Associação negligenciável (distribuição praticamente uniforme)")
    elif v < 0.3:
        print("→ Associação fraca")
    else:
        print("→ Associação moderada a forte")
    
    return chi2, df_stat, v




chi_square_cramers(df_final, "prediction", "noc", "Clusters principais vs País")
chi_square_cramers(df_final, "prediction", "sport", "Clusters principais vs Desporto")
chi_square_cramers(df_kmeans, "prediction", "Winter", "Clusters principais vs Season")
chi_square_cramers(df_kmeans, "prediction", "Female", "Clusters principais vs Género")

# # Clustering Temporais

# ### Defenir épocas




# ============================================================
# Análise temporal — épocas históricas revistas
# Época 1 (Inicial):  1896–1944  — era amadora, pré-WWII
# Época 2 (Guerra Fria):  1948–1988  — bipolarismo, boicotes, amateurismo tardio
# Época 3 (Contemporâneo): 1992–2016  — pós-Guerra Fria, profissionalismo pleno
# Nota: 1988 é corte duplo — fim da Guerra Fria + IOC remove restrição amadores
# ============================================================

periodos_hist = {
    "Inicial_1896_1944":   df_std.filter(F.col("year") <= 1944),
    "Guerra_Fria_1948_1988":   df_std.filter((F.col("year") >= 1948) & (F.col("year") <= 1988)),
    "Contemporânea_1992_2016":  df_std.filter(F.col("year") >= 1992)
}

for nome, df_periodo in periodos_hist.items():
    print(f"\n{'='*50}")
    print(f"Época: {nome} | N = {df_periodo.count()}")
    print('='*50)

# ### Testar ks de 2 a 7 não incluido para as 3 épocas





# Selecção de k por silhouette — épocas históricas
feature_cols_temporal = ["age_std", "height_std", "weight_std", "BMI_std", "Winter", "Female"]
resultados_periodos_hist = {}
for nome, df_periodo in periodos_hist.items():
    assembler_t = VectorAssembler(inputCols=feature_cols_temporal, outputCol="features_t")
    df_t = assembler_t.transform(df_periodo).cache()
    df_t.count()  # força materialização
    evaluator_t = ClusteringEvaluator(
        featuresCol="features_t", predictionCol="pred_t",
        metricName="silhouette", distanceMeasure="squaredEuclidean"
    )
    results_t = []
    for k in range(2, 7):
        m = KMeans(k=k, seed=42, featuresCol="features_t", predictionCol="pred_t").fit(df_t)
        df_tmp = m.transform(df_t)
        sil = float(evaluator_t.evaluate(df_tmp))
        results_t.append((k, float(m.summary.trainingCost), sil))
        print(f"  {nome} | k={k}, silhouette={sil:.4f}")
    resultados_periodos_hist[nome] = results_t
    df_t.unpersist()
# Modelo final por época histórica
modelos_periodos_hist = {}
dfs_periodos_hist = {}
for nome, df_periodo in periodos_hist.items():
    assembler_t = VectorAssembler(inputCols=feature_cols_temporal, outputCol="features_t")
    df_t = assembler_t.transform(df_periodo).cache()
    df_t.count()  # força materialização
    melhor_k = max(resultados_periodos_hist[nome], key=lambda x: x[2])[0]
    melhor_k = max(melhor_k, 2)
    modelo = KMeans(k=melhor_k, seed=42, featuresCol="features_t", predictionCol="pred_t")
    modelo_fit = modelo.fit(df_t)
    df_result = modelo_fit.transform(df_t).cache()
    df_result.count()
    modelos_periodos_hist[nome] = modelo_fit
    dfs_periodos_hist[nome] = df_result
    # df_t pode ser libertado porque df_result ja esta materializado
    df_t.unpersist()
    print(f"\n=== {nome} | k={melhor_k} ===")
    df_result.groupBy("pred_t").count().orderBy("pred_t").show()

# ### K-Means com os Ks com o melhor silhouette score




# Modelo final por época histórica
modelos_periodos_hist = {}
dfs_periodos_hist = {}
for nome, df_periodo in periodos_hist.items():
    assembler_t = VectorAssembler(inputCols=feature_cols_temporal, outputCol="features_t")
    df_t = assembler_t.transform(df_periodo)

    melhor_k = max(resultados_periodos_hist[nome], key=lambda x: x[2])[0]
    melhor_k = max(melhor_k, 2)

    modelo = KMeans(k=melhor_k, seed=42, featuresCol="features_t", predictionCol="pred_t")
    modelo_fit = modelo.fit(df_t)
    df_result = modelo_fit.transform(df_t)

    modelos_periodos_hist[nome] = modelo_fit
    dfs_periodos_hist[nome] = df_result

    print(f"\n=== {nome} | k={melhor_k} ===")
    df_result.groupBy("pred_t").count().orderBy("pred_t").show()

# ### Médias




# Médias físicas por cluster e por época
for nome, df_result in dfs_periodos_hist.items():
    print(f"\n=== Médias por cluster — {nome} ===")
    df_result.groupBy("pred_t") \
        .agg(
            F.round(F.avg("age_std"),    3).alias("age"),
            F.round(F.avg("height_std"), 3).alias("height"),
            F.round(F.avg("weight_std"), 3).alias("weight"),
            F.round(F.avg("BMI_std"),    3).alias("BMI"),
            F.round(F.avg("Female"),     3).alias("pct_female"),
            F.round(F.avg("Winter"),     3).alias("pct_winter"),
            F.count("*").alias("n")
        ) \
        .orderBy("pred_t").show(truncate=False)

# ### Para comparar por época




from pyspark.sql.types import LongType

def add_index(df):
    return df.rdd.zipWithIndex() \
        .map(lambda x: x[0] + (x[1],)) \
        .toDF(df.columns + ["_idx"])

# Fundacional
df_result_idx_f = add_index(dfs_periodos_hist["Inicial_1896_1944"])
df_std_idx_f = add_index(df_std.filter(F.col("year") <= 1944))
df_med_f = df_result_idx_f.join(
    df_std_idx_f.select("_idx",
        F.col("gold_std").alias("g_std"),
        F.col("silver_std").alias("s_std"),
        F.col("medals_acc_std").alias("m_std")),
    on="_idx", how="left")
print("=== INICIAL ===")
df_med_f.groupBy("pred_t").agg(
    F.round(F.avg("g_std"), 3).alias("gold"),
    F.round(F.avg("s_std"), 3).alias("silver"),
    F.round(F.avg("m_std"), 3).alias("medals_acc"),
    F.count("*").alias("n")
).orderBy("pred_t").show()

# Guerra Fria
df_result_idx_g = add_index(dfs_periodos_hist["Guerra_Fria_1948_1988"])
df_std_idx_g = add_index(df_std.filter(F.col("year").between(1948, 1988)))
df_med_g = df_result_idx_g.join(
    df_std_idx_g.select("_idx",
        F.col("gold_std").alias("g_std"),
        F.col("silver_std").alias("s_std"),
        F.col("medals_acc_std").alias("m_std")),
    on="_idx", how="left")
print("=== GUERRA FRIA ===")
df_med_g.groupBy("pred_t").agg(
    F.round(F.avg("g_std"), 3).alias("gold"),
    F.round(F.avg("s_std"), 3).alias("silver"),
    F.round(F.avg("m_std"), 3).alias("medals_acc"),
    F.count("*").alias("n")
).orderBy("pred_t").show()

# Contemporânea
df_result_idx_c = add_index(dfs_periodos_hist["Contemporânea_1992_2016"])
df_std_idx_c = add_index(df_std.filter(F.col("year") >= 1992))
df_med_c = df_result_idx_c.join(
    df_std_idx_c.select("_idx",
        F.col("gold_std").alias("g_std"),
        F.col("silver_std").alias("s_std"),
        F.col("medals_acc_std").alias("m_std")),
    on="_idx", how="left")
print("=== CONTEMPORÂNEA ===")
df_med_c.groupBy("pred_t").agg(
    F.round(F.avg("g_std"), 3).alias("gold"),
    F.round(F.avg("s_std"), 3).alias("silver"),
    F.round(F.avg("m_std"), 3).alias("medals_acc"),
    F.count("*").alias("n")
).orderBy("pred_t").show()

# # -----

# Final cell — stop Spark




spark.stop()
