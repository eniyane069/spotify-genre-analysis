# -------------------------------------------
# Spotify Genre Analysis - Data Science Project
# -------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Optional interactive charts
import plotly.express as px

# -------------------------------------------
# 1. Load Data
# -------------------------------------------
df = pd.read_csv("spotify_songs.csv")   # Use your dataset
print("Dataset Loaded Successfully")
print(df.head())


# -------------------------------------------
# 2. Data Preprocessing
# -------------------------------------------

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Drop rows with missing genre or track name
df = df.dropna(subset=["track_name", "playlist_genre"])

# Convert duration to minutes if available
if "duration_ms" in df.columns:
    df["duration_min"] = df["duration_ms"] / 60000


# -------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# -------------------------------------------

print("\nBasic Statistics:")
print(df.describe())

# Number of songs per genre
genre_counts = df["playlist_genre"].value_counts()
print("\nSongs per Genre:")
print(genre_counts)


# -------------------------------------------
# 4. Genre-wise Analysis
# -------------------------------------------

# Average audio features by genre
genre_features = df.groupby("playlist_genre")[["danceability", "energy", "valence", "tempo"]].mean()
print("\nAverage Features by Genre:")
print(genre_features)


# -------------------------------------------
# 5. Visualizations
# -------------------------------------------

# Count plot of genres
plt.figure(figsize=(10, 6))
sns.countplot(y=df["playlist_genre"], palette="viridis")
plt.title("Number of Songs per Genre")
plt.xlabel("Count")
plt.ylabel("Genre")
plt.show()

# Bar chart of tempo comparison
plt.figure(figsize=(10, 6))
genre_features["tempo"].plot(kind="bar")
plt.title("Average Tempo by Genre")
plt.ylabel("Tempo")
plt.show()

# Heatmap of genre correlations
plt.figure(figsize=(8, 4))
sns.heatmap(genre_features.corr(), annot=True, cmap="coolwarm")
plt.title("Correl

