import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import skfuzzy as fuzz
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Vehicle Clustering with Fuzzy C-Means", layout="wide")
st.title("🚗 Vehicle Clustering using Fuzzy C-Means")

uploaded_file = st.file_uploader("Upload your vehicle dataset (CSV)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(df.head())

    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    selected_features = st.multiselect("Select features for clustering", numeric_cols, default=numeric_cols)

    if selected_features:
        X = df[selected_features].dropna()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = X_scaled.T  # Transpose for skfuzzy

        k = st.slider("Select number of clusters (C)", min_value=2, max_value=10, value=3)

        # Fuzzy C-Means clustering
        cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
            X_scaled, c=k, m=2, error=0.005, maxiter=1000, init=None
        )

        # Assign cluster labels based on highest membership
        cluster_labels = np.argmax(u, axis=0)
        df['Cluster'] = cluster_labels

        st.subheader("Clustered Data")
        st.write(df.head())

        st.subheader("Cluster Profiles")
        st.write(df.groupby('Cluster')[selected_features].mean().round(2))

        # Visualization
        if len(selected_features) >= 2:
            fig, ax = plt.subplots()
            sns.scatterplot(x=X[selected_features[0]], y=X[selected_features[1]],
                            hue=cluster_labels, palette='Set2', ax=ax)
            ax.set_title("Fuzzy C-Means Vehicle Clusters")
            st.pyplot(fig)
        else:
            st.info("Select at least two features to visualize clusters.")

        st.subheader("Fuzzy Partition Coefficient (FPC)")
        st.write(f"FPC: {fpc:.4f}")
else:
    st.info("Please upload a CSV file to begin clustering.")
