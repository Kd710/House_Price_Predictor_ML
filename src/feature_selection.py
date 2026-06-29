import os
import pandas as pd

from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

os.makedirs("outputs", exist_ok=True)
# ==========================================================
# RECURSIVE FEATURE ELIMINATION (RFE)
# ==========================================================

def perform_rfe(X_train, y_train):

    print("\n" + "=" * 50)
    print("FEATURE SELECTION (RFE)")
    print("=" * 50)

    estimator = LinearRegression()

    selector = RFE(
        estimator=estimator,
        n_features_to_select=20
    )

    selector.fit(X_train, y_train)

    ranking_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Selected": selector.support_,
        "Ranking": selector.ranking_
    })

    ranking_df = ranking_df.sort_values(
        by=["Ranking", "Feature"]
    )

    ranking_df.to_csv(
        "outputs/Feature_Ranking.csv",
        index=False
    )

    selected_features = X_train.columns[
        selector.support_
    ].tolist()

    print("\nSelected Features:")
    for feature in selected_features:
        print(feature)

    print("\nFeature ranking saved to:")
    print("outputs/Feature_Ranking.csv")

    return selected_features