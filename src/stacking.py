import numpy as np
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
def train_stacking_model(
    X_train,
    X_test,
    y_train,
    lgbm_params,
    xgb_params
):
    lgbm = LGBMRegressor(**lgbm_params)

    xgb = XGBRegressor(**xgb_params)

    estimators = [

        ("lgbm", lgbm),

        ("xgb", xgb),

    ]
    stack_model = StackingRegressor(

    estimators=estimators,

    final_estimator=Ridge(alpha=1.0),

    passthrough=True,

    cv=5,

    n_jobs=-1

)
    stack_model.fit(

    X_train,

    y_train

)
    predictions = np.expm1(

        stack_model.predict(X_test)

    )

    return (

        stack_model,

        predictions

)
