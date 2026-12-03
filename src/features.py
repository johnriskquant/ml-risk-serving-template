import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler


class HeartFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless domain feature engineering transformer for the Heart Failure dataset.
    Safe to run inside cross-validation pipelines without data leakage.
    """
    def __init__(self, add_interactions: bool = False) -> None:
        self.add_interactions = add_interactions

    def fit(self, X:pd.DataFrame, y=None):
        return self

    def transform(self, X:pd.DataFrame) -> pd.DataFrame:
        df_out = X.copy()
    
        # 1. Preserve informative missingness flag before replacing zero-coded missing values
        df_out['Cholesterol_missing'] = (df_out['Cholesterol']==0).astype(int)
        df_out['Cholesterol'] = df_out['Cholesterol'].replace(0, np.nan)
        df_out['RestingBP'] = df_out['RestingBP'].replace(0, np.nan)
        
        # 2. Age-adjusted chronotropic incompetence features
        pred_max_hr = 220.0 - df_out['Age']
        df_out['MaxHR_pct_pred'] = df_out['MaxHR'] / pred_max_hr
        df_out['MaxHR_deficit'] = pred_max_hr - df_out['MaxHR']
        
        # 3. Zero-inflation indicator for ST depression (Oldpeak)
        df_out['Oldpeak_pos'] = (df_out['Oldpeak'] > 0).astype(int)

        # 4. Explicit compound risk interaction for linear/neural baselines
        if self.add_interactions:
            high_risk_slope = df_out['ST_Slope'].isin(['Flat', 'Down']).astype(int)
            asy_chest_pain = (df_out['ChestPainType'] == 'ASY').astype(int)
            df_out['HighRiskSlope_x_ASY'] = high_risk_slope * asy_chest_pain
        return df_out      


def build_tree_preprocessor() -> Pipeline:
    """
    Preprocessing pipeline for Decision Trees, Random Forests, and XGBoost:
    - Median imputation on Cholesterol & RestingBP (fit strictly per fold)
    - Ordinal encoding for ordered ST_Slope ('Up' < 'Flat' < 'Down')
    - One-hot encoding for nominal/binary categoricals
    - No
    """
    # 1. Categorize each column for pipeline
    num_cols = [
        'Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak',
        'MaxHR_pct_pred', 'MaxHR_deficit'
    ]
    passthrough_flags = ['FastingBS', 'Cholesterol_missing', 'Oldpeak_pos']
    ordinal_cols = ['ST_Slope']
    nominal_cols = ['ChestPainType', 'Sex', 'ExerciseAngina', 'RestingECG']

    col_transformer = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), num_cols),
            ('flags', 'passthrough', passthrough_flags),
            ('ord', OrdinalEncoder(
                categories=[['Up', 'Flat', 'Down']],
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ), ordinal_cols),
            ('nom', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False), nominal_cols)
        ],
        remainder='drop'
    )
    
    return Pipeline([
        ('engineer', HeartFeatureEngineer(add_interactions=False)),
        ('preprocess', col_transformer)
    ])

def build_linear_preprocessor() -> Pipeline:

    # 1. Categorize each column for pipeline
    num_cols = [
        'Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak',
        'MaxHR_pct_pred', 'MaxHR_deficit'
    ]
    passthrough_flags = ['FastingBS', 'Cholesterol_missing', 'Oldpeak_pos','HighRiskSlope_x_ASY']
    cat_cols = ['ST_Slope', 'ChestPainType', 'Sex', 'ExerciseAngina', 'RestingECG']

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler())
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_cols),
            ('flags', 'passthrough', passthrough_flags),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )

    return Pipeline([
        ('engineer', HeartFeatureEngineer(add_interactions=True)),
        ('preprocess', col_transformer)
    ])

# Raw baseline preprocessors (zero-to-NaN + median imputation + encoding, NO domain features)
class RawCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        out = X.copy()
        out['Cholesterol'] = out['Cholesterol'].replace(0, np.nan)
        out['RestingBP'] = out['RestingBP'].replace(0, np.nan)
        return out