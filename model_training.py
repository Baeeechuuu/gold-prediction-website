import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import pickle

def train_and_save_model():
    try:
        # Load data
        data = pd.read_csv("gld_price_data.csv")
        
        # Move GLD column to the end
        data_out = data.pop("GLD")
        data["GLD"] = data_out
        
        # Drop Date column
        if 'Date' in data.columns:
            data = data.drop('Date', axis=1)
        
        # Handle missing values
        missing_percentage = data.isna().sum() / len(data) * 100
        
        for key, value in missing_percentage.items():
            if value > 50.0:
                data = data.drop(columns=[key], axis=1)
        
        for column in data.columns:
            if data[column].isna().any():
                if data[column].dtype != "object":
                    data[column] = data[column].fillna(data[column].median())
                else:
                    data[column] = data[column].fillna(data[column].mode()[0])
        
        # Remove duplicates
        data = data.drop_duplicates()
        
        # Prepare features and target
        x = data[data.columns[:-1]]
        y = data[data.columns[-1]]
        
        # Split data
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42
        )
        
        # Check correlation and remove highly correlated features
        def correlation(data_df, threshold):
            corr_col = set()
            corr_matrix = data_df.corr()
            for i in range(len(corr_matrix.columns)):
                for j in range(i + 1, len(corr_matrix.columns)):
                    if np.abs(corr_matrix.iloc[i, j]) > threshold:
                        corr_col.add(corr_matrix.columns[j])
            return corr_col
        
        corr_col = correlation(x_train, threshold=0.8)
        x_train = x_train.drop(columns=corr_col, axis=1)
        x_test = x_test.drop(columns=corr_col, axis=1)
        
        # Store feature columns
        feature_columns = x_train.columns.tolist()
        
        # Reshape target
        y_train = np.reshape(y_train.values, (-1, 1))
        y_test = np.reshape(y_test.values, (-1, 1))
        
        # Scale features and target
        scaler_x = MinMaxScaler()
        scaler_y = MinMaxScaler()
        
        x_train_scaled = scaler_x.fit_transform(x_train)
        x_test_scaled = scaler_x.transform(x_test)
        y_train_scaled = scaler_y.fit_transform(y_train)
        y_test_scaled = scaler_y.transform(y_test)
        
        # Train model
        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        
        model.fit(x_train_scaled, y_train_scaled)
        
        # Evaluate model
        y_pred_scaled = model.predict(x_test_scaled)
        
        mse = mean_squared_error(y_test_scaled, y_pred_scaled)
        rmse = np.sqrt(mse)  # Calculate RMSE manually
        r2 = r2_score(y_test_scaled, y_pred_scaled)
        
        # Save model and scalers
        with open('model.pkl', 'wb') as f:
            pickle.dump(model, f)
        
        with open('scaler_x.pkl', 'wb') as f:
            pickle.dump(scaler_x, f)
        
        with open('scaler_y.pkl', 'wb') as f:
            pickle.dump(scaler_y, f)
        
        with open('feature_columns.pkl', 'wb') as f:
            pickle.dump(feature_columns, f)
        
        return {
            'success': True,
            'message': 'Model berhasil dilatih dan disimpan!',
            'metrics': {
                'rmse': float(rmse),
                'mse': float(mse),
                'r2_score': float(r2)
            },
            'feature_columns': feature_columns
        }
    
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

if __name__ == '__main__':
    result = train_and_save_model()
    print(result)

