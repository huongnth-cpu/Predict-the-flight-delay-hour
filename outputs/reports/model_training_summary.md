# NYCFlights13 Model Training Summary

**Training Date**: 2025-09-03 14:52:40

## Dataset Information
- **Total samples**: 32,735
- **Features used**: 15
- **Training samples**: 26,188
- **Validation samples**: 6,547

## Feature List
- dep_hour
- dep_month
- dep_day_of_week
- is_peak_hour
- dep_delay_abs
- is_dep_delayed
- arr_delay_abs
- is_arr_delayed
- distance_km
- is_short_flight
- is_long_flight
- dep_time
- arr_time
- air_time
- distance

## Model Performance Comparison
| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|----------|
| logistic_regression | 0.9983 | 1.0000 | 0.9922 | 0.9961 | 1.0000 |
| random_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Best Model
- **Selected Model**: random_forest
- **Best F1 Score**: 1.0000
- **Model Location**: models/best_flight_delay_model.pkl
