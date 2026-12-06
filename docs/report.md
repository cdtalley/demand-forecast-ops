# Experiment report (synthetic data)

Selected forecast (chosen on calibration origins): **lgbm + base**

## Accuracy at store x SKU level

| model | reconciliation | WAPE | MASE | bias |
|---|---|---:|---:|---:|
| snaive | base | 0.549 | 1.112 | -0.000 |
| snaive | bottom_up | 0.549 | 1.112 | -0.000 |
| snaive | ols | 0.549 | 1.112 | -0.000 |
| snaive | mint_shrink | 0.549 | 1.112 | -0.000 |
| ets | base | 0.413 | 0.874 | -0.001 |
| ets | bottom_up | 0.413 | 0.874 | -0.001 |
| ets | ols | 0.415 | 0.907 | +0.005 |
| ets | mint_shrink | 0.411 | 0.872 | -0.001 |
| lgbm | base | 0.348 | 0.788 | -0.018 |
| lgbm | bottom_up | 0.348 | 0.788 | -0.018 |
| lgbm | ols | 0.355 | 0.845 | -0.013 |
| lgbm | mint_shrink | 0.349 | 0.788 | -0.017 |

## Interval coverage

- 80% nominal: overall coverage 0.812
- 90% nominal: overall coverage 0.909

## Inventory policies

| policy | fill rate | stockout days | avg on hand | overstock share | total cost |
|---|---:|---:|---:|---:|---:|
| naive_cover (+3 days) | 0.9683 | 0.0396 | 8605 | 0.172 | 13771 |
| moving_average_z (z=1.645) | 0.9594 | 0.0333 | 8176 | 0.173 | 16013 |
| forecast_conformal (tau=0.95) | 0.9947 | 0.0077 | 8635 | 0.148 | 4870 |
| snaive_conformal (tau=0.95) | 0.9909 | 0.0077 | 12826 | 0.344 | 7810 |
| ets_conformal (tau=0.95) | 0.9899 | 0.0093 | 11739 | 0.291 | 7617 |
