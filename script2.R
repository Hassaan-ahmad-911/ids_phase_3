# ============================================
# AGRICULTURAL YIELD & PRICE PREDICTION MODELS
# ============================================

# Install and load required packages
install.packages(c("randomForest", "xgboost", "caret", "dplyr", "ggplot2", "Metrics"))

library(randomForest)
library(xgboost)
library(caret)
library(dplyr)
library(ggplot2)
library(Metrics)

# ============================================
# 1. LOAD AND PREPARE DATA
# ============================================

# Load your data with regions
data <- read.csv("merged_with_full_regions.csv", stringsAsFactors = FALSE)

# Check the structure
str(data)
head(data)

# Convert categorical variables to factors
data$area <- as.factor(data$area)
data$item <- as.factor(data$item)
data$region <- as.factor(data$region)

# Check for missing values
sum(is.na(data))

# Remove any missing values if present
data <- na.omit(data)

# ============================================
# 2. FEATURE ENGINEERING
# ============================================

# Create additional features
data <- data %>%
  group_by(area, item) %>%
  arrange(year) %>%
  mutate(
    yield_lag1 = lag(yield, 1),  # Previous year's yield
    price_lag1 = lag(price, 1),  # Previous year's price
    yield_change = yield - lag(yield, 1),  # Year-over-year yield change
    price_change = price - lag(price, 1)   # Year-over-year price change
  ) %>%
  ungroup()

# Remove rows with NA from lag features
data <- na.omit(data)

# ============================================
# 3. SPLIT DATA INTO TRAIN AND TEST SETS
# ============================================

set.seed(123)  # For reproducibility

# 80-20 split
trainIndex <- createDataPartition(data$yield, p = 0.8, list = FALSE)
train_data <- data[trainIndex, ]
test_data <- data[-trainIndex, ]

cat("Training set size:", nrow(train_data), "\n")
cat("Test set size:", nrow(test_data), "\n")

# ============================================
# 4. PREPARE PREDICTORS FOR YIELD PREDICTION
# ============================================

# Select features for modeling
predictors <- c("item", "year", "price", "region", 
                "yield_lag1", "price_lag1", "yield_change", "price_change")
target <- "yield"

# ============================================
# 5. MODEL 1: LINEAR REGRESSION
# ============================================

cat("\n===== LINEAR REGRESSION MODEL =====\n")

# Train linear regression model
lm_model <- lm(yield ~ item + year + price + region + 
                 yield_lag1 + price_lag1 + yield_change + price_change,
               data = train_data)

# Summary
summary(lm_model)

# Predictions
lm_predictions <- predict(lm_model, test_data)

# Evaluation metrics
lm_rmse <- rmse(test_data$yield, lm_predictions)
lm_mae <- mae(test_data$yield, lm_predictions)
lm_r2 <- cor(test_data$yield, lm_predictions)^2

cat("Linear Regression Performance:\n")
cat("RMSE:", lm_rmse, "\n")
cat("MAE:", lm_mae, "\n")
cat("R²:", lm_r2, "\n")

# Feature importance (coefficients)
lm_importance <- data.frame(
  Feature = names(coef(lm_model))[-1],
  Coefficient = coef(lm_model)[-1]
)
lm_importance <- lm_importance[order(-abs(lm_importance$Coefficient)), ]
print(head(lm_importance, 10))

# ============================================
# 6. MODEL 2: RANDOM FOREST
# ============================================

cat("\n===== RANDOM FOREST MODEL =====\n")

# Prepare data for Random Forest
train_rf <- train_data[, c(predictors, target)]
test_rf <- test_data[, c(predictors, target)]

# Train Random Forest model
set.seed(123)
rf_model <- randomForest(
  yield ~ .,
  data = train_rf,
  ntree = 500,           # Number of trees
  mtry = 3,              # Number of variables at each split
  importance = TRUE,     # Calculate feature importance
  na.action = na.omit
)

# Model summary
print(rf_model)

# Predictions
rf_predictions <- predict(rf_model, test_rf)

# Evaluation metrics
rf_rmse <- rmse(test_data$yield, rf_predictions)
rf_mae <- mae(test_data$yield, rf_predictions)
rf_r2 <- cor(test_data$yield, rf_predictions)^2

cat("Random Forest Performance:\n")
cat("RMSE:", rf_rmse, "\n")
cat("MAE:", rf_mae, "\n")
cat("R²:", rf_r2, "\n")

# Feature importance
importance_df <- as.data.frame(importance(rf_model))
importance_df$Feature <- rownames(importance_df)
importance_df <- importance_df[order(-importance_df$`%IncMSE`), ]

print("Top 10 Most Important Features:")
print(head(importance_df[, c("Feature", "%IncMSE", "IncNodePurity")], 10))

# Plot feature importance
varImpPlot(rf_model, main = "Random Forest - Feature Importance")

# ============================================
# 7. MODEL 3: XGBOOST
# ============================================

cat("\n===== XGBOOST MODEL =====\n")

# Prepare data for XGBoost (convert factors to numeric)
train_xgb <- train_data[, c(predictors, target)]
test_xgb <- test_data[, c(predictors, target)]

# Convert categorical variables to numeric using one-hot encoding
dummies <- dummyVars(" ~ .", data = train_xgb[, predictors])
train_xgb_predictors <- predict(dummies, newdata = train_xgb)
test_xgb_predictors <- predict(dummies, newdata = test_xgb)

# Create DMatrix objects
dtrain <- xgb.DMatrix(data = train_xgb_predictors, label = train_xgb$yield)
dtest <- xgb.DMatrix(data = test_xgb_predictors, label = test_xgb$yield)

# Set parameters
params <- list(
  objective = "reg:squarederror",  # For regression
  eta = 0.1,                        # Learning rate
  max_depth = 6,                    # Maximum tree depth
  subsample = 0.8,                  # Subsample ratio
  colsample_bytree = 0.8            # Feature sampling ratio
)

# Train XGBoost model with cross-validation
set.seed(123)
xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 100,
  watchlist = list(train = dtrain, test = dtest),
  early_stopping_rounds = 10,
  verbose = 1
)

# Predictions
xgb_predictions <- predict(xgb_model, dtest)

# Evaluation metrics
xgb_rmse <- rmse(test_data$yield, xgb_predictions)
xgb_mae <- mae(test_data$yield, xgb_predictions)
xgb_r2 <- cor(test_data$yield, xgb_predictions)^2

cat("XGBoost Performance:\n")
cat("RMSE:", xgb_rmse, "\n")
cat("MAE:", xgb_mae, "\n")
cat("R²:", xgb_r2, "\n")

# Feature importance
xgb_importance <- xgb.importance(
  feature_names = colnames(train_xgb_predictors),
  model = xgb_model
)

print("Top 10 Most Important Features:")
print(head(xgb_importance, 10))

# Plot feature importance
xgb.plot.importance(xgb_importance[1:10,])

# ============================================
# 8. COMPARE ALL MODELS
# ============================================

cat("\n===== MODEL COMPARISON =====\n")

results <- data.frame(
  Model = c("Linear Regression", "Random Forest", "XGBoost"),
  RMSE = c(lm_rmse, rf_rmse, xgb_rmse),
  MAE = c(lm_mae, rf_mae, xgb_mae),
  R_squared = c(lm_r2, rf_r2, xgb_r2)
)

print(results)

# Visualize model comparison
library(reshape2)
results_long <- melt(results, id.vars = "Model")

ggplot(results_long, aes(x = Model, y = value, fill = Model)) +
  geom_bar(stat = "identity") +
  facet_wrap(~ variable, scales = "free_y") +
  theme_minimal() +
  labs(title = "Model Performance Comparison",
       y = "Metric Value") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# ============================================
# 9. PREDICTIONS VS ACTUAL PLOT
# ============================================

# Create comparison dataframe
comparison <- data.frame(
  Actual = test_data$yield,
  LM = lm_predictions,
  RF = rf_predictions,
  XGB = xgb_predictions
)

# Plot for each model
par(mfrow = c(1, 3))

# Linear Regression
plot(comparison$Actual, comparison$LM, 
     main = "Linear Regression", 
     xlab = "Actual Yield", ylab = "Predicted Yield",
     pch = 16, col = rgb(0, 0, 1, 0.5))
abline(0, 1, col = "red", lwd = 2)

# Random Forest
plot(comparison$Actual, comparison$RF, 
     main = "Random Forest", 
     xlab = "Actual Yield", ylab = "Predicted Yield",
     pch = 16, col = rgb(0, 1, 0, 0.5))
abline(0, 1, col = "red", lwd = 2)

# XGBoost
plot(comparison$Actual, comparison$XGB, 
     main = "XGBoost", 
     xlab = "Actual Yield", ylab = "Predicted Yield",
     pch = 16, col = rgb(1, 0, 0, 0.5))
abline(0, 1, col = "red", lwd = 2)

par(mfrow = c(1, 1))



# ============================================
# 10. ANALYZE BY REGION
# ============================================

# Performance by region for best model (XGBoost)
region_performance <- test_data %>%
  mutate(xgb_pred = xgb_predictions) %>%
  group_by(region) %>%
  summarise(
    RMSE = rmse(yield, xgb_pred),
    MAE = mae(yield, xgb_pred),
    R2 = cor(yield, xgb_pred)^2,
    n = n()
  ) %>%
  arrange(-R2)

cat("\n===== PERFORMANCE BY REGION (XGBoost) =====\n")
print(region_performance)
visualization for region performance
ggplot(region_performance, aes(x = reorder(region, -R2), y = R2)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  theme_minimal() +
  labs(title = "XGBoost Model R² by Region",
       x = "Region",
       y = "R²")


# ============================================
# 11. SAVE MODELS
# ============================================

# Save models for future use
saveRDS(lm_model, "linear_regression_model.rds")
saveRDS(rf_model, "random_forest_model.rds")
saveRDS(xgb_model, "xgboost_model.rds")

cat("\nModels saved successfully!\n")

# ============================================
# 12. EXAMPLE PREDICTIONS
# ============================================

# Make predictions for new data
# Example:  Predict yield for Afghanistan Rice in 2024
new_data <- data.frame(
  area = "Afghanistan",
  item = "Rice",
  year = 2024,
  price = 370.76,
  region = "Asia",
  yield_lag1 = 4627.9,  # 2023 yield
  price_lag1 = 370.76,
  yield_change = 2.9,
  price_change = 0
)

# Predictions from each model
cat("\n===== EXAMPLE PREDICTION FOR 2024 =====\n")
cat("Afghanistan Rice - Year 2024\n")
cat("Linear Regression Prediction:", predict(lm_model, new_data), "\n")
cat("Random Forest Prediction:", predict(rf_model, new_data), "\n")

# XGBoost prediction (need to encode)
new_data_xgb <- predict(dummies, newdata = new_data)
new_dmatrix <- xgb.DMatrix(data = new_data_xgb)
cat("XGBoost Prediction:", predict(xgb_model, new_dmatrix), "\n")

cat("\n===== ANALYSIS COMPLETE =====\n")
