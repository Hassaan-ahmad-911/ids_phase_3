# Install and load required libraries
install.packages(c("randomForest", "xgboost", "caret", "ggplot2", "dplyr", "tidyr"))

library(randomForest)
library(xgboost)
library(caret)
library(ggplot2)
library(dplyr)
library(tidyr)

# Load your data
data <- read.csv("merged_with_full_regions.csv")

# Check data structure
str(data)
head(data)

# Data preprocessing
# Convert categorical variables to factors
data$area <- as.factor(data$area)
data$item <- as.factor(data$item)
data$region <- as.factor(data$region)

# Remove any rows with missing values
data <- na.omit(data)

# ============================================
# PREDICTING YIELD
# ============================================

set.seed(123) # For reproducibility

# Create training and testing sets (80-20 split)
trainIndex <- createDataPartition(data$yield, p = 0.8, 
                                  list = FALSE, 
                                  times = 1)
trainData <- data[trainIndex, ]
testData  <- data[-trainIndex, ]

# Store actual values and regions for later comparison
actual_yield <- testData$yield
test_regions <- testData$region

# ============================================
# 1. RANDOM FOREST MODEL
# ============================================

cat("\n========== RANDOM FOREST MODEL ==========\n")

# Train Random Forest
rf_model <- randomForest(yield ~ year + price + region + item, 
                         data = trainData,
                         ntree = 500,
                         importance = TRUE)

# Predictions
rf_predictions <- predict(rf_model, testData)

# Calculate metrics
rf_rmse <- sqrt(mean((rf_predictions - actual_yield)^2))
rf_mae <- mean(abs(rf_predictions - actual_yield))
rf_r2 <- cor(rf_predictions, actual_yield)^2

cat("Random Forest RMSE:", rf_rmse, "\n")
cat("Random Forest MAE:", rf_mae, "\n")
cat("Random Forest R²:", rf_r2, "\n")

# Variable importance
importance(rf_model)
varImpPlot(rf_model, main = "Random Forest - Variable Importance")

# ============================================
# 2. XGBOOST MODEL
# ============================================

cat("\n========== XGBOOST MODEL ==========\n")

# Prepare data for XGBoost
# Convert factors to numeric
train_data_xgb <- trainData %>%
  mutate(
    region_num = as.numeric(region),
    item_num = as.numeric(item)
  )

test_data_xgb <- testData %>%
  mutate(
    region_num = as.numeric(region),
    item_num = as.numeric(item)
  )

# Create matrices
train_matrix <- as.matrix(train_data_xgb[, c("year", "price", "region_num", "item_num")])
test_matrix <- as.matrix(test_data_xgb[, c("year", "price", "region_num", "item_num")])

train_label <- train_data_xgb$yield
test_label <- test_data_xgb$yield

# Create DMatrix objects
dtrain <- xgb.DMatrix(data = train_matrix, label = train_label)
dtest <- xgb.DMatrix(data = test_matrix, label = test_label)

# Set parameters
params <- list(
  objective = "reg:squarederror",
  eta = 0.1,
  max_depth = 6,
  min_child_weight = 1,
  subsample = 0.8,
  colsample_bytree = 0.8
)

# Train model
xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 100,
  watchlist = list(train = dtrain, test = dtest),
  early_stopping_rounds = 10,
  verbose = 0
)

# Predictions
xgb_predictions <- predict(xgb_model, dtest)

# Calculate metrics
xgb_rmse <- sqrt(mean((xgb_predictions - test_label)^2))
xgb_mae <- mean(abs(xgb_predictions - test_label))
xgb_r2 <- cor(xgb_predictions, test_label)^2

cat("XGBoost RMSE:", xgb_rmse, "\n")
cat("XGBoost MAE:", xgb_mae, "\n")
cat("XGBoost R²:", xgb_r2, "\n")

# Feature importance
importance_matrix <- xgb.importance(
  feature_names = c("year", "price", "region_num", "item_num"),
  model = xgb_model
)
print(importance_matrix)
xgb.plot.importance(importance_matrix)

# ============================================
# 3. LINEAR REGRESSION MODEL
# ============================================

cat("\n========== LINEAR REGRESSION MODEL ==========\n")

# Train Linear Regression
lm_model <- lm(yield ~ year + price + region + item, data = trainData)

# Summary
summary(lm_model)

# Predictions
lm_predictions <- predict(lm_model, testData)

# Calculate metrics
lm_rmse <- sqrt(mean((lm_predictions - actual_yield)^2))
lm_mae <- mean(abs(lm_predictions - actual_yield))
lm_r2 <- summary(lm_model)$r.squared

cat("Linear Regression RMSE:", lm_rmse, "\n")
cat("Linear Regression MAE:", lm_mae, "\n")
cat("Linear Regression R²:", lm_r2, "\n")

# ============================================
# COMPARISON OF ALL MODELS
# ============================================

# Create comparison dataframe
comparison_df <- data.frame(
  Model = c("Random Forest", "XGBoost", "Linear Regression"),
  RMSE = c(rf_rmse, xgb_rmse, lm_rmse),
  MAE = c(rf_mae, xgb_mae, lm_mae),
  R_Squared = c(rf_r2, xgb_r2, lm_r2)
)

print(comparison_df)

# Visualize model comparison
comparison_long <- comparison_df %>%
  pivot_longer(cols = c(RMSE, MAE, R_Squared),
               names_to = "Metric",
               values_to = "Value")

ggplot(comparison_long, aes(x = Model, y = Value, fill = Model)) +
  geom_bar(stat = "identity") +
  facet_wrap(~ Metric, scales = "free_y") +
  theme_minimal() +
  labs(title = "Model Performance Comparison",
       y = "Value") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# ============================================
# VISUAL COMPARISONS BY REGION
# ============================================

# Create a dataframe with predictions and actuals
results_df <- data.frame(
  Actual = actual_yield,
  RF_Predicted = rf_predictions,
  XGB_Predicted = xgb_predictions,
  LM_Predicted = lm_predictions,
  Region = test_regions
)

# 1. Scatter plots:  Actual vs Predicted by Region (All Models)
ggplot(results_df, aes(x = Actual, y = RF_Predicted, color = Region)) +
  geom_point(alpha = 0.6) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "red") +
  theme_minimal() +
  labs(title = "Random Forest:  Actual vs Predicted Yield by Region",
       x = "Actual Yield",
       y = "Predicted Yield") +
  theme(legend.position = "bottom")

ggplot(results_df, aes(x = Actual, y = XGB_Predicted, color = Region)) +
  geom_point(alpha = 0.6) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "red") +
  theme_minimal() +
  labs(title = "XGBoost: Actual vs Predicted Yield by Region",
       x = "Actual Yield",
       y = "Predicted Yield") +
  theme(legend.position = "bottom")

ggplot(results_df, aes(x = Actual, y = LM_Predicted, color = Region)) +
  geom_point(alpha = 0.6) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "red") +
  theme_minimal() +
  labs(title = "Linear Regression: Actual vs Predicted Yield by Region",
       x = "Actual Yield",
       y = "Predicted Yield") +
  theme(legend.position = "bottom")

# 2. Box plots: Prediction Errors by Region
results_df <- results_df %>%
  mutate(
    RF_Error = Actual - RF_Predicted,
    XGB_Error = Actual - XGB_Predicted,
    LM_Error = Actual - LM_Predicted
  )

errors_long <- results_df %>%
  pivot_longer(cols = c(RF_Error, XGB_Error, LM_Error),
               names_to = "Model",
               values_to = "Error") %>%
  mutate(Model = gsub("_Error", "", Model))

ggplot(errors_long, aes(x = Region, y = Error, fill = Model)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Prediction Errors by Region and Model",
       x = "Region",
       y = "Prediction Error (Actual - Predicted)") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# 3. Average predictions by region
region_summary <- results_df %>%
  group_by(Region) %>%
  summarise(
    Actual_Mean = mean(Actual),
    RF_Mean = mean(RF_Predicted),
    XGB_Mean = mean(XGB_Predicted),
    LM_Mean = mean(LM_Predicted)
  )

region_summary_long <- region_summary %>%
  pivot_longer(cols = c(Actual_Mean, RF_Mean, XGB_Mean, LM_Mean),
               names_to = "Type",
               values_to = "Mean_Yield")

ggplot(region_summary_long, aes(x = Region, y = Mean_Yield, fill = Type)) +
  geom_bar(stat = "identity", position = "dodge") +
  theme_minimal() +
  labs(title = "Mean Yield:  Actual vs Predicted by Region",
       x = "Region",
       y = "Mean Yield") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# 4. Faceted comparison:  All models side by side
results_long <- results_df %>%
  pivot_longer(cols = c(RF_Predicted, XGB_Predicted, LM_Predicted),
               names_to = "Model",
               values_to = "Predicted") %>%
  mutate(Model = gsub("_Predicted", "", Model))

ggplot(results_long, aes(x = Actual, y = Predicted, color = Region)) +
  geom_point(alpha = 0.5) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "black") +
  facet_wrap(~ Model) +
  theme_minimal() +
  labs(title = "Model Comparison: Actual vs Predicted Yield by Region",
       x = "Actual Yield",
       y = "Predicted Yield") +
  theme(legend.position = "bottom")

# 5. Regional performance metrics
region_metrics <- results_df %>%
  group_by(Region) %>%
  summarise(
    RF_RMSE = sqrt(mean((Actual - RF_Predicted)^2)),
    XGB_RMSE = sqrt(mean((Actual - XGB_Predicted)^2)),
    LM_RMSE = sqrt(mean((Actual - LM_Predicted)^2))
  )

print("RMSE by Region:")
print(region_metrics)

region_metrics_long <- region_metrics %>%
  pivot_longer(cols = c(RF_RMSE, XGB_RMSE, LM_RMSE),
               names_to = "Model",
               values_to = "RMSE") %>%
  mutate(Model = gsub("_RMSE", "", Model))

ggplot(region_metrics_long, aes(x = Region, y = RMSE, fill = Model)) +
  geom_bar(stat = "identity", position = "dodge") +
  theme_minimal() +
  labs(title = "Model RMSE by Region",
       x = "Region",
       y = "RMSE") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# Save all plots
ggsave("model_comparison. png", width = 12, height = 8)

cat("\n========== ANALYSIS COMPLETE ==========\n")