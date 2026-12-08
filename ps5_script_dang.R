library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)   # 718 rows, 122 columns (date + 121 series)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>          # next month's change in UNRATE
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors this month
y <- fm_u$y_next                                      # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                      # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01")  # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

# 2.1b Means of the Target

mean(y_train) # training sample mean
mean(y_val) # validation sample mean

#  The training sample and the validation sample are both almost zero. This means that the average monthly change is close to zero.

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]

saveRDS(validation, "results/validation.rds")
saveRDS(c(lasso = lam_lasso, ridge = lam_ridge), "results/lambdas.rds")
c(lasso = lam_lasso, ridge = lam_ridge)

# The validation sample chooses the following lambda values: lambda = 0.0126 for the lasso and lambda = 0.287 for the ridge. The minimum validation RMSE is
# is lower for the Lasso and about 0.18 for the Ridge.

# When lambda is large, the penalty pushes every slope close to zero. The forecast is then just the training-sample mean, and the validation RMSE falttens out at about 0.207,
# the standard deviation of the target. This end of the plot forecasts poorly because of the bias (underfitting)

# When lambda is small, there is hardly any penalty, adn the model gets close to OLS with 121 predictors and only 237 training months. It fits noise in the training sample, so the validation RMSE rises again.
# This end forecasts poorly because of the variance (overfitting).





