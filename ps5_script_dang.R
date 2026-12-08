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

# 2.2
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

# When lambda is small, there is hardly any penalty, and the model gets close to OLS with 121 predictors and only 237 training months. It fits noise in the training sample, so the validation RMSE rises again.
# This end forecasts poorly because of the variance (overfitting).

# 2.3 Which Bariables does the lasso select

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)
kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))
kept
nrow(kept)
"UNRATE" %in% kept$series     # is UNRATE itself kept?

saveRDS(kept, "results/kept.rds")

# The lasso keeps 19 of the 121 series. The five largest absolute parameters are USTPU (Trade, Transportation & Utilities), NDMANEMP (Nondurable goods), IPMAT (IP: Materials), HOUSTW (Housing Starts, West), and CUSR0000SAS (CPI: Services).
#UNRATE is not kept among the 19 series kept. The employment growth series and initial claims already carry the information in this month's change in unemployment.
# The first four make sense, as they are all related to the labor market. The fifth is a measure of inflation, which is also related to the labor market, however, it is positive. One potential explanation is that rising inflation tends to come before tighter monetary policy and slower growth,
# as it often did in the 1970's part of the sample.

# 2.4 The horse race:
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)
e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))

for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

length(origins)   # number of forecasts
unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
# % RMSE reduction of each model relative to the AR(1)
unrate_results |> mutate(pct_vs_AR = 100 * (1 - RMSE / RMSE[Model == "AR(1)"]))

# 2.4 a
# The horse race has 360 forecasts, one for each month from Janurary 1990 to December 2019. The lasso forecasts the best on both
# RMSE and MAE, with RMSE = 0.155 and MAE = 0.123. The ridge is second best, with RMSE = 0.163 and MAE = 0.130. The AR(1) is the worst, with RMSE = 0.172 and MAE = 0.138.
# It cuts the RMSE by about 11.0% relative to the AR(1). Ridge also beats the AR(1) by about 5.3%.

# 2.4b Diebold-Mariano test, squared error loss
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# The DM statistic is about 3.80 with a p-value of about 0.0002, so we reject the null hypothesis that the AR(1) and the lasso are equally accurate at any conventional 
# significance level. The statistic is positive, which means the AR(1) has the larger squared-error loss. The lasso's improvement is statistically significant.

# 2.4c Number of series the lasso keeps over time
nkept_df <- tibble(date = fm_u$date[origins], n_kept = n_kept)
ggplot(nkept_df, aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of FRED-MD series kept by the lasso in each training sample",
       x = "Forecast origin", y = "Series kept (of 121)") +
  theme_minimal()
summary(n_kept)

saveRDS(list(e_ar = e_ar, e_ridge = e_ridge, e_lasso = e_lasso,
             unrate_results = unrate_results, nkept_df = nkept_df),
        "results/unrate_cv.rds")

# The number of series kept is fairly stable. It stays between 15 and 24 in every training sample, about 15 by 2019. The lasso consistently chooses a small, sparse model with about 15% of the available series. A stable count does not by itself mean the same series are chosen. 
# In my run, 11 series (for example USTPU, NDMANEMP, IPMAT, CLAIMSx and CUSR0000SAS) were kept in all 360 samples, while 34 different series were kept at least once. So the lasso's selection has a stable core, and the marginal predictors around it change as the sample grows. This is typical when many predictors are correlated with each other.

# 2.5 Sparse vs. Dense: Housing Starts
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>                # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

race_results <- bind_rows(penalized_race("UNRATE"),   # should match 2.4
                          penalized_race("HOUST"))
race_results
saveRDS(race_results, "results/race_results.rds")

# For housing starts, the lasso (RMSE ≈ 0.0761) roughly ties the AR(1) (≈ 0.0765), while ridge does much worse (≈ 0.102, about 33% above the AR(1)). For unemployment, ridge beat the AR(1).

# Forecasting log housing starts is a sparse problem. One predictor, this month's value of HOUST, does almost all the work. The AR(1) coefficient is close to 1 (about 0.97 in the final training sample).
# Ridge penalizes every coefficient toward zero and can only shrink them, never drop any. With lambda chosen on the validation sample, it shrinks the coefficient on HOUST far below 1 (about 0.10 in the final training sample)
# and spreads the explanatory weight thinly over many weakly related series. That throws away most of the persistence. The lasso can instead set most coefficients exactly to zero and keep a few large ones (only 7 series in the final sample, with large weight on the housing series).
# It behaves much like the AR(1). Unemployment changes are more of a dense problem: many labor, output and housing series each add a little information. Ridge's "small weight on everything" suits that case, which is why it did reasonably well there.

# 3.1 The Data
elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.4) +
  labs(title = "Daily peak electricity demand vs. daily maximum temperature, Victoria 2012-2014",
       x = "Daily maximum temperature (°C)", y = "Peak half-hourly demand (GW)") +
  theme_minimal()

# The relationship is strongly nonlinear and U-shaped, and steeper on the hot side. Peak demand is lowest on mild days.
# It rises on cool days, when heating is used, and rises very sharply on hot days, when air conditioning is used. Days above 35 °C average about 7.8 GW, and the most extreme days 
# are above 9 GW. Because of this shape, the simple correlation between Peak and Temp is small (about 0.11), even though temperature is the key driver of peak demand.

# 3.2 Tune Boosting on a Validation Sample
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
saveRDS(xgb_grid, "results/xgb_grid.rds")

# The grid tries 3 × 2 × 2 = 12 combinations. The chosen combination is depth 2, learning rate 0.3, 100 trees (validation RMSE ≈ 0.315). Shallow trees do better.
# The depth-2 models take the top two spots, and every depth-6 model is near the bottom. With only one year (about 360 days) of training data, deep trees overfit. 
# Shallow trees with many boosting rounds capture the main effects (temperature, day of week, lags) without chasing noise.

# 3.3 The Horse Race
 
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]
elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}
elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)            # 3.3a
saveRDS(elec_fc, "results/elec_fc.rds")

# 3.3b: 

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |>
  filter(Actual > max(elec$Peak[year(elec$Date) <= 2013])) |>
  select(Date, Actual, quadratic, forest, boosting)
# The 2012-13 record peak was ~8.90 GW. Five days in 2014 beat it
# The forest and boosting forecast too low on all five days. The quadratic
# regression forecast at or above the actual peak (it overshot on the hottest days).
# Why: trees don't extrapolate. A tree's forecast is an average of training
# values, so it can't go above the highest peak it has seen. The quadratic
# keeps rising with temperature, so it can forecast a new record.
# For a grid operator, underpredicting extreme peaks is the costliest error
# (not enough capacity, risk of blackouts), so the trees' low forecasts on
# record days matter more than their average RMSE.

# 3.4



