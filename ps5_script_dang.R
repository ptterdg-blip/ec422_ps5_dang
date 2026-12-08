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