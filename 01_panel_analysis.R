# =====================================================================
# ASEAN CO2 drivers panel analysis (drivers model, no EKC term)  -  SM44503 project
# Run from the folder that contains asean_panel_analysis_ready.csv
# Every number printed here comes from the data; nothing is hard-coded.
# =====================================================================
needed <- c("plm","lmtest","sandwich","car","glmnet","pls","tseries")
miss <- needed[!sapply(needed, requireNamespace, quietly = TRUE)]
if (length(miss)) install.packages(miss)
suppressPackageStartupMessages({library(plm);library(lmtest);library(sandwich)
  library(car);library(glmnet);library(pls);library(tseries)})
set.seed(2026)                                   # reproducibility
dir.create("output", showWarnings = FALSE)
sink("output/results_log.txt", split = TRUE)      # saves all printed output

# ---------------------------------------------------------------
# 1. LOAD DATA + MAIN SAMPLE
# ---------------------------------------------------------------
raw <- read.csv("asean_panel_analysis_ready.csv")
main_vars <- c("ln_co2_pc","ln_gdp_c","renew_pct","industry_pct","urban_pct","fdi_pct")
dat <- raw[raw$main_model_complete == 1, ]
cat("Main sample: N =", nrow(dat), " countries =", length(unique(dat$iso)), "\n")
print(table(dat$iso))
pdat <- pdata.frame(dat, index = c("iso","year"))
cat("Balanced panel? ", is.pbalanced(pdat), "\n")

# ---------------------------------------------------------------
# 2. DESCRIPTIVE STATISTICS + CORRELATION
# ---------------------------------------------------------------
desc_vars <- c("co2_pc","gdp_pc","renew_pct","industry_pct","urban_pct","fdi_pct","pop_density")
desc <- t(sapply(dat[desc_vars], function(x) c(N=sum(!is.na(x)), Mean=mean(x), SD=sd(x),
        Min=min(x), Median=median(x), Max=max(x))))
print(round(desc, 3)); write.csv(round(desc,4), "output/descriptive_stats.csv")
cat("\nCorrelation (model variables)\n")
cm <- cor(dat[c("ln_co2_pc","ln_gdp_c","renew_pct","industry_pct","urban_pct","fdi_pct")])
print(round(cm, 2)); write.csv(round(cm,4), "output/correlation_matrix.csv")

# ---------------------------------------------------------------
# 3. MULTICOLLINEARITY (VIF)
# VIF_j = 1/(1-R2_j). Rule of thumb: >10 serious, >5 moderate.
# Renewable share and urbanisation are strongly correlated; VIF quantifies the overlap.
# ---------------------------------------------------------------
f <- ln_co2_pc ~ ln_gdp_c + renew_pct + industry_pct + urban_pct + fdi_pct
cat("\nVIF (pooled OLS)\n"); print(round(vif(lm(f, data = dat)), 2))

# ---------------------------------------------------------------
# 4. MODEL ESTIMATION: Pooled OLS, Fixed Effects, Random Effects
# ---------------------------------------------------------------
pool <- plm(f, data = pdat, model = "pooling")
fe   <- plm(f, data = pdat, model = "within")
re   <- tryCatch(plm(f, data = pdat, model = "random"), error = function(e) NULL)
cat("\n--- Pooled OLS ---\n"); print(summary(pool))
cat("\n--- Fixed effects (within) ---\n"); print(summary(fe))
if (!is.null(re)) {cat("\n--- Random effects ---\n"); print(summary(re))} else cat("\nRE not estimable\n")

# ---------------------------------------------------------------
# 5. MODEL SELECTION TESTS
# Chow/F: H0 = all country intercepts equal (pooled OK). Reject -> FE
# Breusch-Pagan LM: H0 = no random effect variance. Reject -> RE/FE over pooled
# Hausman: H0 = RE consistent. Reject -> use FE
# ---------------------------------------------------------------
cat("\n=== MODEL SELECTION ===\n")
print(pFtest(fe, pool))
print(plmtest(pool, type = "bp"))
if (!is.null(re)) print(phtest(fe, re))

# ---------------------------------------------------------------
# 6. DIAGNOSTICS ON THE FE MODEL
# ---------------------------------------------------------------
cat("\n=== DIAGNOSTICS (FE model) ===\n")
cat("\n[Heteroskedasticity] Breusch-Pagan (H0: constant variance)\n"); print(bptest(fe))
cat("\n[Serial correlation] Breusch-Godfrey/Wooldridge (H0: no serial correlation)\n"); print(pbgtest(fe, order = 1))
cat("\n[Serial correlation] Wooldridge first-difference test\n"); print(tryCatch(pwfdtest(f, data = pdat), error=function(e) e$message))
cat("\n[Cross-sectional dependence] Pesaran CD (H0: no dependence)\n"); print(pcdtest(fe, test = "cd"))
cat("\n[Normality] Jarque-Bera on FE residuals (H0: normal)\n"); print(jarque.bera.test(as.numeric(residuals(fe))))
cat("\n[Specification] RESET on LSDV model (H0: correct functional form)\n")
lsdv <- lm(update(f, . ~ . + factor(iso)), data = dat); print(resettest(lsdv, power = 2:3, type = "fitted"))

# ---------------------------------------------------------------
# 7. PANEL UNIT ROOTS (needs balanced panel -> 8 countries without KHM, MMR)
# Test H0: unit root. Reject -> stationary.
# ---------------------------------------------------------------
cat("\n=== PANEL UNIT ROOTS (balanced subset: 31 years, countries with full series) ===\n")
full <- raw[!raw$iso %in% c("KHM","MMR","LAO"), ]
full <- full[complete.cases(full[c("ln_co2_pc","ln_gdp_pc","renew_pct","industry_pct","urban_pct","fdi_pct")]), ]
cnt <- table(full$iso); keep <- names(cnt)[cnt == 31]; full <- full[full$iso %in% keep, ]
pfull <- pdata.frame(full, index = c("iso","year")); cat("Countries:", paste(keep, collapse=", "), "\n")
for (v in c("ln_co2_pc","ln_gdp_pc","renew_pct","industry_pct","urban_pct","fdi_pct")) {
  d <- full[c("iso","year",v)]
  sdv <- tapply(d[[v]], d$iso, sd, na.rm = TRUE)            # drop countries with constant series
  d <- d[d$iso %in% names(sdv)[sdv > 1e-8], ]
  pv <- pdata.frame(d, index = c("iso","year"))
  cat("\n--", v, "| countries used:", paste(unique(d$iso), collapse=","), "--\n")
  cat("Level (IPS, intercept + trend):\n")
  print(tryCatch(purtest(pv[[v]], test = "ips", exo = "trend", lags = "AIC", pmax = 3),
                 error = function(e) tryCatch(purtest(pv[[v]], test = "ips", exo = "trend", lags = 1),   # fallback: fixed 1 lag
                                              error = function(e2) paste("not computable:", e2$message))))
  cat("First difference (IPS, intercept):\n")
  dd <- d; dd[[v]] <- ave(d[[v]], d$iso, FUN = function(x) c(NA, diff(x))); dd <- dd[!is.na(dd[[v]]), ]
  pd <- pdata.frame(dd, index = c("iso","year"))[[v]]
  print(tryCatch(purtest(pd, test = "ips", exo = "intercept", lags = "AIC", pmax = 3),
                 error = function(e) tryCatch(purtest(pd, test = "ips", exo = "intercept", lags = 1),
                                              error = function(e2) paste("not computable:", e2$message))))
}

# ---------------------------------------------------------------
# 8. FINAL MODEL: FE with panel-robust standard errors
# Driscoll-Kraay (vcovSCC) = robust to heteroskedasticity, autocorrelation,
# cross-sectional dependence. Beck-Katz PCSE as alternative.
# ---------------------------------------------------------------
cat("\n=== FE WITH ROBUST STANDARD ERRORS ===\n")
cat("\nClustered by country (few clusters: treat with caution)\n")
print(coeftest(fe, vcov = vcovHC(fe, method = "arellano", cluster = "group", type = "HC1")))
cat("\nDriscoll-Kraay\n"); print(coeftest(fe, vcov = vcovSCC(fe, type = "HC1", maxlag = 3)))
cat("\nBeck-Katz PCSE\n"); print(tryCatch(coeftest(fe, vcov = vcovBK(fe, cluster = "time")), error = function(e) e$message))

# ---------------------------------------------------------------
# 9. STANDARDISED EFFECTS (which driver matters most?)
# Effect of a +1 standard deviation change in each regressor (SD over the model
# sample) on CO2 per capita, in percent: 100*(exp(b*SD)-1). 95% CI uses the
# Driscoll-Kraay standard error. Association, not causation.
# ---------------------------------------------------------------
m_center <- mean(raw$ln_gdp_pc)
cat("\n=== STANDARDISED EFFECTS (+1 SD) ===\n")
ctd <- coeftest(fe, vcov = vcovSCC(fe, type = "HC1", maxlag = 3))
terms <- rownames(ctd); sds <- sapply(dat[terms], sd)
std <- data.frame(term = terms, sd = as.numeric(sds), estimate = ctd[,1], se = ctd[,2], p_value = ctd[,4])
std$effect_pct <- 100 * (exp(std$estimate * std$sd) - 1)
std$lo_pct <- 100 * (exp((std$estimate - 1.96 * std$se) * std$sd) - 1)
std$hi_pct <- 100 * (exp((std$estimate + 1.96 * std$se) * std$sd) - 1)
print(std, digits = 4, row.names = FALSE); write.csv(std, "output/standardised_effects.csv", row.names = FALSE)

# ---------------------------------------------------------------
# 10. ROBUSTNESS OF THE DRIVER COEFFICIENTS (long format: one row per spec x term)
# ---------------------------------------------------------------
cat("\n=== ROBUSTNESS ===\n")
rob <- function(data, formula, label) {
  p <- pdata.frame(data, index = c("iso","year")); m <- plm(formula, data = p, model = "within")
  ct <- coeftest(m, vcov = vcovSCC(m, type = "HC1", maxlag = 3))
  data.frame(spec = label, N = nobs(m), countries = length(unique(data$iso)), term = rownames(ct),
             estimate = ct[,1], se = ct[,2], p_value = ct[,4], row.names = NULL)
}
f_trade <- update(f, . ~ . + trade_pct)
f_nourb <- update(f, . ~ . - urban_pct)
d_trade <- raw[complete.cases(raw[c("ln_co2_pc","ln_gdp_c","renew_pct","industry_pct","urban_pct","fdi_pct","trade_pct")]), ]
R <- rbind(
  rob(dat, f, "Main (10 countries)"),
  rob(dat[!dat$iso %in% c("SGP","BRN"), ], f, "Excl. Singapore & Brunei"),
  rob(dat[dat$year <= 2019, ], f, "Excl. 2020 (COVID)"),
  rob(dat[dat$year >= 2000, ], f, "2000-2020 only"),
  rob(d_trade, f_trade, "Add trade (drops Myanmar)"),
  rob(dat, f_nourb, "Drop urbanisation (collinear with renewables)"))
print(R, digits = 3, row.names = FALSE); write.csv(R, "output/robustness_table.csv", row.names = FALSE)

# ---------------------------------------------------------------
# 11. ALTERNATIVES: PCA/PCR and Ridge on the CONTROLS
# Time-based split: train <= 2014, test 2015-2020 (out-of-sample)
# Models are fitted on within-country demeaned data (= FE equivalent)
# ---------------------------------------------------------------
cat("\n=== PCA / PCR / RIDGE vs FE : OUT-OF-SAMPLE ===\n")
ctrl <- c("renew_pct","industry_pct","urban_pct","fdi_pct")
X_all <- c("ln_gdp_c", ctrl)
tr <- dat$year <= 2014; te <- dat$year >= 2015
# demean using TRAIN means per country (so the test set uses no future info)
mu <- aggregate(dat[tr, c("ln_co2_pc", X_all)], list(iso = dat$iso[tr]), mean)
dm <- function(d) { M <- mu[match(d$iso, mu$iso), ]; d[c("ln_co2_pc", X_all)] - M[c("ln_co2_pc", X_all)] }
trd <- dm(dat[tr, ]); ted <- dm(dat[te, ]); ok <- complete.cases(ted) # countries absent in train drop out
trd <- trd[complete.cases(trd), ]; ted <- ted[ok, ]
rmse <- function(a, p) sqrt(mean((a - p)^2)); mae <- function(a, p) mean(abs(a - p))

fe_tr <- lm(ln_co2_pc ~ . - 1, data = trd)
p_fe  <- predict(fe_tr, ted)

pca <- prcomp(trd[ctrl], scale. = TRUE)
cat("\nPCA on controls (train): variance explained\n"); print(round(summary(pca)$importance, 3))
cat("Loadings\n"); print(round(pca$rotation, 3))
# PCR: keep ln GDP as it is, replace the 4 correlated controls by k components
pcr_fit <- function(train, k) {
  sc <- predict(pca, train[ctrl])[, 1:k, drop = FALSE]
  lm(train$ln_co2_pc ~ train$ln_gdp_c + sc - 1)
}
pcr_pred <- function(fit, test, k) {
  sc <- predict(pca, test[ctrl])[, 1:k, drop = FALSE]
  as.numeric(cbind(test$ln_gdp_c, sc) %*% coef(fit))
}
folds <- sample(rep(1:10, length.out = nrow(trd)))
cvk <- sapply(1:4, function(k) mean(sapply(1:10, function(i) {
  fit <- pcr_fit(trd[folds != i, ], k); rmse(trd$ln_co2_pc[folds == i], pcr_pred(fit, trd[folds == i, ], k)) })))
names(cvk) <- paste0("k=", 1:4); cat("10-fold CV RMSE by number of components (train only):\n"); print(round(cvk, 4))
k_best <- which.min(cvk); cat("Components chosen:", k_best, "\n")
p_pcr <- pcr_pred(pcr_fit(trd, k_best), ted, k_best)

cvr <- cv.glmnet(as.matrix(trd[X_all]), trd$ln_co2_pc, alpha = 0, intercept = FALSE)
p_rdg <- as.numeric(predict(cvr, as.matrix(ted[X_all]), s = "lambda.min"))

oos <- data.frame(model = c("FE (OLS on demeaned)", paste0("PCR (k=", k_best, ")"), "Ridge"),
  RMSE = c(rmse(ted$ln_co2_pc,p_fe), rmse(ted$ln_co2_pc,p_pcr), rmse(ted$ln_co2_pc,p_rdg)),
  MAE  = c(mae(ted$ln_co2_pc,p_fe),  mae(ted$ln_co2_pc,p_pcr),  mae(ted$ln_co2_pc,p_rdg)))
oos$RMSE_naive <- rmse(ted$ln_co2_pc, 0)   # benchmark: predict each country's train-period mean (demeaned y = 0)
print(oos, digits = 4, row.names = FALSE); write.csv(oos, "output/out_of_sample.csv", row.names = FALSE)

# ---------------------------------------------------------------
# 12. EXPORT EVERYTHING THE DASHBOARD / ANALYZER NEEDS
# (single source of truth: the app reads these files, nothing is hard-coded)
# ---------------------------------------------------------------
dk <- vcovSCC(fe, type = "HC1", maxlag = 3)
ct <- coeftest(fe, vcov = dk)
out <- data.frame(term = rownames(ct), estimate = ct[,1], se_driscoll_kraay = ct[,2], p_value = ct[,4])
write.csv(out, "output/fe_coefficients.csv", row.names = FALSE)
write.csv(as.data.frame(dk), "output/fe_vcov_driscoll_kraay.csv")
write.csv(data.frame(iso = names(fixef(fe)), fixed_effect = as.numeric(fixef(fe))), "output/fe_country_effects.csv", row.names = FALSE)
res_fe <- residuals(fe)
write.csv(data.frame(centre_ln_gdp = m_center,
                     sigma_resid = sqrt(sum(res_fe^2)/df.residual(fe)),
                     smearing_factor = mean(exp(res_fe)),            # Duan (1983) retransformation factor
                     n_obs = nobs(fe), n_countries = length(unique(dat$iso)),
                     r2_within = as.numeric(r.squared(fe)), r2_adj_within = as.numeric(r.squared(fe, dfcor = TRUE))),
          "output/model_constants.csv", row.names = FALSE)

# independent test cases: R's fitted values for one row per country (latest year)
key <- paste(dat$iso, dat$year, sep = "-")
fit_ln <- setNames(dat$ln_co2_pc - as.numeric(res_fe[match(key, names(res_fe))]), key)
last <- do.call(rbind, lapply(split(dat, dat$iso), function(d) d[which.max(d$year), ]))
tc <- data.frame(iso = last$iso, year = last$year, gdp_pc = last$gdp_pc, renew_pct = last$renew_pct,
                 industry_pct = last$industry_pct, urban_pct = last$urban_pct, fdi_pct = last$fdi_pct,
                 observed_co2_pc = last$co2_pc, R_fitted_ln_co2 = fit_ln[paste(last$iso, last$year, sep = "-")])
write.csv(tc, "output/test_cases_R.csv", row.names = FALSE)

# diagnostics summary table
dg <- data.frame(group=character(), test=character(), h0=character(), statistic=numeric(), p_value=numeric(), decision=character())
add <- function(group, test, h0, h) {
  st <- suppressWarnings(as.numeric(h$statistic)[1]); p <- as.numeric(h$p.value)[1]
  dg[nrow(dg) + 1, ] <<- list(group, test, h0, st, p, ifelse(p < 0.05, "Reject H0 (5%)", "Do not reject H0"))
}
add("Model selection", "Chow F test (pooled vs FE)", "Country intercepts are equal", pFtest(fe, pool))
add("Model selection", "Breusch-Pagan LM (pooled vs RE)", "No random effect variance", plmtest(pool, type = "bp"))
if (!is.null(re)) add("Model selection", "Hausman (RE vs FE)", "RE estimator is consistent", phtest(fe, re))
add("Residual diagnostics", "Breusch-Pagan", "Constant variance", bptest(fe))
add("Residual diagnostics", "Breusch-Godfrey (order 1)", "No serial correlation", pbgtest(fe, order = 1))
add("Residual diagnostics", "Wooldridge first-difference", "No serial correlation", pwfdtest(f, data = pdat))
add("Residual diagnostics", "Pesaran CD", "No cross-sectional dependence", pcdtest(fe, test = "cd"))
add("Residual diagnostics", "Jarque-Bera", "Residuals are normal", jarque.bera.test(as.numeric(res_fe)))
add("Residual diagnostics", "RESET (LSDV)", "Functional form is correct", resettest(lsdv, power = 2:3, type = "fitted"))
for (v in c("ln_co2_pc","ln_gdp_pc","renew_pct","industry_pct","urban_pct","fdi_pct")) {
  d <- full[c("iso","year",v)]; sdv <- tapply(d[[v]], d$iso, sd, na.rm = TRUE); d <- d[d$iso %in% names(sdv)[sdv > 1e-8], ]
  pv <- pdata.frame(d, index = c("iso","year"))
  pt <- tryCatch(purtest(pv[[v]], test = "ips", exo = "trend", lags = "AIC", pmax = 3),
                 error = function(e) tryCatch(purtest(pv[[v]], test = "ips", exo = "trend", lags = 1), error = function(e2) NULL))
  if (!is.null(pt)) dg[nrow(dg) + 1, ] <- list("Panel unit root (IPS, level)", paste("IPS:", v), "Unit root in all series",
                                              as.numeric(pt$statistic$statistic), as.numeric(pt$statistic$p.value),
                                              ifelse(pt$statistic$p.value < 0.05, "Reject H0 (5%)", "Do not reject H0"))
}
write.csv(dg, "output/diagnostics_summary.csv", row.names = FALSE)
vf <- vif(lm(f, data = dat)); write.csv(data.frame(variable = names(vf), VIF = as.numeric(vf)), "output/vif.csv", row.names = FALSE)
cat("\nSaved to the output folder: fe_coefficients, fe_vcov_driscoll_kraay, fe_country_effects, model_constants,\n  test_cases_R, diagnostics_summary, vif, robustness_table, out_of_sample, descriptive_stats, correlation_matrix\n")
sink()
