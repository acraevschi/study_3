#!/usr/bin/env Rscript
# Figure 11 (Cross-Track): Raw-Scale Marginal Effects of Cross-Family f3_fixed
# Across Track 1 (5 Grambank 2PL IRT-SEM Domains) and Track 2 (MGL & BiLSTM H_tree).
#
# Panel a: Track 1 (5 Grambank domains, maximal 2PL IRT-SEM MA_2pl, n_A >= 3)
#          Predicted domain-mean feature probability (0-1) across raw f3_fixed (0 to 4.0 x 10^-3),
#          holding standardized covariates at sample mean (z = 0) and random effects at 0, with 80%/95% CI
#          ribbons, observed language rug ticks, and 0 -> 90th pct shift callouts.
# Panel b: Track 2 (Verbs n=42, Nouns n=47; maximal MGL & BiLSTM Stage-2 models, n_A >= 3)
#          Predicted conditional paradigm entropy H_tree (bits) across raw f3_fixed (0 to 2.5 x 10^-3),
#          holding continuous covariates at sample mean (z = 0), random effects at 0, and averaging over
#          empirical lexicon-provenance shares, with MGL (solid + 80%/95% CI) and BiLSTM (dashed + 80% CI).
#
# Exports standalone summary CSV: analyses/paradigm/results/stage2/marginal_effects_f3_summary.csv
# Supports FORCE_CSV_FALLBACK=1 to render without local .rds fits.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
})

source("analyses/paradigm/figures/_style.R")

OUT_DIR  <- "analyses/paradigm/figures"
FALLBACK_CSV <- "analyses/paradigm/results/stage2/marginal_effects_f3_summary.csv"
FORCE_FALLBACK <- nzchar(Sys.getenv("FORCE_CSV_FALLBACK"))

T1_DOMAINS <- data.frame(
  domain = c("v_breadth", "n_breadth", "np_agr", "v_irreg", "n_irreg"),
  label  = c("Verb breadth", "Noun breadth", "NP agreement", "Verb irreg.", "Noun irreg."),
  floor  = c(6L, 3L, 5L, 3L, 2L),
  k      = c(9L, 5L, 7L, 5L, 3L),
  col    = c(COL_BREADTH, COL_BREADTH, COL_MAG, COL_IRREG, COL_IRREG),
  col_txt = c(COL_BREADTH, COL_BREADTH, COL_MAG, COL_IRREG_TXT, COL_IRREG_TXT),
  stringsAsFactors = FALSE
)

t1_rds_paths <- sprintf(
  "analyses/grambank/latent_sem/fits/domain/sem1f__%s__MA_2pl__maximal_main_n3.rds",
  T1_DOMAINS$domain
)
t2_rds_paths <- c(
  "analyses/paradigm/results/stage2/fits/s2_V__main__maximal__h_tree_bits__f3_fixed_PS.rds",
  "analyses/paradigm/results/stage2/fits/s2_N__main__maximal__h_tree_bits__f3_fixed_PS.rds",
  "analyses/paradigm/results/stage2/fits/s2_neu_V__main__maximal__h_tree_neural_bits__f3_fixed_PS.rds",
  "analyses/paradigm/results/stage2/fits/s2_neu_N__main__maximal__h_tree_neural_bits__f3_fixed_PS.rds"
)

have_all_rds <- !FORCE_FALLBACK && all(file.exists(c(t1_rds_paths, t2_rds_paths)))

extract_marginal_summary <- function() {
  suppressPackageStartupMessages(library(posterior))
  rows_out <- list()

  # --- Track 1: 5 Grambank 2PL IRT-SEM maximal models ---
  ld <- read.csv("analyses/grambank/data/language_data.csv", stringsAsFactors = FALSE)
  e_sem <- read.csv("analyses/grambank/latent_sem/results_domain/exposure_sem_f3_fixed.csv",
                    stringsAsFactors = FALSE)
  e_sem <- subset(e_sem, set == "main" & min_n_ind == 3L)
  s1_res <- read.csv("analyses/grambank/latent_sem/results_domain/sem_1factor_results.csv",
                     stringsAsFactors = FALSE)

  f_grid_t1 <- seq(0, 0.004, length.out = 50L)

  for (i in seq_len(nrow(T1_DOMAINS))) {
    dom   <- T1_DOMAINS$domain[i]
    flr   <- T1_DOMAINS$floor[i]
    k_it  <- T1_DOMAINS$k[i]
    cod_c <- paste0(dom, "_coded")

    sub <- ld[ld$in_main == 1 & ld$has_area == 1 & ld[[cod_c]] >= flr, , drop = FALSE]
    sub <- merge(sub, e_sem[, c("glottocode", "eta_mean", "y_mean", "y_sd")], by = "glottocode")
    sub <- sub[order(sub$glottocode), , drop = FALSE]

    exp_n <- s1_res$n_lang[s1_res$domain == dom & s1_res$spec == "maximal" & s1_res$arch == "MA_2pl"][1]
    stopifnot(nrow(sub) == exp_n)

    eta_mu <- mean(sub$eta_mean)
    eta_sd <- sd(sub$eta_mean)
    y_mean <- sub$y_mean[1]
    y_sd   <- sub$y_sd[1]
    f_obs  <- pmax(0, y_mean + y_sd * sub$eta_mean)
    q90    <- unname(quantile(f_obs, 0.90))

    f_eval <- c(f_grid_t1, q90)
    x_eval <- ((f_eval - y_mean) / y_sd - eta_mu) / eta_sd

    fit <- readRDS(t1_rds_paths[i])
    dr  <- as_draws_matrix(fit$draws(c("alpha", "lambda", "b_x_vec")))
    alp <- dr[, paste0("alpha[", seq_len(k_it), "]"), drop = FALSE]
    lam <- dr[, paste0("lambda[", seq_len(k_it), "]"), drop = FALSE]
    bx  <- as.numeric(dr[, "b_x_vec[1]"])
    n_dr <- nrow(dr)

    p_mat <- matrix(0, nrow = n_dr, ncol = length(x_eval))
    for (g in seq_along(x_eval)) {
      eta_k <- alp + lam * (bx * x_eval[g])
      p_mat[, g] <- rowMeans(plogis(eta_k))
    }

    # Curve summary (first 50 points)
    for (g in seq_along(f_grid_t1)) {
      v <- p_mat[, g]
      rows_out[[length(rows_out) + 1L]] <- data.frame(
        track = "track1", panel = dom, learner = "sem_2pl", row_type = "curve",
        n_lang = nrow(sub), f3_raw = f_grid_t1[g], q90_raw = q90,
        med = median(v), q025 = unname(quantile(v, 0.025)),
        q10 = unname(quantile(v, 0.10)), q90 = unname(quantile(v, 0.90)),
        q975 = unname(quantile(v, 0.975)),
        stringsAsFactors = FALSE
      )
    }

    # Shift 0 -> q90
    dv <- p_mat[, length(x_eval)] - p_mat[, 1L]
    rows_out[[length(rows_out) + 1L]] <- data.frame(
      track = "track1", panel = dom, learner = "sem_2pl", row_type = "delta",
      n_lang = nrow(sub), f3_raw = NA_real_, q90_raw = q90,
      med = median(dv), q025 = unname(quantile(dv, 0.025)),
      q10 = unname(quantile(dv, 0.10)), q90 = unname(quantile(dv, 0.90)),
      q975 = unname(quantile(dv, 0.975)),
      stringsAsFactors = FALSE
    )

    # Observed rug points
    for (fv in f_obs) {
      rows_out[[length(rows_out) + 1L]] <- data.frame(
        track = "track1", panel = dom, learner = "sem_2pl", row_type = "rug",
        n_lang = nrow(sub), f3_raw = fv, q90_raw = q90,
        med = NA_real_, q025 = NA_real_, q10 = NA_real_, q90 = NA_real_, q975 = NA_real_,
        stringsAsFactors = FALSE
      )
    }
  }

  # --- Track 2: Verbs & Nouns, MGL & BiLSTM maximal models ---
  f_grid_t2 <- seq(0, 0.0025, length.out = 50L)

  t2_specs <- list(
    list(pos = "V", learner = "mgl",    y_col = "h_tree_bits",        rds = t2_rds_paths[1]),
    list(pos = "N", learner = "mgl",    y_col = "h_tree_bits",        rds = t2_rds_paths[2]),
    list(pos = "V", learner = "neural", y_col = "h_tree_neural_bits", rds = t2_rds_paths[3]),
    list(pos = "N", learner = "neural", y_col = "h_tree_neural_bits", rds = t2_rds_paths[4])
  )

  for (sp in t2_specs) {
    fit <- readRDS(sp$rds)
    d_fit <- fit$data
    active_gcs <- as.character(d_fit$lang)

    lang_df <- read.csv(sprintf("analyses/paradigm/results/stage2/prepared/language_data_%s.csv", sp$pos),
                        stringsAsFactors = FALSE)
    e_df <- read.csv(sprintf("analyses/paradigm/results/stage2/exposure_all_%s.csv", sp$pos),
                     stringsAsFactors = FALSE)
    e_df <- subset(e_df, measure == "f3_fixed" & set == "main" & min_n_ind == 3L)

    dd <- merge(lang_df[lang_df$glottocode %in% active_gcs, c("glottocode", sp$y_col), drop = FALSE],
                e_df[, c("glottocode", "eta_mean", "y_mean", "y_sd")],
                by = "glottocode")
    stopifnot(nrow(dd) == length(active_gcs))

    eta_mu <- mean(dd$eta_mean)
    eta_sd <- sd(dd$eta_mean)
    y_mean <- dd$y_mean[1]
    y_sd   <- dd$y_sd[1]
    h_mu   <- mean(dd[[sp$y_col]])
    h_sd   <- sd(dd[[sp$y_col]])
    f_obs  <- pmax(0, y_mean + y_sd * dd$eta_mean)
    q90    <- unname(quantile(f_obs, 0.90))

    f_eval <- c(f_grid_t2, q90)
    x_eval <- ((f_eval - y_mean) / y_sd - eta_mu) / eta_sd

    dr <- as_draws_matrix(fit)
    prov_tab <- prop.table(table(factor(d_fit$source_prov, levels = c("national", "paralex", "unimorph"))))
    p_par <- unname(prov_tab["paralex"])
    p_uni <- unname(prov_tab["unimorph"])

    int_eff <- as.numeric(dr[, "b_Intercept"]) +
      p_par * as.numeric(dr[, "b_source_provparalex"]) +
      p_uni * as.numeric(dr[, "b_source_provunimorph"])
    bx <- as.numeric(dr[, "b_x"])

    h_mat <- matrix(0, nrow = nrow(dr), ncol = length(x_eval))
    for (g in seq_along(x_eval)) {
      h_mat[, g] <- h_mu + h_sd * (int_eff + bx * x_eval[g])
    }

    for (g in seq_along(f_grid_t2)) {
      v <- h_mat[, g]
      rows_out[[length(rows_out) + 1L]] <- data.frame(
        track = "track2", panel = sp$pos, learner = sp$learner, row_type = "curve",
        n_lang = nrow(dd), f3_raw = f_grid_t2[g], q90_raw = q90,
        med = median(v), q025 = unname(quantile(v, 0.025)),
        q10 = unname(quantile(v, 0.10)), q90 = unname(quantile(v, 0.90)),
        q975 = unname(quantile(v, 0.975)),
        stringsAsFactors = FALSE
      )
    }

    dv <- h_mat[, length(x_eval)] - h_mat[, 1L]
    rows_out[[length(rows_out) + 1L]] <- data.frame(
      track = "track2", panel = sp$pos, learner = sp$learner, row_type = "delta",
      n_lang = nrow(dd), f3_raw = NA_real_, q90_raw = q90,
      med = median(dv), q025 = unname(quantile(dv, 0.025)),
      q10 = unname(quantile(dv, 0.10)), q90 = unname(quantile(dv, 0.90)),
      q975 = unname(quantile(dv, 0.975)),
      stringsAsFactors = FALSE
    )

    if (sp$learner == "mgl") {
      for (fv in f_obs) {
        rows_out[[length(rows_out) + 1L]] <- data.frame(
          track = "track2", panel = sp$pos, learner = "obs", row_type = "rug",
          n_lang = nrow(dd), f3_raw = fv, q90_raw = q90,
          med = NA_real_, q025 = NA_real_, q10 = NA_real_, q90 = NA_real_, q975 = NA_real_,
          stringsAsFactors = FALSE
        )
      }
    }
  }

  out_df <- do.call(rbind, rows_out)
  write.csv(out_df, FALLBACK_CSV, row.names = FALSE)
  cat("Extracted exact raw-scale marginal effects from .rds fits ->", FALLBACK_CSV, "\n")
  out_df
}

if (have_all_rds) {
  df_all <- extract_marginal_summary()
} else if (file.exists(FALLBACK_CSV)) {
  df_all <- read.csv(FALLBACK_CSV, stringsAsFactors = FALSE)
  cat("Loaded fallback marginal effects summary ->", FALLBACK_CSV, "\n")
} else {
  stop("Neither maximal .rds fits nor fallback CSV found: ", FALLBACK_CSV)
}

# ==============================================================================
# PANEL A: Track 1 (5 Grambank Domains, 2PL IRT-SEM, 2x3 with Reading Guide)
# ==============================================================================
make_t1_panel <- function(i) {
  dom     <- T1_DOMAINS$domain[i]
  lbl     <- T1_DOMAINS$label[i]
  col_m   <- T1_DOMAINS$col[i]
  col_txt <- T1_DOMAINS$col_txt[i]

  dc <- subset(df_all, track == "track1" & panel == dom & row_type == "curve")
  dr <- subset(df_all, track == "track1" & panel == dom & row_type == "rug" & f3_raw <= 0.004)
  dd <- subset(df_all, track == "track1" & panel == dom & row_type == "delta")[1, ]

  dc$f3_k <- dc$f3_raw * 1000
  dr$f3_k <- dr$f3_raw * 1000
  q90_k   <- dd$q90_raw * 1000

  delta_lbl <- sprintf(
    "\u0394p (0 to q90): %+.2f [%+.2f, %+.2f]",
    dd$med, dd$q025, dd$q975
  )

  # Place delta annotation cleanly in open vertical region (bottom for breadth, top for irreg/agr)
  ann_y <- if (dom %in% c("v_breadth", "n_breadth")) 0.06 else 0.94
  ann_vj <- if (dom %in% c("v_breadth", "n_breadth")) 0 else 1

  show_y <- i %in% c(1L, 4L)
  show_x <- i %in% c(3L, 4L, 5L)

  ggplot(dc, aes(x = f3_k)) +
    geom_vline(xintercept = q90_k, linetype = "dotted", colour = GREY_LT, linewidth = 0.4) +
    geom_ribbon(aes(ymin = q025, ymax = q975), fill = col_m, alpha = 0.14) +
    geom_ribbon(aes(ymin = q10, ymax = q90), fill = col_m, alpha = 0.28) +
    geom_line(aes(y = med), colour = col_m, linewidth = 0.9) +
    geom_rug(data = dr, aes(x = f3_k), inherit.aes = FALSE, sides = "b",
             colour = INK2, alpha = 0.42, length = unit(0.035, "npc"), linewidth = 0.25) +
    annotate("text", x = 0.08, y = ann_y, label = delta_lbl,
             hjust = 0, vjust = ann_vj, size = 2.48, family = "Helvetica",
             colour = INK_BODY) +
    scale_x_continuous(limits = c(0, 4.05), breaks = c(0, 1, 2, 3, 4), expand = c(0.02, 0)) +
    scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.25, 0.5, 0.75, 1),
                       labels = c("0.00", "0.25", "0.50", "0.75", "1.00"), expand = c(0.02, 0)) +
    labs(
      title = lbl,
      subtitle = sprintf("n = %d (k = %d)", dd$n_lang, T1_DOMAINS$k[i]),
      x = if (show_x) expression("Cross-family " * italic(f)[3] * " (" * 10^-3 * ")") else NULL,
      y = if (show_y) "Feature prob." else NULL
    ) +
    theme_track2(base_size = 8.0) +
    theme(
      plot.title = element_text(colour = col_txt, face = "bold", size = 8.1, margin = margin(b = 1)),
      plot.subtitle = element_text(colour = INK2, size = 7.1, margin = margin(b = 3)),
      axis.text.y = if (show_y) element_text(colour = INK2, size = 7.1) else element_blank(),
      axis.text.x = element_text(colour = INK2, size = 7.1),
      axis.title.x = element_text(colour = INK_BODY, size = 7.5, margin = margin(t = 2)),
      axis.title.y = element_text(colour = INK_BODY, size = 7.5, margin = margin(r = 3)),
      plot.margin = margin(3, 5, 3, 4)
    )
}

p_t1_list <- lapply(seq_len(nrow(T1_DOMAINS)), make_t1_panel)

# Reading guide in 6th slot of 2x3 Track 1 grid
p_guide <- ggplot() +
  annotate("text", x = 0.04, y = 0.94, label = "Reading guide", hjust = 0, vjust = 1,
           size = 2.8, family = "Helvetica", fontface = "bold", colour = INK) +
  annotate("rect", xmin = 0.04, xmax = 0.20, ymin = 0.66, ymax = 0.78, fill = GREY_MID, alpha = 0.16) +
  annotate("rect", xmin = 0.04, xmax = 0.20, ymin = 0.69, ymax = 0.75, fill = GREY_MID, alpha = 0.30) +
  annotate("segment", x = 0.04, xend = 0.20, y = 0.72, yend = 0.72, colour = INK_BODY, linewidth = 0.9) +
  annotate("text", x = 0.24, y = 0.72, label = "Median & 80%/95% CI",
           hjust = 0, vjust = 0.5, size = 2.50, family = "Helvetica", colour = INK_BODY) +
  annotate("segment", x = 0.12, xend = 0.12, y = 0.43, yend = 0.55, linetype = "dotted", colour = GREY_MID, linewidth = 0.55) +
  annotate("text", x = 0.24, y = 0.49, label = "q90 (~3.0 \u00d7 10\u207b\u00b3)",
           hjust = 0, vjust = 0.5, size = 2.50, family = "Helvetica", colour = INK_BODY) +
  annotate("segment", x = seq(0.05, 0.19, length.out = 6), xend = seq(0.05, 0.19, length.out = 6),
           y = 0.23, yend = 0.30, colour = INK2, alpha = 0.6, linewidth = 0.35) +
  annotate("text", x = 0.24, y = 0.27, label = "Observed languages",
           hjust = 0, vjust = 0.5, size = 2.50, family = "Helvetica", colour = INK_BODY) +
  annotate("text", x = 0.04, y = 0.05, label = "z = 0; random effects = 0",
           hjust = 0, vjust = 0, size = 2.48, family = "Helvetica", colour = INK2) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
  theme_void() +
  theme(plot.margin = margin(3, 4, 3, 4))

pA_grid <- (p_t1_list[[1]] | p_t1_list[[2]] | p_t1_list[[3]]) /
           (p_t1_list[[4]] | p_t1_list[[5]] | p_guide)

pA_header <- ggplot() +
  annotate("text", x = 0, y = 0.72,
           label = "a   Track 1 (Grambank 2PL IRT-SEM): predicted feature probability across raw f3",
           hjust = 0, vjust = 0.5, size = 3.15, family = "Helvetica", fontface = "bold", colour = INK) +
  annotate("text", x = 0, y = 0.18,
           label = "Domain-mean probability (0\u20131) for a typical language (z = 0, random effects = 0) across 0\u20134 \u00d7 10\u207b\u00b3",
           hjust = 0, vjust = 0.5, size = 2.55, family = "Helvetica", colour = INK2) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
  theme_void() +
  theme(plot.margin = margin(2, 4, 1, 4))

# ==============================================================================
# PANEL B: Track 2 (Verbs & Nouns, MGL & BiLSTM maximal models)
# ==============================================================================
make_t2_panel <- function(pos_code, title_txt, col_mgl, col_txt, show_y) {
  dc_m <- subset(df_all, track == "track2" & panel == pos_code & learner == "mgl" & row_type == "curve")
  dc_n <- subset(df_all, track == "track2" & panel == pos_code & learner == "neural" & row_type == "curve")
  dr   <- subset(df_all, track == "track2" & panel == pos_code & row_type == "rug" & f3_raw <= 0.0025)
  dd_m <- subset(df_all, track == "track2" & panel == pos_code & learner == "mgl" & row_type == "delta")[1, ]
  dd_n <- subset(df_all, track == "track2" & panel == pos_code & learner == "neural" & row_type == "delta")[1, ]

  dc_m$f3_k <- dc_m$f3_raw * 1000
  dc_n$f3_k <- dc_n$f3_raw * 1000
  dr$f3_k   <- dr$f3_raw * 1000
  q90_k     <- dd_m$q90_raw * 1000

  ann_txt <- sprintf(
    "0 to q90 (%.2f\u00d710\u207b\u00b3):\nMGL: %+.2f [%+.2f, %+.2f] bits\nBiLSTM: %+.2f [%+.2f, %+.2f] bits",
    q90_k, dd_m$med, dd_m$q025, dd_m$q975, dd_n$med, dd_n$q025, dd_n$q975
  )

  ymax <- max(dc_m$q975, dc_n$q975, 2.6, na.rm = TRUE)
  ylim_hi <- ceiling(ymax * 2) / 2

  ggplot() +
    geom_vline(xintercept = q90_k, linetype = "dotted", colour = GREY_LT, linewidth = 0.45) +
    # MGL: 95% & 80% CI ribbons + solid line
    geom_ribbon(data = dc_m, aes(x = f3_k, ymin = pmax(0, q025), ymax = q975),
                fill = col_mgl, alpha = 0.13) +
    geom_ribbon(data = dc_m, aes(x = f3_k, ymin = pmax(0, q10), ymax = q90),
                fill = col_mgl, alpha = 0.25) +
    geom_line(data = dc_m, aes(x = f3_k, y = med, linetype = "Vowel-tier MGL (80%/95% CI)"),
              colour = col_mgl, linewidth = 0.95) +
    # BiLSTM: subtle 80% CI ribbon + dashed dark-slate line
    geom_ribbon(data = dc_n, aes(x = f3_k, ymin = pmax(0, q10), ymax = q90),
                fill = COL_DIR_LOWER, alpha = 0.13) +
    geom_line(data = dc_n, aes(x = f3_k, y = med, linetype = "Neural BiLSTM (80% CI)"),
              colour = COL_DIR_LOWER, linewidth = 0.85) +
    geom_rug(data = dr, aes(x = f3_k), sides = "b", colour = INK2, alpha = 0.48,
             length = unit(0.035, "npc"), linewidth = 0.28) +
    annotate("text", x = 2.48, y = ylim_hi * 0.97, label = ann_txt,
             hjust = 1, vjust = 1, size = 2.48, family = "Helvetica",
             colour = INK_BODY, lineheight = 1.15) +
    scale_linetype_manual(
      name = NULL,
      values = c("Vowel-tier MGL (80%/95% CI)" = "solid", "Neural BiLSTM (80% CI)" = "dashed")
    ) +
    guides(linetype = guide_legend(override.aes = list(colour = INK_BODY))) +
    scale_x_continuous(limits = c(0, 2.55), breaks = seq(0, 2.5, 0.5), expand = c(0.02, 0)) +
    scale_y_continuous(limits = c(0, ylim_hi), expand = c(0.02, 0)) +
    labs(
      title = sprintf("%s (n = %d)", title_txt, dd_m$n_lang),
      x = expression("Cross-family " * italic(f)[3] * " (" * 10^-3 * ")"),
      y = if (show_y) expression("Predicted " * italic(H)[tree] * " (bits)") else NULL
    ) +
    theme_track2(base_size = 8.0) +
    theme(
      plot.title = element_text(colour = col_txt, face = "bold", size = 8.2, margin = margin(b = 2)),
      axis.text = element_text(colour = INK2, size = 7.2),
      axis.title.x = element_text(colour = INK_BODY, size = 7.6, margin = margin(t = 2)),
      axis.title.y = element_text(colour = INK_BODY, size = 7.6, margin = margin(r = 3)),
      legend.position = "bottom",
      legend.text = element_text(colour = INK_BODY, size = 7.2),
      legend.key.width = unit(0.85, "cm"),
      legend.margin = margin(t = 0, b = 0),
      plot.margin = margin(3, 6, 3, 4)
    )
}

pB_v <- make_t2_panel("V", "Verbs", COL_VERB, COL_VERB, TRUE)
pB_n <- make_t2_panel("N", "Nouns", COL_NOUN, COL_NOUN_TXT, FALSE)
pB_grid <- (pB_v | pB_n) + plot_layout(guides = "collect") & theme(legend.position = "bottom")

pB_header <- ggplot() +
  annotate("text", x = 0, y = 0.72,
           label = "b   Track 2 (Paradigm Predictability): predicted entropy (bits) across raw f3",
           hjust = 0, vjust = 0.5, size = 3.15, family = "Helvetica", fontface = "bold", colour = INK) +
  annotate("text", x = 0, y = 0.18,
           label = "Maximal models (z = 0, random effects = 0, weighted over lexicon provenance) across 0\u20132.5 \u00d7 10\u207b\u00b3",
           hjust = 0, vjust = 0.5, size = 2.55, family = "Helvetica", colour = INK2) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
  theme_void() +
  theme(plot.margin = margin(6, 4, 1, 4))

fig11 <- pA_header / pA_grid / pB_header / pB_grid +
  plot_layout(heights = c(0.08, 0.53, 0.08, 0.39)) &
  theme(plot.background = element_rect(fill = "white", colour = NA))

save_track2_fig(fig11, OUT_DIR, "fig11_marginal_effects", width = 6.50, height = 7.10, dpi = 300)
