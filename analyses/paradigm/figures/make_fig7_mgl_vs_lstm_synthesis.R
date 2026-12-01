# Figure 7: 4-Panel Cross-Linguistic and Lemma-Level Synthesis of
# Vowel-Tier MGL vs. Neural BiLSTM (94 Orthographic Units: 45 Verbs, 49 Nouns)
# Outputs:
#   - analyses/paradigm/results/neural/mgl_vs_lstm_unit_comparison.csv (106 units)
#   - analyses/paradigm/figures/fig7_mgl_vs_lstm_synthesis.{png,pdf} (6.5 x 5.8 in @ 300 DPI)

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
fig_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else normalizePath("analyses/paradigm/figures", mustWork = FALSE)
root_dir <- normalizePath(file.path(fig_dir, "../../.."), mustWork = FALSE)
source(file.path(fig_dir, "_style.R"))

load_or_build_unit_comparison <- function(root_path) {
  cmp_csv   <- file.path(root_path, "analyses/paradigm/results/neural/mgl_vs_lstm_unit_comparison.csv")
  mgl_l_csv <- file.path(root_path, "analyses/paradigm/results/mgl/lemma_outcomes_uniform120.csv")
  neu_l_csv <- file.path(root_path, "analyses/paradigm/results/neural/lemma_outcomes_uniform120.csv")
  use_fallback <- identical(Sys.getenv("FORCE_CSV_FALLBACK"), "1")

  if (!use_fallback && file.exists(mgl_l_csv) && file.exists(neu_l_csv)) {
    usum  <- read.csv(file.path(root_path, "analyses/paradigm/data/unit_summary.csv"), stringsAsFactors = FALSE)
    mgl_u <- read.csv(file.path(root_path, "analyses/paradigm/results/mgl/unit_outcomes_uniform120.csv"), stringsAsFactors = FALSE)
    neu_u <- read.csv(file.path(root_path, "analyses/paradigm/results/neural/unit_outcomes_uniform120.csv"), stringsAsFactors = FALSE)
    mgl_l <- read.csv(mgl_l_csv, stringsAsFactors = FALSE)
    neu_l <- read.csv(neu_l_csv, stringsAsFactors = FALSE)

    ml <- merge(
      mgl_l[, c("unit_id", "lemma_id", "h_tree_lemma")],
      neu_l[, c("unit_id", "lemma_id", "h_tree_lemma")],
      by = c("unit_id", "lemma_id"),
      suffixes = c("_mgl", "_lstm")
    )
    stopifnot(nrow(ml) == sum(mgl_u$n_test_lemmas))

    u_ids <- sort(unique(mgl_u$unit_id))
    lem_stats <- do.call(rbind, lapply(u_ids, function(uid) {
      sub <- ml[ml$unit_id == uid, , drop = FALSE]
      r_val   <- suppressWarnings(cor(sub$h_tree_lemma_mgl, sub$h_tree_lemma_lstm, method = "pearson"))
      rho_val <- suppressWarnings(cor(sub$h_tree_lemma_mgl, sub$h_tree_lemma_lstm, method = "spearman"))
      if (!is.finite(r_val))   r_val   <- 0
      if (!is.finite(rho_val)) rho_val <- 0
      data.frame(
        unit_id = uid,
        lemma_pearson_r = round(r_val, 6),
        lemma_spearman_rho = round(rho_val, 6),
        stringsAsFactors = FALSE
      )
    }))

    u <- merge(
      usum[, c("unit_id", "glottocode", "language_name", "family_name", "pos", "representation", "n_cells_distinct")],
      mgl_u[, c("unit_id", "n_test_lemmas", "h_tree_bits", "h_tree_se", "acc_tree_mean", "rel_tree_mean", "base_cell_modal")],
      by = "unit_id"
    )
    names(u)[names(u) == "h_tree_bits"]     <- "h_tree_mgl"
    names(u)[names(u) == "h_tree_se"]       <- "h_tree_se_mgl"
    names(u)[names(u) == "acc_tree_mean"]   <- "acc_tree_mgl"
    names(u)[names(u) == "rel_tree_mean"]   <- "rel_tree_mgl"
    names(u)[names(u) == "base_cell_modal"] <- "base_cell_mgl"

    u <- merge(
      u,
      neu_u[, c("unit_id", "h_tree_bits", "h_tree_se", "acc_tree_mean", "rel_tree_mean", "base_cell_modal")],
      by = "unit_id"
    )
    names(u)[names(u) == "h_tree_bits"]     <- "h_tree_lstm"
    names(u)[names(u) == "h_tree_se"]       <- "h_tree_se_lstm"
    names(u)[names(u) == "acc_tree_mean"]   <- "acc_tree_lstm"
    names(u)[names(u) == "rel_tree_mean"]   <- "rel_tree_lstm"
    names(u)[names(u) == "base_cell_modal"] <- "base_cell_lstm"

    u$diff_h_lstm_minus_mgl   <- round(u$h_tree_lstm - u$h_tree_mgl, 6)
    u$diff_acc_lstm_minus_mgl <- round(u$acc_tree_lstm - u$acc_tree_mgl, 6)
    u$same_modal_base         <- u$base_cell_mgl == u$base_cell_lstm
    u <- merge(u, lem_stats, by = "unit_id")
    u <- u[order(u$unit_id), , drop = FALSE]

    req_cols <- c(
      "unit_id", "glottocode", "language_name", "family_name", "pos", "representation",
      "n_cells_distinct", "n_test_lemmas",
      "h_tree_mgl", "h_tree_se_mgl", "h_tree_lstm", "h_tree_se_lstm", "diff_h_lstm_minus_mgl",
      "acc_tree_mgl", "acc_tree_lstm", "diff_acc_lstm_minus_mgl",
      "rel_tree_mgl", "rel_tree_lstm",
      "lemma_pearson_r", "lemma_spearman_rho",
      "base_cell_mgl", "base_cell_lstm", "same_modal_base"
    )
    u <- u[, req_cols]
    stopifnot(nrow(u) == 106L)
    write.csv(u, cmp_csv, row.names = FALSE, quote = FALSE)
  }

  if (!file.exists(cmp_csv)) {
    stop("Missing tracked comparison table: analyses/paradigm/results/neural/mgl_vs_lstm_unit_comparison.csv")
  }
  read.csv(cmp_csv, stringsAsFactors = FALSE)
}

lins_ccc <- function(x, y) {
  ok <- is.finite(x) & is.finite(y)
  x <- x[ok]; y <- y[ok]
  mx <- mean(x); my <- mean(y)
  vx <- mean((x - mx)^2)
  vy <- mean((y - my)^2)
  cxy <- mean((x - mx) * (y - my))
  2 * cxy / (vx + vy + (mx - my)^2)
}

shorten_lang <- function(x) {
  map <- c(
    "Asturian-Leonese-Cantabrian" = "Asturian",
    "Serbian-Croatian-Bosnian"    = "Serbo-Croatian",
    "Halh Mongolian"              = "Mongolian",
    "Eastern Armenian"            = "E. Armenian",
    "Northern Kurdish"            = "N. Kurdish",
    "North Azerbaijani"           = "N. Azerbaijani",
    "Eastern Yiddish"             = "E. Yiddish",
    "Southern Aymara"             = "S. Aymara",
    "Southern Pashto"             = "S. Pashto",
    "Modern Greek"                = "Mod. Greek"
  )
  idx <- match(x, names(map))
  ifelse(is.na(idx), x, unname(map[idx]))
}

cmp <- load_or_build_unit_comparison(root_dir)
orth <- subset(cmp, representation == "orth")
orth$short_lang <- shorten_lang(orth$language_name)
orth$short_unit <- paste(orth$short_lang, orth$pos)

n_orth <- nrow(orth)
n_v    <- sum(orth$pos == "V")
n_n    <- sum(orth$pos == "N")
stopifnot(n_orth == 94L, n_v == 45L, n_n == 49L)

lbl_v <- sprintf("Verbs (%d)", n_v)
lbl_n <- sprintf("Nouns (%d)", n_n)
cat_levels <- c(lbl_v, lbl_n)

orth$cat_lbl <- factor(ifelse(orth$pos == "V", lbl_v, lbl_n), levels = cat_levels)

# --- Panel A: Cross-linguistic entropy H_tree (MGL vs. BiLSTM, n = 94 orth) ---
r_h_orth   <- cor(orth$h_tree_mgl, orth$h_tree_lstm)
rho_h_orth <- cor(orth$h_tree_mgl, orth$h_tree_lstm, method = "spearman")
ccc_h_orth <- lins_ccc(orth$h_tree_mgl, orth$h_tree_lstm)

a_spec <- data.frame(
  unit_id = c("icel1247_N_orth", "kare1335_V_orth", "lith1251_V_orth",
              "taga1270_V_orth", "gulf1241_V_orth", "mode1248_N_orth", "moks1248_V_orth"),
  lx     = c(1.25, 0.02, -0.08, 5.22, 3.45, 5.58, 6.98),
  ly     = c(3.85, 3.05,  2.28, 3.65, 1.94, 1.50, 3.12),
  hjust  = c(0.50, 0.00,  0.00, 0.45, 0.00, 0.00, 0.88),
  sy_off = c(-0.20, -0.20, -0.20, -0.20, 0.20, 0.20, -0.20),
  stringsAsFactors = FALSE
)
a_labs <- merge(orth, a_spec, by = "unit_id")
a_labs$txt_col <- ifelse(a_labs$pos == "V", COL_VERB, COL_NOUN_TXT)

pA <- ggplot(orth, aes(x = h_tree_mgl, y = h_tree_lstm, colour = cat_lbl, shape = cat_lbl)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = GREY_MID, linewidth = 0.45) +
  geom_segment(aes(x = pmax(0, h_tree_mgl - h_tree_se_mgl), xend = h_tree_mgl + h_tree_se_mgl,
                   y = h_tree_lstm, yend = h_tree_lstm),
               alpha = 0.30, linewidth = 0.32, show.legend = FALSE) +
  geom_segment(aes(x = h_tree_mgl, xend = h_tree_mgl,
                   y = pmax(0, h_tree_lstm - h_tree_se_lstm), yend = h_tree_lstm + h_tree_se_lstm),
               alpha = 0.30, linewidth = 0.32, show.legend = FALSE) +
  geom_point(size = 1.65, alpha = 0.88) +
  geom_segment(data = a_labs,
               aes(x = h_tree_mgl, y = h_tree_lstm, xend = lx, yend = ly + sy_off),
               colour = GREY_LT, linewidth = 0.28, inherit.aes = FALSE) +
  geom_text(data = a_labs,
            aes(x = lx, y = ly, label = short_unit, hjust = hjust),
            colour = a_labs$txt_col, size = 7.0 / .pt, family = "Helvetica", inherit.aes = FALSE) +
  annotate("text", x = -0.05, y = 7.62, hjust = 0, vjust = 1,
           label = sprintf("n = %d (%d V, %d N)\nr = %.2f, \u03c1 = %.2f, CCC = %.2f",
                           n_orth, n_v, n_n, r_h_orth, rho_h_orth, ccc_h_orth),
           size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.12, family = "Helvetica") +
  scale_colour_manual(values = setNames(c(COL_VERB, COL_NOUN), cat_levels), name = NULL) +
  scale_shape_manual(values = setNames(c(16, 17), cat_levels), name = NULL) +
  scale_x_continuous(breaks = c(0, 2, 4, 6)) +
  scale_y_continuous(breaks = c(0, 2, 4, 6)) +
  coord_cartesian(xlim = c(-0.15, 7.80), ylim = c(-0.15, 7.80)) +
  labs(
    title = "a   Cross-linguistic entropy: MGL vs. BiLSTM",
    x = expression("Vowel-tier MGL " * italic(H)[tree] * " (bits)"),
    y = expression("Neural BiLSTM " * italic(H)[tree] * " (bits)")
  ) +
  theme_track2() +
  theme(
    legend.position = c(0.79, 0.10),
    legend.background = element_rect(fill = "white", colour = NA),
    legend.key.height = unit(8.5, "pt"),
    legend.key.width  = unit(10, "pt"),
    legend.text = element_text(size = 7.0, colour = INK2)
  )

# --- Panel B: Exact-match accuracy Acc_tree (MGL vs. BiLSTM, n = 94 orth) ---
r_a_orth    <- cor(orth$acc_tree_mgl, orth$acc_tree_lstm)
rho_a_orth  <- cor(orth$acc_tree_mgl, orth$acc_tree_lstm, method = "spearman")
ccc_a_orth  <- lins_ccc(orth$acc_tree_mgl, orth$acc_tree_lstm)
med_a_mgl   <- 100 * median(orth$acc_tree_mgl)
med_a_lstm  <- 100 * median(orth$acc_tree_lstm)

b_spec <- data.frame(
  unit_id = c("moks1248_V_orth", "taga1270_V_orth", "mode1248_N_orth",
              "icel1247_N_orth", "kare1335_V_orth", "lith1251_V_orth"),
  lx     = c(0.558, 0.590, 0.680, 0.855, 0.942, 0.985),
  ly     = c(0.710, 0.768, 0.588, 0.575, 0.642, 0.728),
  hjust  = c(0.00,  0.00,  0.50,  1.00,  0.65,  0.85),
  sy_off = c(-0.015, -0.015, 0.015, 0.008, 0.015, 0.015),
  stringsAsFactors = FALSE
)
b_labs <- merge(orth, b_spec, by = "unit_id")
b_labs$txt_col <- ifelse(b_labs$pos == "V", COL_VERB, COL_NOUN_TXT)

pB <- ggplot(orth, aes(x = acc_tree_mgl, y = acc_tree_lstm, colour = cat_lbl, shape = cat_lbl)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = GREY_MID, linewidth = 0.45) +
  geom_point(size = 1.65, alpha = 0.88, show.legend = FALSE) +
  geom_segment(data = b_labs,
               aes(x = acc_tree_mgl, y = acc_tree_lstm, xend = lx, yend = ly + sy_off),
               colour = GREY_LT, linewidth = 0.28, inherit.aes = FALSE) +
  geom_text(data = b_labs,
            aes(x = lx, y = ly, label = short_unit, hjust = hjust),
            colour = b_labs$txt_col, size = 7.0 / .pt, family = "Helvetica", inherit.aes = FALSE) +
  annotate("text", x = 0.558, y = 1.022, hjust = 0, vjust = 1,
           label = sprintf("r = %.2f, \u03c1 = %.2f, CCC = %.2f\nMedian: MGL %.1f%%, BiLSTM %.1f%%",
                           r_a_orth, rho_a_orth, ccc_a_orth, med_a_mgl, med_a_lstm),
           size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.12, family = "Helvetica") +
  scale_colour_manual(values = setNames(c(COL_VERB, COL_NOUN), cat_levels), name = NULL) +
  scale_shape_manual(values = setNames(c(16, 17), cat_levels), name = NULL) +
  scale_x_continuous(breaks = c(0.6, 0.7, 0.8, 0.9, 1.0), labels = c("0.6", "0.7", "0.8", "0.9", "1.0")) +
  scale_y_continuous(breaks = c(0.6, 0.7, 0.8, 0.9, 1.0), labels = c("0.6", "0.7", "0.8", "0.9", "1.0")) +
  coord_cartesian(xlim = c(0.55, 1.025), ylim = c(0.55, 1.03)) +
  labs(
    title = "b   Exact-match accuracy: MGL vs. BiLSTM",
    x = expression("Vowel-tier MGL " * Acc[tree]),
    y = expression("Neural BiLSTM " * Acc[tree])
  ) +
  theme_track2()

# --- Panel C: Predictability across principal-part conditioning budgets (n = 94 orth) ---
mgl_u_tr <- read.csv(file.path(root_dir, "analyses/paradigm/results/mgl/unit_outcomes_uniform120.csv"), stringsAsFactors = FALSE)
neu_u_tr <- read.csv(file.path(root_dir, "analyses/paradigm/results/neural/unit_outcomes_uniform120.csv"), stringsAsFactors = FALSE)
uk <- merge(
  mgl_u_tr[, c("unit_id", "h_k1_bits", "acc_k1_mean", "h_k3_bits", "acc_k3_mean", "h_tree_bits", "acc_tree_mean")],
  neu_u_tr[, c("unit_id", "h_k1_bits", "acc_k1_mean", "h_k3_bits", "acc_k3_mean", "h_tree_bits", "acc_tree_mean")],
  by = "unit_id",
  suffixes = c("_mgl", "_lstm")
)
uk <- uk[uk$unit_id %in% orth$unit_id, , drop = FALSE]
stopifnot(nrow(uk) == n_orth)

reg_defs <- list(
  list(idx = 1, label = "k = 1\n(1 base)",  acc_col = "acc_k1_mean",   h_col = "h_k1_bits"),
  list(idx = 2, label = "k = 3\n(3 bases)", acc_col = "acc_k3_mean",   h_col = "h_k3_bits"),
  list(idx = 3, label = "Full tree",        acc_col = "acc_tree_mean", h_col = "h_tree_bits")
)

set.seed(2026)
pts_c <- do.call(rbind, lapply(reg_defs, function(rg) {
  a_mgl  <- uk[[paste0(rg$acc_col, "_mgl")]]
  a_lstm <- uk[[paste0(rg$acc_col, "_lstm")]]
  n_u <- length(a_mgl)
  rbind(
    data.frame(reg_idx = rg$idx, model = "Vowel-tier MGL",
               x = rg$idx - 0.13 + runif(n_u, -0.045, 0.045), acc = a_mgl, stringsAsFactors = FALSE),
    data.frame(reg_idx = rg$idx, model = "Neural BiLSTM",
               x = rg$idx + 0.13 + runif(n_u, -0.045, 0.045), acc = a_lstm, stringsAsFactors = FALSE)
  )
}))
pts_c$model <- factor(pts_c$model, levels = c("Vowel-tier MGL", "Neural BiLSTM"))

sum_c <- do.call(rbind, lapply(reg_defs, function(rg) {
  a_mgl  <- uk[[paste0(rg$acc_col, "_mgl")]]
  a_lstm <- uk[[paste0(rg$acc_col, "_lstm")]]
  h_mgl  <- uk[[paste0(rg$h_col, "_mgl")]]
  h_lstm <- uk[[paste0(rg$h_col, "_lstm")]]
  rbind(
    data.frame(reg_idx = rg$idx, model = "Vowel-tier MGL", x = rg$idx - 0.13,
               q25 = unname(quantile(a_mgl, 0.25)), med = median(a_mgl), q75 = unname(quantile(a_mgl, 0.75)),
               med_h = median(h_mgl), stringsAsFactors = FALSE),
    data.frame(reg_idx = rg$idx, model = "Neural BiLSTM", x = rg$idx + 0.13,
               q25 = unname(quantile(a_lstm, 0.25)), med = median(a_lstm), q75 = unname(quantile(a_lstm, 0.75)),
               med_h = median(h_lstm), stringsAsFactors = FALSE)
  )
}))
sum_c$model <- factor(sum_c$model, levels = c("Vowel-tier MGL", "Neural BiLSTM"))

cor_c <- do.call(rbind, lapply(reg_defs, function(rg) {
  a_mgl  <- uk[[paste0(rg$acc_col, "_mgl")]]
  a_lstm <- uk[[paste0(rg$acc_col, "_lstm")]]
  data.frame(
    reg_idx = rg$idx,
    lbl = sprintf("r = %.2f\n\u03c1 = %.2f",
                  cor(a_mgl, a_lstm),
                  cor(a_mgl, a_lstm, method = "spearman")),
    stringsAsFactors = FALSE
  )
}))

h_mgl_s  <- subset(sum_c, model == "Vowel-tier MGL")
h_lstm_s <- subset(sum_c, model == "Neural BiLSTM")
h_note <- sprintf("Median H (bits), k=1 / k=3 / Tree:\nMGL: %.2f / %.2f / %.2f | BiLSTM: %.2f / %.2f / %.2f",
                  h_mgl_s$med_h[1], h_mgl_s$med_h[2], h_mgl_s$med_h[3],
                  h_lstm_s$med_h[1], h_lstm_s$med_h[2], h_lstm_s$med_h[3])

pC <- ggplot() +
  geom_point(data = pts_c,
             aes(x = x, y = acc, colour = model),
             shape = 16, size = 1.05, alpha = 0.22, show.legend = FALSE) +
  geom_line(data = sum_c,
            aes(x = x, y = med, group = model, colour = model, linetype = model),
            linewidth = 0.65) +
  geom_segment(data = sum_c,
               aes(x = x, xend = x, y = q25, yend = q75, colour = model),
               linewidth = 1.15, show.legend = FALSE) +
  geom_point(data = sum_c,
             aes(x = x, y = med, colour = model, shape = model, fill = model),
             size = 2.05, stroke = 0.70) +
  geom_text(data = cor_c,
            aes(x = reg_idx, y = 1.035, label = lbl),
            vjust = 0, size = 7.0 / .pt, colour = INK2, lineheight = 1.04, family = "Helvetica") +
  annotate("text", x = 3.45, y = 0.25, hjust = 1, vjust = 0,
           label = h_note, size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.12, family = "Helvetica") +
  scale_colour_manual(values = c("Vowel-tier MGL" = INK, "Neural BiLSTM" = COL_BREADTH), name = NULL) +
  scale_fill_manual(values = c("Vowel-tier MGL" = INK, "Neural BiLSTM" = "white"), name = NULL) +
  scale_shape_manual(values = c("Vowel-tier MGL" = 21, "Neural BiLSTM" = 23), name = NULL) +
  scale_linetype_manual(values = c("Vowel-tier MGL" = "solid", "Neural BiLSTM" = "dashed"), name = NULL) +
  scale_x_continuous(breaks = c(1, 2, 3),
                     labels = vapply(reg_defs, function(z) z$label, character(1))) +
  scale_y_continuous(breaks = c(0.4, 0.6, 0.8, 1.0), labels = c("0.4", "0.6", "0.8", "1.0")) +
  coord_cartesian(xlim = c(0.55, 3.45), ylim = c(0.24, 1.18)) +
  labs(
    title = "c   Predictability by conditioning budget",
    x = "Diagnostic paradigm cells conditioned on",
    y = "Exact-match accuracy"
  ) +
  theme_track2() +
  theme(
    panel.grid.major.x = element_blank(),
    axis.text.x = element_text(lineheight = 0.95, margin = margin(t = 2)),
    axis.title.x = element_text(margin = margin(t = 8)),
    legend.position = c(0.75, 0.30),
    legend.background = element_rect(fill = "white", colour = NA),
    legend.key.height = unit(8.0, "pt"),
    legend.key.width  = unit(12, "pt"),
    legend.text = element_text(size = 7.0, colour = INK_BODY)
  )

# --- Panel D: Within-language lemma concordance strictly across 94 orth units ---
d_levels <- c(lbl_n, lbl_v)
orth$d_grp <- factor(as.character(orth$cat_lbl), levels = d_levels)
row_centers <- c(1.62, 2.82)
orth$y_num <- row_centers[as.numeric(orth$d_grp)]

set.seed(2026)
orth$y_jit <- orth$y_num + runif(nrow(orth), -0.13, 0.13)

grp_sum <- do.call(rbind, lapply(seq_along(d_levels), function(i) {
  lv <- d_levels[i]
  sub <- orth[orth$d_grp == lv, , drop = FALSE]
  col_i <- if (lv == lbl_v) COL_VERB else COL_NOUN
  data.frame(
    d_grp = lv,
    y_num = row_centers[i],
    q25 = unname(quantile(sub$lemma_pearson_r, 0.25)),
    med = median(sub$lemma_pearson_r),
    q75 = unname(quantile(sub$lemma_pearson_r, 0.75)),
    col = col_i,
    stringsAsFactors = FALSE
  )
}))

med_r   <- median(orth$lemma_pearson_r)
iqr_r1  <- unname(quantile(orth$lemma_pearson_r, 0.25))
iqr_r3  <- unname(quantile(orth$lemma_pearson_r, 0.75))
pos_r   <- sum(orth$lemma_pearson_r > 0)

med_rho  <- median(orth$lemma_spearman_rho)
iqr_s1   <- unname(quantile(orth$lemma_spearman_rho, 0.25))
iqr_s3   <- unname(quantile(orth$lemma_spearman_rho, 0.75))
pos_rho  <- sum(orth$lemma_spearman_rho > 0)
tot_lem  <- format(sum(orth$n_test_lemmas), big.mark = ",", trim = TRUE)

y_labels_short <- c(
  sprintf("Nouns\n(%d)", n_n),
  sprintf("Verbs\n(%d)", n_v)
)

pD <- ggplot(orth, aes(x = lemma_pearson_r, y = y_jit, colour = cat_lbl, shape = cat_lbl)) +
  annotate("segment", x = 0, xend = 0, y = 1.05, yend = 3.55,
           linetype = "dashed", colour = GREY_MID, linewidth = 0.45) +
  geom_point(size = 1.65, alpha = 0.84, show.legend = FALSE) +
  geom_segment(data = grp_sum,
               aes(x = q25, xend = q75, y = y_num + 0.26, yend = y_num + 0.26),
               colour = grp_sum$col, linewidth = 1.20, inherit.aes = FALSE) +
  geom_point(data = grp_sum,
             aes(x = med, y = y_num + 0.26),
             shape = 23, size = 2.05, stroke = 0.75, colour = grp_sum$col, fill = "white",
             inherit.aes = FALSE) +
  geom_text(data = grp_sum,
            aes(x = med, y = y_num + 0.44, label = sprintf("%.2f", med)),
            colour = ifelse(grp_sum$d_grp == lbl_n, COL_NOUN_TXT, grp_sum$col),
            size = 7.0 / .pt, fontface = "bold", family = "Helvetica", inherit.aes = FALSE) +
  annotate("rect", xmin = -0.10, xmax = 1.04, ymin = 0.18, ymax = 0.92,
           fill = "white", colour = NA) +
  annotate("text", x = 1.01, y = 0.88, hjust = 1, vjust = 1,
           label = sprintf("Pearson r: med %.2f [%.2f, %.2f] (%d/%d > 0)\nSpearman \u03c1: med %.2f [%.2f, %.2f] (%d/%d > 0)",
                           med_r, iqr_r1, iqr_r3, pos_r, n_orth,
                           med_rho, iqr_s1, iqr_s3, pos_rho, n_orth),
           size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.14, family = "Helvetica") +
  scale_colour_manual(values = setNames(c(COL_VERB, COL_NOUN), cat_levels), name = NULL) +
  scale_shape_manual(values = setNames(c(16, 17), cat_levels), name = NULL) +
  scale_x_continuous(breaks = c(0, 0.25, 0.5, 0.75, 1.0), labels = c("0", "0.25", "0.5", "0.75", "1.0")) +
  scale_y_continuous(breaks = row_centers, labels = y_labels_short) +
  coord_cartesian(xlim = c(-0.12, 1.05), ylim = c(0.18, 3.60)) +
  labs(
    title = sprintf("d   Within-unit lemma concordance (%s)", tot_lem),
    x = expression("Within-unit lemma Pearson " * italic(r) * " (" * italic(H)[tree] * ")"),
    y = NULL
  ) +
  theme_track2() +
  theme(
    panel.grid.major.y = element_blank(),
    axis.title.x = element_text(margin = margin(t = 8))
  )

fig7 <- (pA | pB) / (pC | pD)
save_track2_fig(fig7, fig_dir, "fig7_mgl_vs_lstm_synthesis", width = 6.5, height = 5.8, dpi = 300)
