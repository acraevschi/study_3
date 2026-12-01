# Figure 9: 4-Panel Cross-Track Construct Validity (Track 2 vs. Track 1 Grambank)
# Separates enumerative e-complexity (log |C|) from paradigmatic i-complexity (H_tree)
# across 5 Grambank latent domains and compares MGL vs. Neural BiLSTM side-by-side.
# Outputs: analyses/paradigm/figures/fig9_cross_track_grambank_validity.{png,pdf}

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
fig_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else normalizePath("analyses/paradigm/figures", mustWork = FALSE)
root_dir <- normalizePath(file.path(fig_dir, "../../.."), mustWork = FALSE)
source(file.path(fig_dir, "_style.R"))

# --- Load Tracked Inputs (FORCE_CSV_FALLBACK=1 safe) ---
cmp_all <- read.csv(file.path(root_dir, "analyses/paradigm/results/neural/mgl_vs_lstm_unit_comparison.csv"), stringsAsFactors = FALSE)
ld_v    <- read.csv(file.path(root_dir, "analyses/paradigm/results/stage2/prepared/language_data_V.csv"), stringsAsFactors = FALSE)
ld_n    <- read.csv(file.path(root_dir, "analyses/paradigm/results/stage2/prepared/language_data_N.csv"), stringsAsFactors = FALSE)
ct      <- read.csv(file.path(root_dir, "analyses/paradigm/results/stage2/cross_track_correlations.csv"), stringsAsFactors = FALSE)
eap_df  <- read.csv(file.path(root_dir, "analyses/grambank/latent_sem/results_domain/sem_latent_eap.csv"), stringsAsFactors = FALSE)
tr_n    <- ape::read.tree(file.path(root_dir, "analyses/paradigm/results/stage2/prepared/phylo_tree_N.nwk"))

orth   <- subset(cmp_all, representation == "orth")
orth_v <- subset(orth, pos == "V")
orth_n <- subset(orth, pos == "N")
orth_v$log_C <- log(orth_v$n_cells_distinct)
orth_n$log_C <- log(orth_n$n_cells_distinct)

# --- Shared PGLS helper (Brownian motion matching cross_track_correlations.csv) ---
run_pgls_brownian <- function(df, x_col, y_col, raw_tree) {
  tr_sub <- ape::compute.brlen(
    ape::collapse.singles(ape::keep.tip(raw_tree, df$glottocode)),
    method = "Grafen"
  )
  d <- data.frame(
    glottocode = df$glottocode,
    zx = as.numeric(scale(df[[x_col]])),
    zy = as.numeric(scale(df[[y_col]])),
    row.names = df$glottocode,
    stringsAsFactors = FALSE
  )
  fit <- nlme::gls(
    zy ~ zx,
    data = d,
    correlation = ape::corBrownian(1, phy = tr_sub, form = ~glottocode)
  )
  unname(summary(fit)$tTable["zx", "Value"])
}

# --- Panel a: e-complexity (log |C|) vs. Track-1 Grambank Breadth ---
dv_b <- subset(ld_v, !is.na(v_breadth_prop) & is.finite(log_C_distinct))
dn_b <- subset(ld_n, !is.na(n_breadth_prop) & is.finite(log_C_distinct))

row_vb <- subset(ct, comparison == "log_C_distinct_V_vs_Track1_v_breadth_prop")
row_nb <- subset(ct, comparison == "log_C_distinct_N_vs_Track1_n_breadth_prop")
stopifnot(nrow(row_vb) == 1L, nrow(row_nb) == 1L)

df_a <- rbind(
  data.frame(pos = "Verbs", x = dv_b$log_C_distinct, y = dv_b$v_breadth_prop, stringsAsFactors = FALSE),
  data.frame(pos = "Nouns", x = dn_b$log_C_distinct, y = dn_b$n_breadth_prop, stringsAsFactors = FALSE)
)
df_a$pos <- factor(df_a$pos, levels = c("Verbs", "Nouns"))

pA <- ggplot(df_a, aes(x = x, y = y, colour = pos, fill = pos, shape = pos, linetype = pos)) +
  geom_smooth(method = "lm", formula = y ~ x, alpha = 0.14, linewidth = 0.65) +
  geom_point(size = 1.65, alpha = 0.85) +
  annotate("rect", xmin = 2.00, xmax = 5.72, ymin = -0.26, ymax = 0.04,
           fill = "white", colour = NA) +
  annotate("text", x = 5.65, y = -0.23, hjust = 1, vjust = 0,
           label = sprintf("N (n=%d): r=%.2f, \u03c1=%.2f, PGLS \u03b2=%.2f\nV (n=%d): r=%.2f, \u03c1=%.2f, PGLS \u03b2=%.2f",
                           row_nb$n_overlap, row_nb$pearson_r, row_nb$spearman_rho, row_nb$pgls_std_beta,
                           row_vb$n_overlap, row_vb$pearson_r, row_vb$spearman_rho, row_vb$pgls_std_beta),
           size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.12, family = "Helvetica") +
  scale_colour_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), name = NULL) +
  scale_fill_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), name = NULL) +
  scale_shape_manual(values = c("Verbs" = 16, "Nouns" = 17), name = NULL) +
  scale_linetype_manual(values = c("Verbs" = "solid", "Nouns" = "dashed"), name = NULL) +
  scale_x_continuous(breaks = c(1, 2, 3, 4, 5)) +
  scale_y_continuous(breaks = c(0, 0.5, 1.0), labels = c("0", "0.5", "1")) +
  coord_cartesian(xlim = c(0.55, 5.75), ylim = c(-0.27, 1.16)) +
  labs(
    title = "a   e-complexity vs. Grambank breadth",
    x = expression("Log distinct paradigm cells (" * log * " |" * italic(C) * "|)"),
    y = "Track-1 breadth"
  ) +
  theme_track2() +
  theme(
    legend.position = c(0.24, 0.93),
    legend.direction = "horizontal",
    legend.background = element_rect(fill = "white", colour = NA),
    legend.key.height = unit(8.0, "pt"),
    legend.key.width  = unit(12, "pt"),
    legend.text = element_text(size = 7.0, colour = INK_BODY)
  )

# --- Panel b: 5-Domain Grambank Latent theta Profile (e- vs. i-complexity) ---
dom_specs <- data.frame(
  col   = c("theta_np_agr_eap", "theta_n_irreg_eap", "theta_v_irreg_eap", "theta_n_breadth_eap", "theta_v_breadth_eap"),
  label = c("NP agreement", "Noun irreg.", "Verb irreg.", "Noun breadth", "Verb breadth"),
  idx   = 1:5,
  stringsAsFactors = FALSE
)

b_rows <- list()
for (i in seq_len(nrow(dom_specs))) {
  cc  <- dom_specs$col[i]
  lbl <- dom_specs$label[i]
  idx <- dom_specs$idx[i]
  for (pos_nm in c("Verbs", "Nouns")) {
    src_df <- if (pos_nm == "Verbs") orth_v else orth_n
    mm <- merge(
      src_df[, c("glottocode", "log_C", "h_tree_mgl", "h_tree_lstm")],
      eap_df[, c("glottocode", cc), drop = FALSE],
      by = "glottocode"
    )
    ok <- is.finite(mm$log_C) & is.finite(mm$h_tree_mgl) &
          is.finite(mm$h_tree_lstm) & is.finite(mm[[cc]])
    mm <- mm[ok, , drop = FALSE]
    y_sgn <- if (pos_nm == "Verbs") 1 else -1
    b_rows[[length(b_rows) + 1L]] <- data.frame(
      domain  = lbl,
      dom_idx = idx,
      pos     = pos_nm,
      y_e     = idx + y_sgn * 0.24,
      y_i     = idx + y_sgn * 0.08,
      n       = nrow(mm),
      r_logc  = cor(mm$log_C, mm[[cc]]),
      r_mgl   = cor(mm$h_tree_mgl, mm[[cc]]),
      r_lstm  = cor(mm$h_tree_lstm, mm[[cc]]),
      stringsAsFactors = FALSE
    )
  }
}
df_b <- do.call(rbind, b_rows)
df_b$pos <- factor(df_b$pos, levels = c("Verbs", "Nouns"))

band_b <- data.frame(ymin = c(1.5, 3.5), ymax = c(2.5, 4.5))

pB <- ggplot(df_b) +
  geom_rect(data = band_b,
            aes(xmin = -0.68, xmax = 0.82, ymin = ymin, ymax = ymax),
            fill = "#f8f7f4", colour = NA, inherit.aes = FALSE) +
  annotate("segment", x = 0, xend = 0, y = 0.50, yend = 5.44,
           linetype = "dashed", colour = GREY_MID, linewidth = 0.45) +
  # i-complexity dumbbell (MGL <-> BiLSTM)
  geom_segment(aes(x = r_mgl, xend = r_lstm, y = y_i, yend = y_i, colour = pos),
               linewidth = 0.68, show.legend = FALSE) +
  geom_point(aes(x = r_mgl, y = y_i, colour = pos, fill = pos),
             shape = 21, size = 2.00, stroke = 0.55, show.legend = FALSE) +
  geom_point(aes(x = r_lstm, y = y_i, colour = pos),
             shape = 23, size = 1.90, stroke = 0.70, fill = "white", show.legend = FALSE) +
  # e-complexity (log |C|) on distinct outer sub-track
  geom_point(aes(x = r_logc, y = y_e, colour = pos),
             shape = 15, size = 1.85, show.legend = FALSE) +
  # Clean two-column key strip above the 5 domains
  annotate("rect", xmin = -0.68, xmax = 0.82, ymin = 5.45, ymax = 6.26,
           fill = "white", colour = NA) +
  annotate("segment", x = -0.66, xend = 0.80, y = 5.45, yend = 5.45,
           colour = GRID_WARM, linewidth = 0.35) +
  # Row 1: e-complexity (left) + Verbs POS (right, column-aligned)
  annotate("text", x = -0.66, y = 6.02, hjust = 0, vjust = 0.5,
           label = "e-complexity:", size = 7.0 / .pt, fontface = "bold",
           colour = INK_BODY, family = "Helvetica") +
  annotate("point", x = -0.20, y = 6.02, shape = 15, size = 1.85, colour = INK_BODY) +
  annotate("text", x = -0.15, y = 6.02, hjust = 0, vjust = 0.5,
           label = "log |C|", size = 7.0 / .pt, colour = INK_BODY, family = "Helvetica") +
  annotate("segment", x = 0.36, xend = 0.45, y = 6.02, yend = 6.02,
           colour = COL_VERB, linewidth = 1.8) +
  annotate("text", x = 0.48, y = 6.02, hjust = 0, vjust = 0.5,
           label = "Verbs (upper)", size = 7.0 / .pt, colour = COL_VERB, family = "Helvetica") +
  # Row 2: i-complexity (left) + Nouns POS (right, column-aligned)
  annotate("text", x = -0.66, y = 5.67, hjust = 0, vjust = 0.5,
           label = "i-complexity:", size = 7.0 / .pt, fontface = "bold",
           colour = INK_BODY, family = "Helvetica") +
  annotate("point", x = -0.20, y = 5.67, shape = 21, size = 1.95, stroke = 0.55,
           fill = INK_BODY, colour = INK_BODY) +
  annotate("text", x = -0.15, y = 5.67, hjust = 0, vjust = 0.5,
           label = "MGL", size = 7.0 / .pt, colour = INK_BODY, family = "Helvetica") +
  annotate("point", x = 0.05, y = 5.67, shape = 23, size = 1.85, stroke = 0.70,
           fill = "white", colour = INK_BODY) +
  annotate("text", x = 0.10, y = 5.67, hjust = 0, vjust = 0.5,
           label = "BiLSTM", size = 7.0 / .pt, colour = INK_BODY, family = "Helvetica") +
  annotate("segment", x = 0.36, xend = 0.45, y = 5.67, yend = 5.67,
           colour = COL_NOUN, linewidth = 1.8) +
  annotate("text", x = 0.48, y = 5.67, hjust = 0, vjust = 0.5,
           label = "Nouns (lower)", size = 7.0 / .pt, colour = COL_NOUN_TXT, family = "Helvetica") +
  scale_colour_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), name = NULL) +
  scale_fill_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), name = NULL) +
  scale_x_continuous(breaks = c(-0.5, -0.25, 0, 0.25, 0.5),
                     labels = c("-0.5", "-0.25", "0", "0.25", "0.5")) +
  scale_y_continuous(breaks = dom_specs$idx, labels = dom_specs$label, expand = c(0, 0)) +
  coord_cartesian(xlim = c(-0.68, 0.84), ylim = c(0.48, 6.24)) +
  labs(
    title = "b   5-domain latent profile: e- vs. i-complexity",
    x = expression("Correlation " * italic(r) * " with Grambank latent " * theta),
    y = NULL
  ) +
  theme_track2() +
  theme(panel.grid.major.y = element_blank())

# --- Panels c & d: Nominal MGL & BiLSTM H_tree vs. Grambank Noun Irregularity (n = 34) ---
m_nirr <- merge(
  orth_n[, c("glottocode", "h_tree_mgl", "h_tree_lstm")],
  ld_n[, c("glottocode", "n_irreg_prop")],
  by = "glottocode"
)
d_nirr <- subset(m_nirr, !is.na(n_irreg_prop) & is.finite(h_tree_mgl) & is.finite(h_tree_lstm))
d_nirr <- d_nirr[order(d_nirr$glottocode), , drop = FALSE]
stopifnot(nrow(d_nirr) == 34L)

set.seed(2026)
d_nirr$y_jit <- pmin(1.03, pmax(-0.03, d_nirr$n_irreg_prop + runif(nrow(d_nirr), -0.022, 0.022)))

m_eap_ni <- merge(
  orth_n[, c("glottocode", "h_tree_mgl", "h_tree_lstm")],
  eap_df[, c("glottocode", "theta_n_irreg_eap")],
  by = "glottocode"
)
m_eap_ni <- m_eap_ni[is.finite(m_eap_ni$h_tree_mgl) &
                     is.finite(m_eap_ni$h_tree_lstm) &
                     is.finite(m_eap_ni$theta_n_irreg_eap), , drop = FALSE]

build_irreg_panel <- function(x_col, panel_title, x_lab, y_lab, x_breaks, x_lim,
                              stat_rect, stat_x, stat_y, lab_spec,
                              ct_check_comp = NULL) {
  r_obs    <- cor(d_nirr[[x_col]], d_nirr$n_irreg_prop)
  rho_obs  <- suppressWarnings(cor(d_nirr[[x_col]], d_nirr$n_irreg_prop, method = "spearman"))
  beta_pgl <- run_pgls_brownian(d_nirr, x_col, "n_irreg_prop", tr_n)

  if (!is.null(ct_check_comp)) {
    row_ct <- subset(ct, comparison == ct_check_comp)
    stopifnot(
      nrow(row_ct) == 1L,
      abs(r_obs - row_ct$pearson_r) < 1e-4,
      abs(rho_obs - row_ct$spearman_rho) < 1e-4,
      abs(beta_pgl - row_ct$pgls_std_beta) < 1e-4
    )
  }

  r_eap    <- cor(m_eap_ni[[x_col]], m_eap_ni$theta_n_irreg_eap)
  rho_eap  <- suppressWarnings(cor(m_eap_ni[[x_col]], m_eap_ni$theta_n_irreg_eap, method = "spearman"))

  lab_df <- merge(d_nirr, lab_spec, by = "glottocode")
  lab_df$x_pt <- lab_df[[x_col]]
  seg_df <- subset(lab_df, has_leader)

  ggplot(d_nirr, aes(x = .data[[x_col]], y = y_jit)) +
    geom_smooth(aes(y = n_irreg_prop), method = "lm", formula = y ~ x,
                colour = COL_NOUN, fill = COL_NOUN, alpha = 0.16, linewidth = 0.7) +
    geom_point(colour = COL_NOUN, shape = 17, size = 1.65, alpha = 0.86) +
    geom_segment(data = seg_df,
                 aes(x = x_pt, y = y_jit, xend = lx_seg, yend = ly_seg),
                 colour = GREY_LT, linewidth = 0.28, inherit.aes = FALSE) +
    geom_text(data = lab_df,
              aes(x = lx, y = ly, label = short, hjust = hjust),
              size = 7.0 / .pt, colour = INK_BODY, family = "Helvetica", inherit.aes = FALSE) +
    annotate("rect", xmin = stat_rect[1], xmax = stat_rect[2],
             ymin = stat_rect[3], ymax = stat_rect[4],
             fill = "white", colour = NA) +
    annotate("text", x = stat_x, y = stat_y, hjust = 1, vjust = 0,
             label = sprintf("n=%d: r=%.2f, \u03c1=%.2f, PGLS \u03b2=%.2f\nLatent \u03b8 (n=%d): r=%.2f, \u03c1=%.2f",
                             nrow(d_nirr), r_obs, rho_obs, beta_pgl,
                             nrow(m_eap_ni), r_eap, rho_eap),
             size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.12, family = "Helvetica") +
    scale_x_continuous(breaks = x_breaks) +
    scale_y_continuous(breaks = c(0, 0.5, 1.0), labels = c("0", "0.5", "1")) +
    coord_cartesian(xlim = x_lim, ylim = c(-0.38, 1.13)) +
    labs(title = panel_title, x = x_lab, y = y_lab) +
    theme_track2()
}

lab_spec_c <- data.frame(
  glottocode = c("mode1248", "iris1253", "russ1263", "icel1247"),
  short      = c("Mod. Greek", "Irish", "Russian", "Icelandic"),
  lx         = c(4.92, 3.60, 1.24, 1.35),
  ly         = c(0.87, 0.87, 1.00, -0.15),
  lx_seg     = c(4.92, 3.60, 1.24, 1.35),
  ly_seg     = c(0.83, 0.83, 1.00, -0.11),
  hjust      = c(0.50, 0.50, 0.00, 0.50),
  has_leader = c(TRUE, TRUE, FALSE, TRUE),
  stringsAsFactors = FALSE
)

lab_spec_d <- data.frame(
  glottocode = c("mode1248", "iris1253", "russ1263", "icel1247"),
  short      = c("Mod. Greek", "Irish", "Russian", "Icelandic"),
  lx         = c(1.98, 2.66, 0.82, 2.50),
  ly         = c(0.87, 0.87, 1.00, 0.14),
  lx_seg     = c(1.98, 2.66, 0.82, 2.50),
  ly_seg     = c(0.83, 0.83, 1.00, 0.10),
  hjust      = c(0.50, 0.50, 0.00, 0.50),
  has_leader = c(TRUE, TRUE, FALSE, TRUE),
  stringsAsFactors = FALSE
)

pC <- build_irreg_panel(
  x_col         = "h_tree_mgl",
  panel_title   = "c   Nominal MGL vs. Grambank irregularity",
  x_lab         = expression("Nominal MGL " * italic(H)[tree] * " (bits)"),
  y_lab         = "Noun irreg. share",
  x_breaks      = c(0, 1, 2, 3, 4, 5),
  x_lim         = c(-0.08, 5.45),
  stat_rect     = c(2.15, 5.43, -0.37, -0.11),
  stat_x        = 5.38,
  stat_y        = -0.35,
  lab_spec      = lab_spec_c,
  ct_check_comp = "H_tree_N_vs_Track1_n_irreg_prop"
)

pD <- build_irreg_panel(
  x_col       = "h_tree_lstm",
  panel_title = "d   Nominal BiLSTM vs. Grambank irregularity",
  x_lab       = expression("Nominal BiLSTM " * italic(H)[tree] * " (bits)"),
  y_lab       = NULL,
  x_breaks    = c(0, 1, 2, 3),
  x_lim       = c(-0.08, 3.05),
  stat_rect   = c(0.45, 3.04, -0.37, -0.10),
  stat_x      = 2.98,
  stat_y      = -0.35,
  lab_spec    = lab_spec_d
)

fig9 <- (pA | pB) / (pC | pD)
save_track2_fig(fig9, fig_dir, "fig9_cross_track_grambank_validity", width = 6.5, height = 6.1, dpi = 300)
