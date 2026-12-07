# Figure 10: MGL vs. Neural BiLSTM Stage-2 Replication Without Duplication
# Outputs:
#   - analyses/paradigm/figures/fig10_mgl_vs_lstm_regressions.{png,pdf} (6.5 x 6.0 in @ 300 DPI)
# Standalone CSV reproduction (safe under OMP_NUM_THREADS=1 FORCE_CSV_FALLBACK=1).

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
fig_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1])))
} else {
  normalizePath("analyses/paradigm/figures", mustWork = FALSE)
}
root_dir <- normalizePath(file.path(fig_dir, "../../.."), mustWork = FALSE)
source(file.path(fig_dir, "_style.R"))

s2_dir <- file.path(root_dir, "analyses/paradigm/results/stage2")

# --- Load Tracked Stage-2, Maximal Anatomy & Entrenchment CSVs ---
s2_mgl_v  <- read.csv(file.path(s2_dir, "stage2_results_V.csv"), stringsAsFactors = FALSE)
s2_mgl_n  <- read.csv(file.path(s2_dir, "stage2_results_N.csv"), stringsAsFactors = FALSE)
s2_lstm_v <- read.csv(file.path(s2_dir, "stage2_neural_results_V.csv"), stringsAsFactors = FALSE)
s2_lstm_n <- read.csv(file.path(s2_dir, "stage2_neural_results_N.csv"), stringsAsFactors = FALSE)

anat_mgl  <- read.csv(file.path(s2_dir, "maximal_anatomy_summary.csv"), stringsAsFactors = FALSE)
anat_lstm <- read.csv(file.path(s2_dir, "maximal_neural_anatomy_summary.csv"), stringsAsFactors = FALSE)

ent_lang_mgl_v  <- read.csv(file.path(s2_dir, "language_entrenchment_slopes_V.csv"), stringsAsFactors = FALSE)
ent_lang_mgl_n  <- read.csv(file.path(s2_dir, "language_entrenchment_slopes_N.csv"), stringsAsFactors = FALSE)
ent_lang_lstm_v <- read.csv(file.path(s2_dir, "language_entrenchment_neural_slopes_V.csv"), stringsAsFactors = FALSE)
ent_lang_lstm_n <- read.csv(file.path(s2_dir, "language_entrenchment_neural_slopes_N.csv"), stringsAsFactors = FALSE)

ent_lstm_v <- read.csv(file.path(s2_dir, "entrenchment_neural_results_V.csv"), stringsAsFactors = FALSE)
ent_lstm_n <- read.csv(file.path(s2_dir, "entrenchment_neural_results_N.csv"), stringsAsFactors = FALSE)

# ==============================================================================
# Panel a: Paired MGL vs. BiLSTM f3 slope convergence across 17 shared specs
# ==============================================================================
merge_shared_f3 <- function(df_m, df_l, pos_lbl) {
  m_sub <- subset(df_m, measure == "f3_fixed" & outcome == "h_tree_bits" &
                    xmode != "none" & !is.na(b_mean))
  l_sub <- subset(df_l, measure == "f3_fixed" & outcome == "h_tree_neural_bits" &
                    xmode != "none" & !is.na(b_mean) &
                    !spec_group %in% c("neural_monotonic", "mgl_reference"))
  mg <- merge(
    m_sub[, c("spec_group", "min_n_ind", "xmode", "set", "n_lang", "b_mean")],
    l_sub[, c("spec_group", "min_n_ind", "xmode", "set", "n_lang", "b_mean")],
    by = c("spec_group", "min_n_ind", "xmode", "set"),
    suffixes = c("_mgl", "_lstm")
  )
  stopifnot(nrow(mg) == 17L)
  mg$pos <- pos_lbl
  mg
}

dfA_v <- merge_shared_f3(s2_mgl_v, s2_lstm_v, "Verbs")
dfA_n <- merge_shared_f3(s2_mgl_n, s2_lstm_n, "Nouns")
dfA   <- rbind(dfA_v, dfA_n)
dfA$pos <- factor(dfA$pos, levels = c("Verbs", "Nouns"))

r_a_v   <- cor(dfA_v$b_mean_mgl, dfA_v$b_mean_lstm)
mad_a_v <- mean(abs(dfA_v$b_mean_mgl - dfA_v$b_mean_lstm))
r_a_n   <- cor(dfA_n$b_mean_mgl, dfA_n$b_mean_lstm)
mad_a_n <- mean(abs(dfA_n$b_mean_mgl - dfA_n$b_mean_lstm))

# Non-overlapping callouts for Maximal and Mundlak (both POS)
a_call <- subset(dfA, spec_group %in% c("maximal", "mundlak_wb"))
a_call$tag <- ifelse(a_call$spec_group == "maximal", "Maximal", "Mundlak")
a_call$txt_col <- ifelse(a_call$pos == "Verbs", COL_VERB, COL_NOUN_TXT)

# Assign manual label anchors + short leader endpoints tailored to data coords
a_call$lx <- NA_real_
a_call$ly <- NA_real_
a_call$hj <- 0.0

idx_vm <- which(a_call$pos == "Verbs" & a_call$spec_group == "maximal")
idx_vw <- which(a_call$pos == "Verbs" & a_call$spec_group == "mundlak_wb")
idx_nm <- which(a_call$pos == "Nouns" & a_call$spec_group == "maximal")
idx_nw <- which(a_call$pos == "Nouns" & a_call$spec_group == "mundlak_wb")

a_call$lx[idx_vm] <- -0.245; a_call$ly[idx_vm] <- -0.055; a_call$hj[idx_vm] <- 0.0
a_call$lx[idx_vw] <- -0.115; a_call$ly[idx_vw] <- -0.320; a_call$hj[idx_vw] <- 0.0
a_call$lx[idx_nm] <-  0.030; a_call$ly[idx_nm] <-  0.230; a_call$hj[idx_nm] <- 0.0
a_call$lx[idx_nw] <-  0.138; a_call$ly[idx_nw] <-  0.045; a_call$hj[idx_nw] <- 0.0

pA <- ggplot(dfA, aes(x = b_mean_mgl, y = b_mean_lstm, colour = pos, shape = pos)) +
  annotate("rect", xmin = -0.15, xmax = 0.15, ymin = -Inf, ymax = Inf,
           fill = ROPE_FILL, alpha = 0.45) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -0.15, ymax = 0.15,
           fill = ROPE_FILL, alpha = 0.45) +
  geom_hline(yintercept = 0, colour = GREY_LT, linewidth = 0.35, linetype = "dotted") +
  geom_vline(xintercept = 0, colour = GREY_LT, linewidth = 0.35, linetype = "dotted") +
  geom_abline(intercept = 0, slope = 1, colour = INK_BODY, linewidth = 0.45, linetype = "dashed") +
  geom_point(size = 1.75, alpha = 0.90) +
  geom_segment(data = a_call,
               aes(x = b_mean_mgl, y = b_mean_lstm, xend = lx, yend = ly),
               colour = GREY_LT, linewidth = 0.30, inherit.aes = FALSE) +
  geom_text(data = a_call,
            aes(x = lx, y = ly, label = tag, hjust = hj),
            colour = a_call$txt_col, size = 7.0 / .pt, family = "Helvetica",
            inherit.aes = FALSE) +
  annotate("text", x = -0.250, y = 0.252, hjust = 0, vjust = 1,
           label = sprintf("17 shared specs\nV: r = %.2f, MAD = %.2f\nN: r = %.2f, MAD = %.2f",
                           r_a_v, mad_a_v, r_a_n, mad_a_n),
           size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.12, family = "Helvetica") +
  scale_colour_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), name = NULL) +
  scale_shape_manual(values = c("Verbs" = 16, "Nouns" = 17), name = NULL) +
  scale_x_continuous(breaks = c(-0.2, -0.1, 0.0, 0.1, 0.2),
                     labels = c("-0.2", "-0.1", "0", "+0.1", "+0.2")) +
  scale_y_continuous(breaks = c(-0.3, -0.2, -0.1, 0.0, 0.1, 0.2),
                     labels = c("-0.3", "-0.2", "-0.1", "0", "+0.1", "+0.2")) +
  coord_cartesian(xlim = c(-0.26, 0.23), ylim = c(-0.35, 0.265)) +
  labs(
    title = expression(bold("a   Paired ") * bolditalic(f)[bold("3")] * bold(" slope convergence (17 specs)")),
    x = expression("MGL " * italic(f)[3] * " slope (SD)"),
    y = expression("BiLSTM " * italic(f)[3] * " slope (SD)")
  ) +
  theme_track2() +
  theme(
    legend.position = c(0.80, 0.13),
    legend.background = element_rect(fill = "white", colour = NA),
    legend.key.height = unit(8.5, "pt"),
    legend.key.width  = unit(10, "pt"),
    legend.text = element_text(size = 7.0, colour = INK2)
  )

# ==============================================================================
# Panel b: BiLSTM-only f3_fixed specification curves (with MGL median line)
# ==============================================================================
h_mgl_outcomes <- c("h_tree_bits", "h_tree_480_bits", "h_tree_topfreq_bits", "h_tree_malouf_bits")
mgl_med_v <- median(subset(s2_mgl_v, measure == "f3_fixed" & outcome %in% h_mgl_outcomes &
                             xmode != "none" & !is.na(b_mean))$b_mean)
mgl_med_n <- median(subset(s2_mgl_n, measure == "f3_fixed" & outcome %in% h_mgl_outcomes &
                             xmode != "none" & !is.na(b_mean))$b_mean)

prep_sc_lstm <- function(df, pos_nm, col_hex) {
  sub <- subset(
    df,
    measure == "f3_fixed" &
      grepl("^h_tree", outcome) &
      xmode != "none" &
      !is.na(b_mean) &
      !spec_group %in% c("neural_monotonic", "mgl_reference")
  )
  q80 <- get_exact_q80(sub, "b")
  sub$lo80      <- q80$lo80
  sub$hi80      <- q80$hi80
  sub           <- sub[order(sub$b_mean), , drop = FALSE]
  sub$rank      <- seq_len(nrow(sub))
  sub$pos       <- pos_nm
  sub$col       <- col_hex
  sub$curve_lbl <- sprintf("%s: BiLSTM (%d)", pos_nm, nrow(sub))
  sub
}

sc_vl <- prep_sc_lstm(s2_lstm_v, "Verbs", COL_VERB)
sc_nl <- prep_sc_lstm(s2_lstm_n, "Nouns", COL_NOUN)
curve_levels <- c(sc_vl$curve_lbl[1], sc_nl$curve_lbl[1])
dfB <- rbind(sc_vl, sc_nl)
dfB$curve_lbl <- factor(dfB$curve_lbl, levels = curve_levels)

y_lim_b  <- range(c(dfB$b_q025, dfB$b_q975, -0.60, 0.58), na.rm = TRUE)
y_span_b <- diff(y_lim_b)
y_top_b  <- y_lim_b[2] + 0.30 * y_span_b
y_bot_b  <- y_lim_b[1] - 0.04 * y_span_b

mk_sc_lab_b <- function(sub) {
  n_tot    <- nrow(sub)
  n_zero   <- sum(sub$b_q025 <= 0 & sub$b_q975 >= 0)
  med_rope <- 100 * median(sub$b_p_rope_015, na.rm = TRUE)
  data.frame(
    curve_lbl = factor(sub$curve_lbl[1], levels = curve_levels),
    lab       = sprintf("%d/%d incl. 0\nMed. ROPE: %.0f%%", n_zero, n_tot, med_rope),
    stringsAsFactors = FALSE
  )
}
sc_labs_b <- rbind(mk_sc_lab_b(sc_vl), mk_sc_lab_b(sc_nl))

mgl_ref_b <- data.frame(
  curve_lbl = factor(curve_levels, levels = curve_levels),
  mgl_med   = c(mgl_med_v, mgl_med_n),
  stringsAsFactors = FALSE
)

pB <- ggplot(dfB, aes(x = rank, y = b_mean)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -0.15, ymax = 0.15,
           fill = ROPE_FILL, alpha = 0.78) +
  geom_hline(yintercept = 0, colour = INK_BODY, linewidth = 0.40, linetype = "dashed") +
  geom_hline(data = mgl_ref_b, aes(yintercept = mgl_med),
             colour = COL_REF, linewidth = 0.65, linetype = "dotted") +
  geom_segment(aes(xend = rank, y = b_q025, yend = b_q975, colour = col),
               linewidth = 0.38, alpha = 0.40, show.legend = FALSE) +
  geom_segment(aes(xend = rank, y = lo80, yend = hi80, colour = col),
               linewidth = 0.90, alpha = 0.92, show.legend = FALSE) +
  geom_point(aes(colour = col), shape = 23, fill = "white", stroke = 0.65, size = 1.25, show.legend = FALSE) +
  geom_text(data = sc_labs_b, aes(x = 1, y = y_top_b - 0.02 * y_span_b, label = lab),
            inherit.aes = FALSE, hjust = 0, vjust = 1,
            size = 7.0 / .pt, lineheight = 1.06, colour = INK_BODY, family = "Helvetica") +
  facet_wrap(~curve_lbl, nrow = 1, scales = "free_x") +
  scale_colour_identity(guide = "none") +
  scale_x_continuous(breaks = NULL, expand = expansion(add = 1.4)) +
  scale_y_continuous(breaks = c(-0.5, 0.0, 0.5), labels = c("-0.5", "0", "+0.5")) +
  coord_cartesian(ylim = c(y_bot_b, y_top_b)) +
  labs(
    title = expression(bold("b   BiLSTM ") * bolditalic(f)[bold("3")] * bold(" specification curves")),
    subtitle = sprintf("Dotted line: MGL med. (%.2f V, +%.2f N); \u00b10.15 ROPE", mgl_med_v, mgl_med_n),
    x = "Specs sorted by mean (80%/95% CI)",
    y = "Slope per SD"
  ) +
  theme_track2() +
  theme(
    strip.text = element_text(colour = INK_BODY, face = "bold", size = 7.3),
    panel.grid.major.x = element_blank(),
    panel.spacing.x = unit(8, "pt")
  )

# ==============================================================================
# Panel c: BiLSTM maximal fixed effects with MGL reference ticks
# ==============================================================================
term_order_c <- c(
  "b_x",
  "b_z_log_C_distinct",
  "b_z_area",
  "b_z_pop",
  "b_z_log_navail"
)
term_labels_c <- c(
  "b_x"                = expression("Cross-family " * italic(f)[3]),
  "b_z_log_C_distinct" = expression("Paradigm size (log " * group("|", italic(C), "|") * ")"),
  "b_z_area"           = "Geographic area (log)",
  "b_z_pop"            = "Speaker pop. (log)",
  "b_z_log_navail"     = expression("Avail. lexicon (log " * italic(N) * ")")
)

sub_mgl_c  <- subset(anat_mgl,  section == "fixed_slope" & term %in% term_order_c)
sub_lstm_c <- subset(anat_lstm, section == "fixed_slope" & term %in% term_order_c)
stopifnot(nrow(sub_mgl_c) == 10L, nrow(sub_lstm_c) == 10L)

dfC <- merge(
  sub_lstm_c[, c("pos", "n_lang", "term", "mean", "q025", "q10", "q90", "q975")],
  sub_mgl_c[,  c("pos", "term", "mean")],
  by = c("pos", "term"),
  suffixes = c("", "_mgl")
)
stopifnot(nrow(dfC) == 10L)

lbl_pos_v <- sprintf("Verbs (n = %d)", unique(dfC$n_lang[dfC$pos == "Verbs"]))
lbl_pos_n <- sprintf("Nouns (n = %d)", unique(dfC$n_lang[dfC$pos == "Nouns"]))

dfC$col       <- ifelse(dfC$pos == "Verbs", COL_VERB, COL_NOUN)
dfC$y_base    <- length(term_order_c) - match(dfC$term, term_order_c) + 1
dfC$pos_facet <- factor(ifelse(dfC$pos == "Verbs", lbl_pos_v, lbl_pos_n),
                        levels = c(lbl_pos_v, lbl_pos_n))

xlim_c_rng <- range(c(dfC$q025, dfC$q975, dfC$mean_mgl, -0.66, 0.52), na.rm = TRUE)
xlim_c_pad <- 0.05 * diff(xlim_c_rng)
xlim_c     <- c(xlim_c_rng[1] - xlim_c_pad, xlim_c_rng[2] + xlim_c_pad)

y_breaks_c <- seq_along(term_order_c)
y_labels_c <- unname(term_labels_c[rev(term_order_c)])

pC <- ggplot(dfC, aes(x = mean, y = y_base)) +
  annotate("rect", xmin = -0.15, xmax = 0.15, ymin = -Inf, ymax = Inf,
           fill = ROPE_FILL, alpha = 0.78) +
  geom_vline(xintercept = 0, colour = INK_BODY, linewidth = 0.40, linetype = "dashed") +
  geom_segment(aes(x = q025, xend = q975, y = y_base, yend = y_base, colour = col),
               linewidth = 0.45, alpha = 0.55, show.legend = FALSE) +
  geom_segment(aes(x = q10, xend = q90, y = y_base, yend = y_base, colour = col),
               linewidth = 1.30, alpha = 1.0, show.legend = FALSE) +
  geom_point(aes(colour = col), shape = 23, fill = "white", stroke = 0.70, size = 1.75, show.legend = FALSE) +
  geom_segment(aes(x = mean_mgl, xend = mean_mgl, y = y_base - 0.22, yend = y_base + 0.22),
               colour = COL_REF, linewidth = 0.85, show.legend = FALSE) +
  facet_wrap(~pos_facet, nrow = 1) +
  scale_colour_identity(guide = "none") +
  scale_x_continuous(breaks = c(-0.5, 0.0, 0.5), labels = c("-0.5", "0", "+0.5")) +
  scale_y_continuous(breaks = y_breaks_c, labels = y_labels_c, expand = expansion(add = 0.55)) +
  coord_cartesian(xlim = xlim_c) +
  labs(
    title = "c   BiLSTM maximal fixed effects",
    subtitle = "BiLSTM 80%/95% CIs (diamonds); ticks (|): MGL mean",
    x = "Standardized slope (SD)",
    y = NULL
  ) +
  theme_track2() +
  theme(
    axis.text.y = element_text(colour = INK_BODY, size = 7.1),
    panel.grid.major.y = element_line(colour = GRID_MIN, linewidth = 0.25),
    panel.spacing.x = unit(10, "pt")
  )

# ==============================================================================
# Panel d: Per-language frequency-entrenchment concordance & BiLSTM b_int null
# ==============================================================================
merge_ent_lang <- function(df_m, df_l, pos_lbl) {
  m <- merge(
    df_m[, c("glottocode", "family", "slope_freq_mean")],
    df_l[, c("glottocode", "slope_freq_mean")],
    by = "glottocode",
    suffixes = c("_mgl", "_lstm")
  )
  m$pos <- pos_lbl
  m
}

ent_v_lang <- merge_ent_lang(ent_lang_mgl_v, ent_lang_lstm_v, "Verbs")
ent_n_lang <- merge_ent_lang(ent_lang_mgl_n, ent_lang_lstm_n, "Nouns")
stopifnot(nrow(ent_v_lang) == 42L, nrow(ent_n_lang) == 44L)

dfD <- rbind(ent_v_lang, ent_n_lang)
dfD$pos <- factor(dfD$pos, levels = c("Verbs", "Nouns"))

r_d_v <- cor(ent_v_lang$slope_freq_mean_mgl, ent_v_lang$slope_freq_mean_lstm)
r_d_n <- cor(ent_n_lang$slope_freq_mean_mgl, ent_n_lang$slope_freq_mean_lstm)

ev_lstm <- subset(ent_lstm_v, sample == "all_lemmas" & min_n_ind == 3L & measure == "f3_fixed")
en_lstm <- subset(ent_lstm_n, sample == "all_lemmas" & min_n_ind == 3L & measure == "f3_fixed")
stopifnot(nrow(ev_lstm) == 1L, nrow(en_lstm) == 1L)
stopifnot(abs(ev_lstm$b_int_p_rope_015 - 1.0) < 1e-9,
          abs(en_lstm$b_int_p_rope_015 - 1.0) < 1e-9)

moks_v <- subset(dfD, pos == "Verbs" & glottocode == "moks1248")

r_note <- sprintf("V (n = %d): r = %.2f\nN (n = %d): r = %.2f", nrow(ent_v_lang), r_d_v, nrow(ent_n_lang), r_d_n)
rope_note <- sprintf(
  "BiLSTM interaction:\n100%% in \u00b10.15 ROPE\nV BF01 = %.1f, N BF01 = %.1f",
  ev_lstm$b_int_bf01_norm, en_lstm$b_int_bf01_norm
)

pD <- ggplot(dfD, aes(x = slope_freq_mean_mgl, y = slope_freq_mean_lstm, colour = pos, shape = pos)) +
  geom_hline(yintercept = 0, colour = GREY_LT, linewidth = 0.35, linetype = "dotted") +
  geom_vline(xintercept = 0, colour = GREY_LT, linewidth = 0.35, linetype = "dotted") +
  geom_abline(intercept = 0, slope = 1, colour = INK_BODY, linewidth = 0.45, linetype = "dashed") +
  geom_point(size = 1.65, alpha = 0.85, show.legend = FALSE) +
  geom_text(data = moks_v,
            aes(x = slope_freq_mean_mgl - 0.01, y = slope_freq_mean_lstm + 0.022, label = "Moksha V"),
            hjust = 1, vjust = 0, colour = COL_VERB, size = 7.0 / .pt, family = "Helvetica",
            inherit.aes = FALSE) +
  annotate("text", x = 0.72, y = 0.348, hjust = 1, vjust = 1,
           label = r_note, size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.12, family = "Helvetica") +
  annotate("text", x = 0.72, y = 0.012, hjust = 1, vjust = 0,
           label = rope_note, size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.10, family = "Helvetica") +
  scale_colour_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), guide = "none") +
  scale_shape_manual(values = c("Verbs" = 16, "Nouns" = 17), guide = "none") +
  scale_x_continuous(breaks = c(0.0, 0.2, 0.4, 0.6), labels = c("0", "0.2", "0.4", "0.6")) +
  scale_y_continuous(breaks = c(0.0, 0.1, 0.2, 0.3), labels = c("0", "0.1", "0.2", "0.3")) +
  coord_cartesian(xlim = c(-0.11, 0.73), ylim = c(-0.09, 0.355)) +
  labs(
    title = "d   Entrenchment slope concordance",
    subtitle = expression("MGL vs. BiLSTM frequency slopes (" * italic(b)[freq] * ")"),
    x = expression("MGL language " * italic(b)[freq] * " (SD)"),
    y = expression("BiLSTM language " * italic(b)[freq] * " (SD)")
  ) +
  theme_track2()

# ==============================================================================
# Combine 4 panels in 2x2 grid & save
# ==============================================================================
top_row <- (pA | pB) + plot_layout(widths = c(0.96, 1.04))
bot_row <- (pC | pD) + plot_layout(widths = c(1.06, 0.94))

fig10 <- wrap_elements(full = top_row) / wrap_elements(full = bot_row) +
  plot_layout(heights = c(1.02, 0.98))

save_track2_fig(fig10, fig_dir, "fig10_mgl_vs_lstm_regressions", width = 6.5, height = 6.0, dpi = 300)
