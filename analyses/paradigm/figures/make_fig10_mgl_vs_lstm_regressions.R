# Figure 10: MGL vs. Neural BiLSTM Stage-2 Admixture, Paradigm Economy & Entrenchment Replication
# Outputs:
#   - analyses/paradigm/figures/fig10_mgl_vs_lstm_regressions.{png,pdf} (6.5 x 7.8 in @ 300 DPI)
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

# --- Load Tracked Stage-2 & Entrenchment CSVs ---
s2_mgl_v  <- read.csv(file.path(s2_dir, "stage2_results_V.csv"), stringsAsFactors = FALSE)
s2_mgl_n  <- read.csv(file.path(s2_dir, "stage2_results_N.csv"), stringsAsFactors = FALSE)
s2_lstm_v <- read.csv(file.path(s2_dir, "stage2_neural_results_V.csv"), stringsAsFactors = FALSE)
s2_lstm_n <- read.csv(file.path(s2_dir, "stage2_neural_results_N.csv"), stringsAsFactors = FALSE)

anat_mgl  <- read.csv(file.path(s2_dir, "maximal_anatomy_summary.csv"), stringsAsFactors = FALSE)
anat_lstm <- read.csv(file.path(s2_dir, "maximal_neural_anatomy_summary.csv"), stringsAsFactors = FALSE)

ent_mgl_v  <- read.csv(file.path(s2_dir, "entrenchment_results_V.csv"), stringsAsFactors = FALSE)
ent_mgl_n  <- read.csv(file.path(s2_dir, "entrenchment_results_N.csv"), stringsAsFactors = FALSE)
ent_lstm_v <- read.csv(file.path(s2_dir, "entrenchment_neural_results_V.csv"), stringsAsFactors = FALSE)
ent_lstm_n <- read.csv(file.path(s2_dir, "entrenchment_neural_results_N.csv"), stringsAsFactors = FALSE)

LEARNER_LEVELS <- c("Vowel-tier MGL", "Neural BiLSTM")
OFFSET_MGL     <-  0.16
OFFSET_LSTM    <- -0.16

# ==============================================================================
# Panel a: Cross-family f3 slopes across 14 shared Stage-2 specifications
# ==============================================================================
spec_defs <- list(
  list(lbl = "Maximal (Phylo + GP)",    sg = "maximal",         min_n = 3L),
  list(lbl = "LOO: no spatial GP",      sg = "loo_no_space",    min_n = 3L),
  list(lbl = "LOO: no paradigm size",   sg = "loo_no_cdist",    min_n = 3L),
  list(lbl = "LOO: no demography",      sg = "loo_no_demog",    min_n = 3L),
  list(lbl = "LOO: no lexicon prov.",   sg = "loo_no_lexprov",  min_n = 3L),
  list(lbl = "Within-family (Mundlak)", sg = "mundlak_wb",      min_n = 3L),
  list(lbl = "Full sample",             sg = "full_sample_PS",  min_n = 3L),
  list(lbl = "Cutoff n >= 5",           sg = "cutoff_n5",       min_n = 5L),
  list(lbl = "Strict links",            sg = "strict_links",    min_n = 3L),
  list(lbl = "Bouckaert stem",          sg = "bouckaert_stem",  min_n = 3L),
  list(lbl = "Bouckaert crown",         sg = "bouckaert_crown", min_n = 3L),
  list(lbl = "Drop Inner Asia",         sg = "no_inner_asia",   min_n = 3L),
  list(lbl = "20-draw Berkson",         sg = "berkson_20draw",  min_n = 3L),
  list(lbl = "Classical ME",            sg = "me_baseline",     min_n = 3L)
)

v_max_mgl  <- subset(s2_mgl_v,  spec_group == "maximal" & measure == "f3_fixed" & min_n_ind == 3L)
n_max_mgl  <- subset(s2_mgl_n,  spec_group == "maximal" & measure == "f3_fixed" & min_n_ind == 3L)
v_max_lstm <- subset(s2_lstm_v, spec_group == "maximal" & measure == "f3_fixed" & min_n_ind == 3L)
n_max_lstm <- subset(s2_lstm_n, spec_group == "maximal" & measure == "f3_fixed" & min_n_ind == 3L)
stopifnot(nrow(v_max_mgl) == 1L, nrow(n_max_mgl) == 1L,
          nrow(v_max_lstm) == 1L, nrow(n_max_lstm) == 1L)

lbl_pos_v <- sprintf("Verbs (n = %d)", v_max_mgl$n_lang)
lbl_pos_n <- sprintf("Nouns (n = %d)", n_max_mgl$n_lang)

a_sources <- list(
  list(df = s2_mgl_v,  pos = "Verbs", pos_lbl = lbl_pos_v, learner = "Vowel-tier MGL", col = COL_VERB, off = OFFSET_MGL),
  list(df = s2_lstm_v, pos = "Verbs", pos_lbl = lbl_pos_v, learner = "Neural BiLSTM",  col = COL_VERB, off = OFFSET_LSTM),
  list(df = s2_mgl_n,  pos = "Nouns", pos_lbl = lbl_pos_n, learner = "Vowel-tier MGL", col = COL_NOUN, off = OFFSET_MGL),
  list(df = s2_lstm_n, pos = "Nouns", pos_lbl = lbl_pos_n, learner = "Neural BiLSTM",  col = COL_NOUN, off = OFFSET_LSTM)
)

n_specs <- length(spec_defs)
a_rows <- list()
for (src in a_sources) {
  for (i in seq_len(n_specs)) {
    sp <- spec_defs[[i]]
    r <- subset(src$df, spec_group == sp$sg & measure == "f3_fixed" & min_n_ind == sp$min_n)
    stopifnot(nrow(r) == 1L)
    q80 <- get_exact_q80(r, "b")
    y_base <- n_specs - i + 1
    a_rows[[length(a_rows) + 1L]] <- data.frame(
      spec_lbl  = sp$lbl,
      y_base    = y_base,
      y_pos     = y_base + src$off,
      pos       = src$pos,
      pos_facet = src$pos_lbl,
      learner   = src$learner,
      col       = src$col,
      fill_col  = ifelse(src$learner == "Vowel-tier MGL", src$col, "white"),
      mean      = r$b_mean,
      lo95      = r$b_q025,
      hi95      = r$b_q975,
      lo80      = q80$lo80,
      hi80      = q80$hi80,
      stringsAsFactors = FALSE
    )
  }
}
dfA <- do.call(rbind, a_rows)
dfA$pos_facet <- factor(dfA$pos_facet, levels = c(lbl_pos_v, lbl_pos_n))
dfA$learner   <- factor(dfA$learner, levels = LEARNER_LEVELS)

y_breaks_a <- seq_len(n_specs)
y_labels_a <- rev(vapply(spec_defs, `[[`, character(1), "lbl"))

xlim_a_rng <- range(c(dfA$lo95, dfA$hi95, -0.64, 0.56), na.rm = TRUE)
xlim_a_pad <- 0.045 * diff(xlim_a_rng)
xlim_a     <- c(xlim_a_rng[1] - xlim_a_pad, xlim_a_rng[2] + xlim_a_pad)

pA <- ggplot(dfA, aes(x = mean, y = y_pos)) +
  annotate("rect", xmin = -0.15, xmax = 0.15, ymin = -Inf, ymax = Inf,
           fill = ROPE_FILL, alpha = 0.78) +
  geom_hline(yintercept = n_specs - 6 + 0.5, colour = GRID_WARM, linewidth = 0.42) +
  geom_vline(xintercept = 0, colour = INK_BODY, linewidth = 0.40, linetype = "dashed") +
  geom_segment(aes(x = lo95, xend = hi95, y = y_pos, yend = y_pos, colour = col),
               linewidth = 0.42, alpha = 0.55, show.legend = FALSE) +
  geom_segment(aes(x = lo80, xend = hi80, y = y_pos, yend = y_pos, colour = col),
               linewidth = 1.20, alpha = 1.0, show.legend = FALSE) +
  geom_point(aes(shape = learner, fill = fill_col, colour = col, stroke = ifelse(learner == "Neural BiLSTM", 0.70, 0.50)),
             size = 1.70) +
  facet_wrap(~pos_facet, nrow = 1) +
  scale_colour_identity(guide = "none") +
  scale_fill_identity(guide = "none") +
  scale_shape_manual(
    values = c("Vowel-tier MGL" = 21, "Neural BiLSTM" = 23),
    name = NULL
  ) +
  guides(shape = guide_legend(
    override.aes = list(
      fill   = c(INK_BODY, "white"),
      colour = c(INK_BODY, INK_BODY),
      stroke = c(0.50, 0.70),
      size   = 2.15
    )
  )) +
  scale_x_continuous(breaks = c(-0.6, -0.3, 0.0, 0.3, 0.6)) +
  scale_y_continuous(breaks = y_breaks_a, labels = y_labels_a, expand = expansion(add = 0.55)) +
  coord_cartesian(xlim = xlim_a) +
  labs(
    title = expression(bold("a   Cross-family ") * bolditalic(f)[bold("3")] * bold(" slopes across 14 shared Stage-2 specifications")),
    subtitle = sprintf(
      "Maximal (Phylo + GP): Verbs MGL BF01 = %.2f (%.0f%% ROPE) vs. BiLSTM BF01 = %.2f (%.0f%% ROPE)\nNouns MGL BF01 = %.2f (%.0f%% ROPE) vs. BiLSTM BF01 = %.2f (%.0f%% ROPE)",
      v_max_mgl$b_bf01_norm,  100 * v_max_mgl$b_p_rope_015,
      v_max_lstm$b_bf01_norm, 100 * v_max_lstm$b_p_rope_015,
      n_max_mgl$b_bf01_norm,  100 * n_max_mgl$b_p_rope_015,
      n_max_lstm$b_bf01_norm, 100 * n_max_lstm$b_p_rope_015
    ),
    x = expression("Slope per SD of cross-family " * italic(f)[3] * " (80% & 95% CrI; shaded: \u00b10.15 SD ROPE)"),
    y = NULL
  ) +
  theme_track2() +
  theme(
    axis.text.y = element_text(colour = INK_BODY, size = 7.2),
    panel.grid.major.y = element_line(colour = GRID_MIN, linewidth = 0.25),
    panel.spacing.x = unit(10, "pt"),
    legend.position = "top",
    legend.justification = "left",
    legend.direction = "horizontal",
    legend.key.width = unit(12, "pt"),
    legend.key.height = unit(8, "pt"),
    legend.text = element_text(size = 7.3, colour = INK_BODY),
    legend.margin = margin(t = 0, b = -3)
  )

# ==============================================================================
# Panel b: Full H_tree specification curves — MGL vs. BiLSTM (Verbs | Nouns)
# ==============================================================================
prep_sc_learner <- function(df, pos_nm, learner_nm, col_hex) {
  sub <- subset(
    df,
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
  sub$learner   <- learner_nm
  sub$col       <- col_hex
  sub$fill_col  <- ifelse(learner_nm == "Vowel-tier MGL", col_hex, "white")
  sub$curve_lbl <- sprintf("%s: %s (%d)", pos_nm, ifelse(learner_nm == "Vowel-tier MGL", "MGL", "BiLSTM"), nrow(sub))
  sub
}

sc_vm <- prep_sc_learner(s2_mgl_v,  "Verbs", "Vowel-tier MGL", COL_VERB)
sc_vl <- prep_sc_learner(s2_lstm_v, "Verbs", "Neural BiLSTM",  COL_VERB)
sc_nm <- prep_sc_learner(s2_mgl_n,  "Nouns", "Vowel-tier MGL", COL_NOUN)
sc_nl <- prep_sc_learner(s2_lstm_n, "Nouns", "Neural BiLSTM",  COL_NOUN)

curve_levels <- c(sc_vm$curve_lbl[1], sc_vl$curve_lbl[1], sc_nm$curve_lbl[1], sc_nl$curve_lbl[1])
dfB <- rbind(sc_vm, sc_vl, sc_nm, sc_nl)
dfB$curve_lbl <- factor(dfB$curve_lbl, levels = curve_levels)
dfB$learner   <- factor(dfB$learner, levels = LEARNER_LEVELS)

y_lim_b <- range(c(dfB$b_q025, dfB$b_q975, -0.60, 0.65), na.rm = TRUE)
y_span_b <- diff(y_lim_b)
y_top_b  <- y_lim_b[2] + 0.34 * y_span_b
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
sc_labs_b <- rbind(mk_sc_lab_b(sc_vm), mk_sc_lab_b(sc_vl), mk_sc_lab_b(sc_nm), mk_sc_lab_b(sc_nl))

pB <- ggplot(dfB, aes(x = rank, y = b_mean)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -0.15, ymax = 0.15,
           fill = ROPE_FILL, alpha = 0.78) +
  geom_hline(yintercept = 0, colour = INK_BODY, linewidth = 0.40, linetype = "dashed") +
  geom_segment(aes(xend = rank, y = b_q025, yend = b_q975, colour = col),
               linewidth = 0.36, alpha = 0.38, show.legend = FALSE) +
  geom_segment(aes(xend = rank, y = lo80, yend = hi80, colour = col),
               linewidth = 0.85, alpha = 0.90, show.legend = FALSE) +
  geom_point(aes(shape = learner, fill = fill_col, colour = col,
                 stroke = ifelse(learner == "Neural BiLSTM", 0.65, 0.45)),
             size = 1.05, show.legend = FALSE) +
  geom_text(data = sc_labs_b, aes(x = 1, y = y_top_b - 0.02 * y_span_b, label = lab),
            inherit.aes = FALSE, hjust = 0, vjust = 1,
            size = 7.0 / .pt, lineheight = 1.06, colour = INK_BODY, family = "Helvetica") +
  facet_wrap(~curve_lbl, nrow = 1, scales = "free_x") +
  scale_colour_identity(guide = "none") +
  scale_fill_identity(guide = "none") +
  scale_shape_manual(values = c("Vowel-tier MGL" = 21, "Neural BiLSTM" = 23), guide = "none") +
  scale_x_continuous(breaks = NULL, expand = expansion(add = 1.6)) +
  scale_y_continuous(breaks = c(-0.5, 0.0, 0.5)) +
  coord_cartesian(ylim = c(y_bot_b, y_top_b)) +
  labs(
    title = expression(bold("b   Full specification curves across all fitted ") * bolditalic(H)[bold("tree")] * bold(" models")),
    x = "Specifications sorted by posterior mean (thick: 80% CrI; thin: 95% CrI)",
    y = "Slope per SD"
  ) +
  theme_track2() +
  theme(
    strip.text = element_text(colour = INK_BODY, face = "bold", size = 7.4),
    panel.grid.major.x = element_blank(),
    panel.spacing.x = unit(8, "pt")
  )

# ==============================================================================
# Panel c: Maximal model fixed effects & paradigm economy (MGL vs. BiLSTM)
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
  "b_z_log_C_distinct" = expression("Paradigm size (log |" * italic(C) * "|)"),
  "b_z_area"           = "Geographic area (log)",
  "b_z_pop"            = "Speaker pop. (log)",
  "b_z_log_navail"     = expression("Avail. lexicon (log " * italic(N) * ")")
)

prep_anat <- function(df, learner_nm, off_val) {
  sub <- subset(df, section == "fixed_slope" & term %in% term_order_c)
  stopifnot(nrow(sub) == 10L)
  sub$learner   <- learner_nm
  sub$col       <- ifelse(sub$pos == "Verbs", COL_VERB, COL_NOUN)
  sub$fill_col  <- ifelse(learner_nm == "Vowel-tier MGL", sub$col, "white")
  sub$y_base    <- length(term_order_c) - match(sub$term, term_order_c) + 1
  sub$y_pos     <- sub$y_base + off_val
  sub$pos_facet <- ifelse(sub$pos == "Verbs", lbl_pos_v, lbl_pos_n)
  sub
}

dfC <- rbind(
  prep_anat(anat_mgl,  "Vowel-tier MGL", OFFSET_MGL),
  prep_anat(anat_lstm, "Neural BiLSTM",  OFFSET_LSTM)
)
dfC$pos_facet <- factor(dfC$pos_facet, levels = c(lbl_pos_v, lbl_pos_n))
dfC$learner   <- factor(dfC$learner, levels = LEARNER_LEVELS)

v_cd_mgl  <- subset(dfC, pos == "Verbs" & learner == "Vowel-tier MGL" & term == "b_z_log_C_distinct")$mean
v_cd_lstm <- subset(dfC, pos == "Verbs" & learner == "Neural BiLSTM"  & term == "b_z_log_C_distinct")$mean

xlim_c_rng <- range(c(dfC$q025, dfC$q975, -0.66, 0.52), na.rm = TRUE)
xlim_c_pad <- 0.05 * diff(xlim_c_rng)
xlim_c     <- c(xlim_c_rng[1] - xlim_c_pad, xlim_c_rng[2] + xlim_c_pad)

y_breaks_c <- seq_along(term_order_c)
y_labels_c <- unname(term_labels_c[rev(term_order_c)])

pC <- ggplot(dfC, aes(x = mean, y = y_pos)) +
  annotate("rect", xmin = -0.15, xmax = 0.15, ymin = -Inf, ymax = Inf,
           fill = ROPE_FILL, alpha = 0.78) +
  geom_vline(xintercept = 0, colour = INK_BODY, linewidth = 0.40, linetype = "dashed") +
  geom_segment(aes(x = q025, xend = q975, y = y_pos, yend = y_pos, colour = col),
               linewidth = 0.42, alpha = 0.55, show.legend = FALSE) +
  geom_segment(aes(x = q10, xend = q90, y = y_pos, yend = y_pos, colour = col),
               linewidth = 1.20, alpha = 1.0, show.legend = FALSE) +
  geom_point(aes(shape = learner, fill = fill_col, colour = col,
                 stroke = ifelse(learner == "Neural BiLSTM", 0.70, 0.50)),
             size = 1.65, show.legend = FALSE) +
  facet_wrap(~pos_facet, nrow = 1) +
  scale_colour_identity(guide = "none") +
  scale_fill_identity(guide = "none") +
  scale_shape_manual(values = c("Vowel-tier MGL" = 21, "Neural BiLSTM" = 23), guide = "none") +
  scale_x_continuous(breaks = c(-0.5, 0.0, 0.5), labels = c("-0.5", "0", "0.5")) +
  scale_y_continuous(breaks = y_breaks_c, labels = y_labels_c, expand = expansion(add = 0.55)) +
  coord_cartesian(xlim = xlim_c) +
  labs(
    title = "c   Maximal fixed effects & economy",
    subtitle = bquote("Verbs log |" * italic(C) * "|: " * .(sprintf("%.2f (MGL) vs. %.2f (BiLSTM)", v_cd_mgl, v_cd_lstm))),
    x = "Standardized slope (SD)",
    y = NULL
  ) +
  theme_track2() +
  theme(
    axis.text.y = element_text(colour = INK_BODY, size = 7.1),
    panel.grid.major.y = element_line(colour = GRID_MIN, linewidth = 0.25),
    panel.spacing.x = unit(11, "pt")
  )

# ==============================================================================
# Panel d: Lexical frequency entrenchment (b_freq) & f3 x Freq (b_int)
# ==============================================================================
get_ent_row <- function(df) {
  r <- subset(df, sample == "all_lemmas" & min_n_ind == 3L & measure == "f3_fixed")
  stopifnot(nrow(r) == 1L)
  r
}

ev_mgl  <- get_ent_row(ent_mgl_v)
en_mgl  <- get_ent_row(ent_mgl_n)
ev_lstm <- get_ent_row(ent_lstm_v)
en_lstm <- get_ent_row(ent_lstm_n)

stopifnot(
  ev_mgl$n_lang == ev_lstm$n_lang,
  en_mgl$n_lang == en_lstm$n_lang,
  ev_mgl$n_lemmas == ev_lstm$n_lemmas,
  en_mgl$n_lemmas == en_lstm$n_lemmas,
  all(abs(c(ev_mgl$b_int_p_rope_015, ev_lstm$b_int_p_rope_015,
            en_mgl$b_int_p_rope_015, en_lstm$b_int_p_rope_015) - 1.0) < 1e-9)
)

tot_lemmas <- format(ev_mgl$n_lemmas + en_mgl$n_lemmas, big.mark = ",", trim = TRUE)
lbl_ent_v  <- sprintf("Verbs (%d langs)", ev_mgl$n_lang)
lbl_ent_n  <- sprintf("Nouns (%d langs)", en_mgl$n_lang)

mk_ent_rows <- function(r, pos_nm, pos_lbl, learner_nm, col_hex, off_val) {
  rbind(
    data.frame(
      param = "Freq. slope (b_freq)", y_base = 2, y_pos = 2 + off_val,
      pos = pos_nm, pos_facet = pos_lbl, learner = learner_nm,
      col = col_hex, fill_col = ifelse(learner_nm == "Vowel-tier MGL", col_hex, "white"),
      mean = r$b_freq_mean, lo95 = r$b_freq_q025, hi95 = r$b_freq_q975,
      lo80 = r$b_freq_q10,  hi80 = r$b_freq_q90,
      bf01 = NA_real_, p_rope = r$b_freq_p_rope_015,
      stringsAsFactors = FALSE
    ),
    data.frame(
      param = "f3 x Freq (b_int)", y_base = 1, y_pos = 1 + off_val,
      pos = pos_nm, pos_facet = pos_lbl, learner = learner_nm,
      col = col_hex, fill_col = ifelse(learner_nm == "Vowel-tier MGL", col_hex, "white"),
      mean = r$b_int_mean, lo95 = r$b_int_q025, hi95 = r$b_int_q975,
      lo80 = r$b_int_q10,  hi80 = r$b_int_q90,
      bf01 = r$b_int_bf01_norm, p_rope = r$b_int_p_rope_015,
      stringsAsFactors = FALSE
    )
  )
}

dfD <- rbind(
  mk_ent_rows(ev_mgl,  "Verbs", lbl_ent_v, "Vowel-tier MGL", COL_VERB, OFFSET_MGL),
  mk_ent_rows(ev_lstm, "Verbs", lbl_ent_v, "Neural BiLSTM",  COL_VERB, OFFSET_LSTM),
  mk_ent_rows(en_mgl,  "Nouns", lbl_ent_n, "Vowel-tier MGL", COL_NOUN, OFFSET_MGL),
  mk_ent_rows(en_lstm, "Nouns", lbl_ent_n, "Neural BiLSTM",  COL_NOUN, OFFSET_LSTM)
)
dfD$pos_facet <- factor(dfD$pos_facet, levels = c(lbl_ent_v, lbl_ent_n))
dfD$learner   <- factor(dfD$learner, levels = LEARNER_LEVELS)

bf_ann_x <- max(dfD$hi95[dfD$param == "f3 x Freq (b_int)"], na.rm = TRUE) + 0.016
bf_ann <- data.frame(
  pos_facet = factor(c(lbl_ent_v, lbl_ent_n), levels = c(lbl_ent_v, lbl_ent_n)),
  x         = c(bf_ann_x, bf_ann_x),
  y         = c(1.0, 1.0),
  lab       = c(
    sprintf("BF01: %.1f (MGL)\n%.1f (BiLSTM)", ev_mgl$b_int_bf01_norm, ev_lstm$b_int_bf01_norm),
    sprintf("BF01: %.1f (MGL)\n%.1f (BiLSTM)", en_mgl$b_int_bf01_norm, en_lstm$b_int_bf01_norm)
  ),
  stringsAsFactors = FALSE
)

xlim_d_rng <- range(c(dfD$lo95, dfD$hi95, -0.155, 0.275), na.rm = TRUE)
xlim_d     <- c(xlim_d_rng[1] - 0.012, xlim_d_rng[2] + 0.015)

y_labels_d <- c(
  expression(italic(f)[3] * " \u00d7 Freq (" * italic(b)[int] * ")"),
  expression("Freq. (" * italic(b)[freq] * ")")
)

pD <- ggplot(dfD, aes(x = mean, y = y_pos)) +
  annotate("rect", xmin = -0.15, xmax = 0.15, ymin = -Inf, ymax = Inf,
           fill = ROPE_FILL, alpha = 0.78) +
  geom_vline(xintercept = 0, colour = INK_BODY, linewidth = 0.40, linetype = "dashed") +
  geom_segment(aes(x = lo95, xend = hi95, y = y_pos, yend = y_pos, colour = col),
               linewidth = 0.45, alpha = 0.55, show.legend = FALSE) +
  geom_segment(aes(x = lo80, xend = hi80, y = y_pos, yend = y_pos, colour = col),
               linewidth = 1.25, alpha = 1.0, show.legend = FALSE) +
  geom_point(aes(shape = learner, fill = fill_col, colour = col,
                 stroke = ifelse(learner == "Neural BiLSTM", 0.70, 0.50)),
             size = 1.65, show.legend = FALSE) +
  geom_text(data = bf_ann, aes(x = x, y = y, label = lab),
            inherit.aes = FALSE, hjust = 0, vjust = 0.5,
            size = 7.0 / .pt, lineheight = 1.05, colour = INK_BODY, family = "Helvetica") +
  facet_wrap(~pos_facet, ncol = 1) +
  scale_colour_identity(guide = "none") +
  scale_fill_identity(guide = "none") +
  scale_shape_manual(values = c("Vowel-tier MGL" = 21, "Neural BiLSTM" = 23), guide = "none") +
  scale_x_continuous(breaks = c(-0.15, 0.0, 0.15), labels = c("-0.15", "0", "0.15")) +
  scale_y_continuous(breaks = c(1, 2), labels = y_labels_d, expand = expansion(add = 0.55)) +
  coord_cartesian(xlim = xlim_d) +
  labs(
    title = sprintf("d   Entrenchment (%s lemmas)", tot_lemmas),
    subtitle = expression("All " * italic(b)[int] * " 100% inside \u00b10.15 ROPE"),
    x = "Standardized slope (SD)",
    y = NULL
  ) +
  theme_track2() +
  theme(
    axis.text.y = element_text(colour = INK_BODY, size = 7.1),
    strip.text = element_text(colour = INK_BODY, face = "bold", size = 7.3),
    panel.grid.major.y = element_line(colour = GRID_MIN, linewidth = 0.25),
    panel.spacing.y = unit(6, "pt")
  )

# ==============================================================================
# Combine 4 panels & save
# ==============================================================================
bottom_row <- pC | pD
bottom_row <- bottom_row + plot_layout(widths = c(1.08, 0.92))

fig10 <- pA / wrap_elements(full = pB) / wrap_elements(full = bottom_row) +
  plot_layout(heights = c(1.52, 0.76, 1.08))

save_track2_fig(fig10, fig_dir, "fig10_mgl_vs_lstm_regressions", width = 6.5, height = 7.8, dpi = 300)
