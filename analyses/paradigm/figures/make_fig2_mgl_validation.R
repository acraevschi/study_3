# Figure 2: 3-Panel Internal Methodological & Orthography/IPA Validation
# Outputs: fig2_mgl_validation.{png,pdf}

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
fig_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else normalizePath("analyses/paradigm/figures", mustWork = FALSE)
root_dir <- normalizePath(file.path(fig_dir, "../../.."), mustWork = FALSE)
source(file.path(fig_dir, "_style.R"))

shorten_lang <- function(x) {
  map <- c(
    "Serbian-Croatian-Bosnian" = "Serbo-Croatian"
  )
  idx <- match(x, names(map))
  ifelse(is.na(idx), x, unname(map[idx]))
}

u120 <- read.csv(file.path(root_dir, "analyses/paradigm/results/mgl/unit_outcomes_uniform120.csv"), stringsAsFactors = FALSE)
mal  <- read.csv(file.path(root_dir, "analyses/paradigm/results/mgl/unit_outcomes_uniform120_malouf.csv"), stringsAsFactors = FALSE)
u480 <- read.csv(file.path(root_dir, "analyses/paradigm/results/mgl/unit_outcomes_uniform480.csv"), stringsAsFactors = FALSE)
tf   <- read.csv(file.path(root_dir, "analyses/paradigm/results/mgl/unit_outcomes_topfreq120.csv"), stringsAsFactors = FALSE)
comp <- read.csv(file.path(root_dir, "analyses/paradigm/results/neural/mgl_vs_lstm_unit_comparison.csv"), stringsAsFactors = FALSE)

# --- Panel A: Vowel-tier MGL vs. spectral vowel-harmony pre-abstraction (uniform120_malouf; 29 orth. units) ---
m_mal_all  <- merge(u120, mal, by = "unit_id", suffixes = c("_mgl", "_mal"))
m_mal_orth <- subset(m_mal_all, representation_mgl == "orth")

n_mal_all  <- nrow(m_mal_all)
n_mal_orth <- nrow(m_mal_orth)
n_mal_v    <- sum(m_mal_orth$pos_mgl == "V")
n_mal_n    <- sum(m_mal_orth$pos_mgl == "N")
stopifnot(n_mal_orth == 29L, n_mal_v == 12L, n_mal_n == 17L)

r_mal_orth <- cor(m_mal_orth$h_tree_bits_mgl, m_mal_orth$h_tree_bits_mal)
r_mal_all  <- cor(m_mal_all$h_tree_bits_mgl,  m_mal_all$h_tree_bits_mal)

lbl_mv <- sprintf("Verbs (%d)", n_mal_v)
lbl_mn <- sprintf("Nouns (%d)", n_mal_n)
mal_levels <- c(lbl_mv, lbl_mn)
m_mal_orth$pos_lbl <- factor(ifelse(m_mal_orth$pos_mgl == "V", lbl_mv, lbl_mn), levels = mal_levels)

pA <- ggplot(m_mal_orth, aes(x = h_tree_bits_mgl, y = h_tree_bits_mal, colour = pos_lbl, shape = pos_lbl)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = GREY_MID, linewidth = 0.45) +
  geom_point(size = 1.85, alpha = 0.90) +
  annotate("text", x = 0.10, y = 7.10, hjust = 0, vjust = 1,
           label = sprintf("Plotted: %d orth. units (r = %.3f)\nAll %d (+4 IPA, not shown): r = %.3f",
                           n_mal_orth, r_mal_orth, n_mal_all, r_mal_all),
           size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.15, family = "Helvetica") +
  scale_colour_manual(values = setNames(c(COL_VERB, COL_NOUN), mal_levels), name = NULL) +
  scale_shape_manual(values = setNames(c(16, 17), mal_levels), name = NULL) +
  scale_x_continuous(breaks = c(0, 2, 4, 6)) +
  scale_y_continuous(breaks = c(0, 2, 4, 6)) +
  coord_cartesian(xlim = c(-0.1, 7.3), ylim = c(-0.1, 7.3)) +
  labs(
    title = "a   Vowel-tier MGL vs. harmony pre-abstraction",
    x = expression("Vowel-tier MGL " * italic(H)[tree] * " (bits)"),
    y = expression("Harmony-abstracted " * italic(H)[tree] * " (bits)")
  ) +
  theme_track2() +
  theme(
    legend.justification = c(1, 0),
    legend.position = c(0.98, 0.05),
    legend.background = element_rect(fill = "white", colour = NA),
    legend.key.height = unit(9.5, "pt"),
    legend.text = element_text(size = 7.0, colour = INK2)
  )

# --- Panel B: Training size & frequency stratum (uniform480 & topfreq120 vs uniform120) ---
m_480 <- merge(u120, u480, by = "unit_id", suffixes = c("_120", "_480"))
m_tf  <- merge(u120, tf,   by = "unit_id", suffixes = c("_120", "_tf"))

r_480 <- cor(m_480$h_tree_bits_120, m_480$h_tree_bits_480)
pct_480_lower <- 100 * mean(m_480$h_tree_bits_480 <= m_480$h_tree_bits_120)
r_tf  <- cor(m_tf$h_tree_bits_120, m_tf$h_tree_bits_tf)
pct_tf_higher <- 100 * mean(m_tf$h_tree_bits_tf > m_tf$h_tree_bits_120)

dfB <- rbind(
  data.frame(regime = sprintf("Top-freq 120 (n=%d, r=%.3f)", nrow(m_tf), r_tf),
             x = m_tf$h_tree_bits_120, y = m_tf$h_tree_bits_tf, stringsAsFactors = FALSE),
  data.frame(regime = sprintf("Uniform 480 (n=%d, r=%.3f)", nrow(m_480), r_480),
             x = m_480$h_tree_bits_120, y = m_480$h_tree_bits_480, stringsAsFactors = FALSE)
)
reg_levels <- unique(dfB$regime)
dfB$regime <- factor(dfB$regime, levels = reg_levels)

pB <- ggplot(dfB, aes(x = x, y = y, colour = regime, shape = regime)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = GREY_MID, linewidth = 0.45) +
  geom_point(size = 1.55, alpha = 0.80) +
  annotate("text", x = 0.05, y = 6.15, hjust = 0, vjust = 1,
           label = sprintf("Top-freq > 120: %.1f%%\nUniform 480 \u2264 120: %.1f%%",
                           pct_tf_higher, pct_480_lower),
           size = 7.0 / .pt, colour = INK_BODY, lineheight = 1.15, family = "Helvetica") +
  scale_colour_manual(values = setNames(c(COL_REGIME_TF, COL_REGIME_480), reg_levels), name = NULL) +
  scale_shape_manual(values = setNames(c(18, 15), reg_levels), name = NULL) +
  scale_x_continuous(breaks = c(0, 2, 4, 6)) +
  scale_y_continuous(breaks = c(0, 2, 4, 6)) +
  coord_cartesian(xlim = c(-0.1, 6.25), ylim = c(-0.1, 6.3)) +
  labs(
    title = "b   Training size & frequency stratum",
    x = expression("Uniform-120 " * italic(H)[tree] * " (bits)"),
    y = expression("Comparison regime " * italic(H)[tree] * " (bits)")
  ) +
  theme_track2() +
  theme(
    legend.justification = c(1, 0),
    legend.position = c(0.99, 0.04),
    legend.background = element_rect(fill = "white", colour = NA),
    legend.key.height = unit(9.5, "pt"),
    legend.text = element_text(size = 7.0, colour = INK2)
  )

# --- Panel C: Orthography vs. Gold Phonemic IPA across all 12 paired units (MGL & BiLSTM) ---
pairs <- merge(
  subset(comp, representation == "orth"),
  subset(comp, representation == "phon"),
  by = c("glottocode", "pos"),
  suffixes = c("_orth", "_phon")
)
n_pairs <- nrow(pairs)
n_cp_v  <- sum(pairs$pos == "V")
n_cp_n  <- sum(pairs$pos == "N")
stopifnot(n_pairs == 12L, n_cp_v == 7L, n_cp_n == 5L)

pairs$short_lang <- shorten_lang(pairs$language_name_orth)
pairs$row_label  <- sprintf("%s (%s)", pairs$short_lang, pairs$pos)

# Order within POS by h_tree_mgl_phon (lowest at bottom, highest at top of each POS group)
pairs_v <- pairs[pairs$pos == "V", , drop = FALSE]
pairs_v <- pairs_v[order(pairs_v$h_tree_mgl_phon, pairs_v$h_tree_mgl_orth), , drop = FALSE]
pairs_v$row_y <- seq_len(nrow(pairs_v))

pairs_n <- pairs[pairs$pos == "N", , drop = FALSE]
pairs_n <- pairs_n[order(pairs_n$h_tree_mgl_phon, pairs_n$h_tree_mgl_orth), , drop = FALSE]
pairs_n$row_y <- nrow(pairs_v) + 0.85 + seq_len(nrow(pairs_n))

pairs <- rbind(pairs_v, pairs_n)

lbl_cv <- sprintf("Verbs (%d)", n_cp_v)
lbl_cn <- sprintf("Nouns (%d)", n_cp_n)
pos_levels <- c(lbl_cn, lbl_cv)
pairs$pos_lbl <- factor(ifelse(pairs$pos == "N", lbl_cn, lbl_cv), levels = pos_levels)
pairs$pos_col <- ifelse(pairs$pos == "N", COL_NOUN, COL_VERB)

mod_levels <- c("Vowel-tier MGL", "Neural BiLSTM")
dfC <- rbind(
  data.frame(
    glottocode = pairs$glottocode,
    pos        = pairs$pos,
    pos_lbl    = pairs$pos_lbl,
    pos_col    = pairs$pos_col,
    row_label  = pairs$row_label,
    row_y      = pairs$row_y,
    model      = mod_levels[1],
    h_orth     = pairs$h_tree_mgl_orth,
    h_phon     = pairs$h_tree_mgl_phon,
    stringsAsFactors = FALSE
  ),
  data.frame(
    glottocode = pairs$glottocode,
    pos        = pairs$pos,
    pos_lbl    = pairs$pos_lbl,
    pos_col    = pairs$pos_col,
    row_label  = pairs$row_label,
    row_y      = pairs$row_y,
    model      = mod_levels[2],
    h_orth     = pairs$h_tree_lstm_orth,
    h_phon     = pairs$h_tree_lstm_phon,
    stringsAsFactors = FALSE
  )
)
dfC$model <- factor(dfC$model, levels = mod_levels)

# Dynamic Pearson r and Spearman rho per facet
stat_rows <- lapply(mod_levels, function(m) {
  sub <- dfC[dfC$model == m, , drop = FALSE]
  r_val   <- cor(sub$h_orth, sub$h_phon, method = "pearson")
  rho_val <- cor(sub$h_orth, sub$h_phon, method = "spearman")
  data.frame(
    model = factor(m, levels = mod_levels),
    label = sprintf("r = %.2f, \u03c1 = %.2f", r_val, rho_val),
    stringsAsFactors = FALSE
  )
})
dfC_stats <- do.call(rbind, stat_rows)

# Points long table: double-encode POS by shape (Verbs circle 21/16, Nouns triangle 24/17)
# and Representation by fill (Orthography white-filled, Gold phonemic IPA POS-filled),
# eliminating any 21/23 collision with Figs 7-10 (MGL/BiLSTM).
ptsC <- rbind(
  transform(dfC, rep_lbl = "Orthography (open)", x_val = h_orth, pt_fill = "white",
            pt_shape = ifelse(pos == "N", 24L, 21L)),
  transform(dfC, rep_lbl = "Gold IPA (filled)",  x_val = h_phon, pt_fill = pos_col,
            pt_shape = ifelse(pos == "N", 17L, 16L))
)
rep_levels <- c("Orthography (open)", "Gold IPA (filled)")
ptsC$rep_lbl <- factor(ptsC$rep_lbl, levels = rep_levels)

# Row shading table (replicated per facet cleanly via geom_rect)
y_ticks <- pairs$row_y
y_labs  <- pairs$row_label
row_bands <- data.frame(
  row_y = pairs$row_y,
  band_idx = c(seq_len(nrow(pairs_v)), seq_len(nrow(pairs_n)))
)
row_bands <- subset(row_bands, band_idx %% 2 == 0)

grid_x_c <- data.frame(x = c(0, 0.5, 1.0, 1.5, 2.0, 2.5))
y_div <- nrow(pairs_v) + 0.925
y_top <- max(pairs$row_y) + 0.58
y_bot <- 0.45

# Crisp mechanism callouts on the MGL facet where shifts are largest and whitespace is clear
callouts <- merge(
  dfC[dfC$model == mod_levels[1], c("glottocode", "pos", "row_y", "h_orth", "h_phon", "model")],
  data.frame(
    glottocode = c("russ1263", "esto1258", "stan1293"),
    pos        = c("N",        "N",        "V"),
    note       = c("vowel red.", "Q2/Q3",  "opaque spell."),
    x_pos      = c(0.90,       1.43,       1.92),
    hjust      = c(1.00,       0.00,       0.00),
    txt_col    = c(COL_NOUN_TXT, COL_NOUN_TXT, COL_VERB),
    stringsAsFactors = FALSE
  ),
  by = c("glottocode", "pos")
)

pC <- ggplot(dfC) +
  geom_rect(data = row_bands,
            aes(xmin = -0.05, xmax = 2.82, ymin = row_y - 0.45, ymax = row_y + 0.45),
            fill = "#f8f7f4", colour = NA, inherit.aes = FALSE) +
  geom_segment(aes(x = 0, xend = 2.75, y = row_y, yend = row_y),
               colour = GRID_MAJ, linewidth = 0.25) +
  geom_segment(data = grid_x_c,
               aes(x = x, xend = x, y = y_bot, yend = y_top),
               colour = GRID_WARM, linewidth = 0.30, inherit.aes = FALSE) +
  annotate("segment", x = -0.05, xend = 2.82, y = y_div, yend = y_div,
           colour = GREY_LT, linetype = "dashed", linewidth = 0.35) +
  geom_segment(aes(x = h_orth, xend = h_phon, y = row_y, yend = row_y, colour = pos_lbl),
               linewidth = 0.85, alpha = 0.90) +
  geom_point(data = ptsC,
             aes(x = x_val, y = row_y, shape = pt_shape, colour = pos_lbl, fill = pt_fill, alpha = rep_lbl),
             size = 2.05, stroke = 0.72) +
  geom_text(data = callouts,
            aes(x = x_pos, y = row_y, label = note, hjust = hjust),
            colour = callouts$txt_col, size = 7.0 / .pt, family = "Helvetica",
            inherit.aes = FALSE) +
  geom_text(data = dfC_stats,
            aes(x = 2.74, y = 1.0, label = label),
            hjust = 1, vjust = 0.42, size = 7.0 / .pt, colour = INK_BODY,
            family = "Helvetica", inherit.aes = FALSE) +
  facet_wrap(~ model, ncol = 2) +
  scale_colour_manual(
    values = setNames(c(COL_NOUN, COL_VERB), pos_levels),
    name = NULL,
    guide = guide_legend(order = 2, override.aes = list(shape = c(17, 16), size = 2.2, fill = NA, linewidth = 0, alpha = 1))
  ) +
  scale_alpha_manual(
    values = setNames(c(1, 1), rep_levels),
    name = NULL,
    guide = guide_legend(order = 1, override.aes = list(shape = c(21, 16), fill = c("white", INK_BODY), colour = INK_BODY, size = 2.2))
  ) +
  scale_shape_identity() +
  scale_fill_identity() +
  scale_x_continuous(breaks = c(0, 0.5, 1.0, 1.5, 2.0, 2.5),
                     labels = c("0", "0.5", "1.0", "1.5", "2.0", "2.5"),
                     expand = c(0, 0)) +
  scale_y_continuous(breaks = y_ticks, labels = y_labs, expand = c(0, 0)) +
  coord_cartesian(xlim = c(-0.05, 2.82), ylim = c(y_bot, y_top)) +
  labs(
    title = sprintf("c   Orthography vs. Gold IPA across paired units (n = %d)", n_pairs),
    x = expression("Conditional paradigm entropy " * italic(H)[tree] * " (bits)"),
    y = NULL
  ) +
  theme_track2() +
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.spacing.x = unit(12, "pt"),
    strip.background = element_blank(),
    strip.text = element_text(colour = INK_BODY, face = "bold", size = 8.0, margin = margin(b = 3)),
    axis.text.y = element_text(colour = INK_BODY, size = 7.0, margin = margin(r = 3)),
    axis.text.x = element_text(colour = INK2, size = 7.0),
    legend.position = "top",
    legend.box = "horizontal",
    legend.margin = margin(t = 0, b = 2, l = 0, r = 0),
    legend.box.margin = margin(t = 0, b = 1),
    legend.spacing.x = unit(10, "pt"),
    legend.key.height = unit(8, "pt"),
    legend.text = element_text(size = 7.0, colour = INK_BODY),
    plot.margin = margin(6, 6, 4, 5)
  )

fig2 <- (pA | pB) / pC + plot_layout(heights = c(0.95, 1.25))
save_track2_fig(fig2, fig_dir, "fig2_mgl_validation", width = 6.5, height = 6.4, dpi = 300)
