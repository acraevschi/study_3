# Figure 4: Within-Family Trajectories (Cross-Family f3 vs. MGL H_tree)
# Outputs: fig4_mgl_family_slopes.{png,pdf}

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
fig_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else normalizePath("analyses/paradigm/figures", mustWork = FALSE)
root_dir <- normalizePath(file.path(fig_dir, "../../.."), mustWork = FALSE)
source(file.path(fig_dir, "_style.R"))

s2_dir   <- file.path(root_dir, "analyses/paradigm/results/stage2")
prep_dir <- file.path(s2_dir, "prepared")

ld_v <- read.csv(file.path(prep_dir, "language_data_V.csv"), stringsAsFactors = FALSE)
ld_n <- read.csv(file.path(prep_dir, "language_data_N.csv"), stringsAsFactors = FALSE)
ex_v <- read.csv(file.path(s2_dir, "exposure_main_V.csv"), stringsAsFactors = FALSE)
ex_n <- read.csv(file.path(s2_dir, "exposure_main_N.csv"), stringsAsFactors = FALSE)
s2_v <- read.csv(file.path(s2_dir, "stage2_results_V.csv"), stringsAsFactors = FALSE)
s2_n <- read.csv(file.path(s2_dir, "stage2_results_N.csv"), stringsAsFactors = FALSE)

# --- Panel A: Mundlak Phylogenetic Decomposition (Within, Between, Contrast Δ_WB) ---
r_mun_v <- subset(s2_v, spec_group == "mundlak_wb" & measure == "f3_fixed" & min_n_ind == 3L)
r_mun_n <- subset(s2_n, spec_group == "mundlak_wb" & measure == "f3_fixed" & min_n_ind == 3L)
stopifnot(nrow(r_mun_v) == 1L, nrow(r_mun_n) == 1L)

extract_mundlak <- function(r_mun, pos_lbl, y_off) {
  q80_w <- get_exact_q80(r_mun, "b")
  q80_b <- get_exact_q80(r_mun, "b_between")
  rbind(
    data.frame(
      pos = pos_lbl, row_id = "within", y_base = 3, y_pos = 3 + y_off,
      mean = r_mun$b_mean, lo95 = r_mun$b_q025, hi95 = r_mun$b_q975,
      lo80 = q80_w$lo80, hi80 = q80_w$hi80, stringsAsFactors = FALSE
    ),
    data.frame(
      pos = pos_lbl, row_id = "between", y_base = 2, y_pos = 2 + y_off,
      mean = r_mun$b_between_mean, lo95 = r_mun$b_between_q025, hi95 = r_mun$b_between_q975,
      lo80 = q80_b$lo80, hi80 = q80_b$hi80, stringsAsFactors = FALSE
    ),
    data.frame(
      pos = pos_lbl, row_id = "contrast", y_base = 1, y_pos = 1 + y_off,
      mean = r_mun$b_wb_diff_mean, lo95 = r_mun$b_wb_diff_q025, hi95 = r_mun$b_wb_diff_q975,
      lo80 = NA_real_, hi80 = NA_real_, stringsAsFactors = FALSE
    )
  )
}

dfA <- rbind(
  extract_mundlak(r_mun_v, "Verbs",  0.14),
  extract_mundlak(r_mun_n, "Nouns", -0.14)
)
dfA$pos <- factor(dfA$pos, levels = c("Verbs", "Nouns"))
dfA_80  <- subset(dfA, !is.na(lo80) & !is.na(hi80))

xlim_a <- range(c(dfA$lo95, dfA$hi95, -1.15, 0.95), na.rm = TRUE)
xlim_a <- xlim_a + c(-0.04, 0.04) * diff(xlim_a)

y_labels_a <- c(
  expression("Contrast (" * Delta[WB] * ")"),
  "Between-family",
  "Within-family"
)

pA <- ggplot(dfA, aes(x = mean, y = y_pos, colour = pos, shape = pos)) +
  annotate("rect", xmin = -0.15, xmax = 0.15, ymin = -Inf, ymax = Inf,
           fill = ROPE_FILL, alpha = 0.78) +
  geom_hline(yintercept = 1.5, colour = GRID_WARM, linewidth = 0.42) +
  geom_vline(xintercept = 0, colour = INK_BODY, linewidth = 0.4, linetype = "dashed") +
  geom_segment(aes(x = lo95, xend = hi95, y = y_pos, yend = y_pos),
               linewidth = 0.50, alpha = 0.55, show.legend = FALSE) +
  geom_segment(data = dfA_80,
               aes(x = lo80, xend = hi80, y = y_pos, yend = y_pos),
               linewidth = 1.45, alpha = 1.0, show.legend = FALSE) +
  geom_point(size = 1.95) +
  scale_colour_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), guide = "none") +
  scale_shape_manual(values = c("Verbs" = 16, "Nouns" = 17), guide = "none") +
  scale_x_continuous(breaks = c(-1.0, -0.5, 0.0, 0.5, 1.0), labels = c("-1.0", "-0.5", "0", "+0.5", "+1.0")) +
  scale_y_continuous(breaks = c(1, 2, 3), labels = y_labels_a, expand = expansion(add = 0.55)) +
  coord_cartesian(xlim = xlim_a) +
  labs(
    title = "a   Mundlak decomposition",
    subtitle = sprintf(
      "80%% & 95%% CI (contrast: 95%% only; \u00b10.15 ROPE)\nP(within > between): Verbs %.3f, Nouns %.3f",
      r_mun_v$p_wb_diff_pos, r_mun_n$p_wb_diff_pos
    ),
    x = expression("Slope per SD of cross-family " * italic(f)[3]),
    y = NULL
  ) +
  theme_track2() +
  theme(
    panel.grid.major.y = element_line(colour = GRID_MIN, linewidth = 0.25),
    axis.text.y = element_text(colour = INK_BODY, size = 7.4)
  )

# --- Panel B: Small Multiples Across Multi-Language Families (f3_fixed from exposure_main) ---
fams <- c("Indo-European", "Uralic", "Turkic", "Afro-Asiatic")

prep_fam <- function(ld_df, ex_df, pos_lbl) {
  ef <- subset(ex_df, set == "main" & measure == "f3_fixed")
  if ("min_n_ind" %in% names(ef)) ef <- subset(ef, min_n_ind == 3L)
  ef$f3_raw <- pmax(0, ef$eta_mean * ef$y_sd + ef$y_mean) * 1e3
  m <- merge(subset(ld_df, family %in% fams), ef[, c("glottocode", "f3_raw")], by = "glottocode")
  m$pos <- pos_lbl
  m[, c("glottocode", "name", "family", "pos", "f3_raw", "h_tree_bits", "h_tree_se")]
}
dfB <- rbind(prep_fam(ld_v, ex_v, "Verbs"), prep_fam(ld_n, ex_n, "Nouns"))

nv <- table(factor(subset(dfB, pos == "Verbs")$family, levels = fams))
nn <- table(factor(subset(dfB, pos == "Nouns")$family, levels = fams))
fam_titles <- setNames(
  sprintf("%s (%d V, %d N)", fams, as.integer(nv[fams]), as.integer(nn[fams])),
  fams
)
dfB$fam_panel <- factor(fam_titles[dfB$family], levels = unname(fam_titles))
dfB$pos <- factor(dfB$pos, levels = c("Verbs", "Nouns"))

# Salient family exemplar labels
ex_f <- subset(dfB,
               (glottocode == "moks1248" & pos == "Verbs") |
               (glottocode == "mode1248" & pos == "Nouns") |
               (glottocode == "iris1253" & pos == "Nouns") |
               (glottocode == "gulf1241" & pos == "Verbs") |
               (glottocode == "amha1245" & pos == "Verbs") |
               (glottocode == "nucl1301" & pos == "Verbs"))
ex_f$short <- c(
  "moks1248" = "Moksha",
  "mode1248" = "Mod. Greek",
  "iris1253" = "Irish",
  "gulf1241" = "Gulf Arabic",
  "amha1245" = "Amharic",
  "nucl1301" = "Turkish"
)[ex_f$glottocode]
ex_f$txt_col <- ifelse(ex_f$pos == "Verbs", COL_VERB, COL_NOUN_TXT)

# Dynamic offsets for sqrt-transformed x and y axes (Turkish attached below-right with short leader)
ex_f$lx <- c("moks1248" = ex_f$f3_raw[ex_f$glottocode == "moks1248"] + 0.10,
             "mode1248" = ex_f$f3_raw[ex_f$glottocode == "mode1248"] + 0.10,
             "iris1253" = ex_f$f3_raw[ex_f$glottocode == "iris1253"] + 0.12,
             "gulf1241" = ex_f$f3_raw[ex_f$glottocode == "gulf1241"] + 0.22,
             "amha1245" = ex_f$f3_raw[ex_f$glottocode == "amha1245"] + 0.85,
             "nucl1301" = 1.65)[ex_f$glottocode]
ex_f$ly <- c("moks1248" = ex_f$h_tree_bits[ex_f$glottocode == "moks1248"] - 0.45,
             "mode1248" = ex_f$h_tree_bits[ex_f$glottocode == "mode1248"] + 0.45,
             "iris1253" = ex_f$h_tree_bits[ex_f$glottocode == "iris1253"] + 0.22,
             "gulf1241" = ex_f$h_tree_bits[ex_f$glottocode == "gulf1241"] + 0.30,
             "amha1245" = ex_f$h_tree_bits[ex_f$glottocode == "amha1245"] + 1.25,
             "nucl1301" = 0.03)[ex_f$glottocode]
ex_f$hj <- c("moks1248" =  0.00, "mode1248" =  0.00, "iris1253" =  0.00,
             "gulf1241" =  0.00, "amha1245" =  1.00, "nucl1301" =  0.00)[ex_f$glottocode]

turk_seg <- subset(ex_f, glottocode == "nucl1301")

dfB_ribbon <- subset(dfB, family %in% c("Indo-European", "Uralic"))
xmax_b <- max(dfB$f3_raw, na.rm = TRUE) * 1.15

pB <- ggplot(dfB, aes(x = f3_raw, y = h_tree_bits, colour = pos, shape = pos)) +
  geom_smooth(data = dfB_ribbon, aes(fill = pos, linetype = pos), method = "lm", formula = y ~ x, se = TRUE, alpha = 0.14, linewidth = 0.72, show.legend = FALSE) +
  geom_smooth(data = subset(dfB, !(family %in% c("Indo-European", "Uralic"))), aes(linetype = pos),
              method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.72, show.legend = FALSE) +
  geom_errorbar(aes(ymin = pmax(0, h_tree_bits - h_tree_se), ymax = h_tree_bits + h_tree_se),
                width = 0, linewidth = 0.35, alpha = 0.45, linetype = "solid", show.legend = FALSE) +
  geom_point(size = 1.45, alpha = 0.85) +
  geom_segment(data = turk_seg,
               aes(x = f3_raw, y = h_tree_bits, xend = 1.55, yend = 0.04),
               colour = GREY_LT, linewidth = 0.28, inherit.aes = FALSE) +
  geom_text(data = ex_f,
            aes(x = pmax(0.02, lx), y = pmax(0.02, ly), label = short, hjust = hj),
            colour = ex_f$txt_col, size = 7.0 / .pt, family = "Helvetica",
            inherit.aes = FALSE) +
  facet_wrap(~fam_panel, ncol = 2) +
  scale_colour_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), name = NULL) +
  scale_fill_manual(values = c("Verbs" = COL_VERB, "Nouns" = COL_NOUN), guide = "none") +
  scale_shape_manual(values = c("Verbs" = 16, "Nouns" = 17), name = NULL) +
  scale_linetype_manual(values = c("Verbs" = "solid", "Nouns" = "dashed"), guide = "none") +
  scale_x_sqrt(breaks = c(0, 0.5, 2, 5), labels = c("0", "0.5", "2", "5"), expand = expansion(mult = c(0.02, 0.03))) +
  scale_y_sqrt(breaks = c(0, 0.25, 1, 2, 4, 6), labels = c("0", "0.25", "1", "2", "4", "6"), expand = expansion(mult = c(0.02, 0.03))) +
  coord_cartesian(xlim = c(0, max(7.6, xmax_b)), ylim = c(0, 7.6), clip = "on") +
  labs(
    title = "b   Within-family trajectories (4 lineages)",
    subtitle = expression("MGL " * italic(H)[tree] * " (\u00b1 SE, sqrt) vs. cross-family " * italic(f)[3] * " (OLS)"),
    x = expression("Language-level cross-family " * italic(f)[3] * " (" %*% 10^-3 * ", sqrt scale)"),
    y = expression("MGL tree entropy " * italic(H)[tree] * " (bits)")
  ) +
  theme_track2() +
  theme(
    panel.border = element_rect(colour = "#dfded6", fill = NA, linewidth = 0.35),
    strip.clip = "off",
    strip.text = element_text(colour = INK_BODY, face = "bold", size = 7.1),
    panel.spacing = unit(7, "pt"),
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.text = element_text(size = 7.4, colour = INK_BODY),
    legend.margin = margin(t = -2, b = 0)
  )

fig4 <- (pA | pB) + plot_layout(widths = c(0.86, 1.32), guides = "collect") &
  theme(legend.position = "bottom", legend.direction = "horizontal", legend.justification = "center")
save_track2_fig(fig4, fig_dir, "fig4_mgl_family_slopes", width = 6.5, height = 4.65, dpi = 300)
