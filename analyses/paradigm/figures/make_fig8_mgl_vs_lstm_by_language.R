# Figure 8: Language-by-Language Paired Cleveland Dumbbell Comparison of MGL vs. Neural BiLSTM
# Across all 94 Orthographic Paradigm Units (45 Verbs + 49 Nouns across 56 languages)
# Outputs: analyses/paradigm/figures/fig8_mgl_vs_lstm_by_language.{png,pdf} (6.5 x 8.0 in @ 300 DPI)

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

build_pos_panel <- function(df, panel_tag, pos_title) {
  df <- df[order(df$h_tree_mgl, df$h_tree_lstm), , drop = FALSE]
  n_rows <- nrow(df)
  df$row_id <- seq_len(n_rows)
  df$lstm_higher <- df$h_tree_lstm > df$h_tree_mgl
  df$seg_col <- ifelse(df$lstm_higher, COL_DIR_HIGHER, COL_DIR_LOWER)
  df$r_txt   <- sprintf("%.2f", df$lemma_pearson_r)
  df$r_col   <- ifelse(df$lemma_pearson_r >= 0.30, INK_BODY, GREY_MID)

  r_unit   <- cor(df$h_tree_mgl, df$h_tree_lstm)
  rho_unit <- cor(df$h_tree_mgl, df$h_tree_lstm, method = "spearman")
  med_rlem <- median(df$lemma_pearson_r)

  grid_x <- data.frame(x = c(0, 2, 4, 6))

  ggplot(df) +
    # Alternating subtle row bands for effortless horizontal eye tracking
    geom_rect(data = subset(df, row_id %% 2 == 0),
              aes(xmin = -0.18, xmax = 8.92, ymin = row_id - 0.5, ymax = row_id + 0.5),
              fill = "#f8f7f4", colour = NA) +
    # Horizontal row guides confined to the entropy dumbbell zone
    geom_segment(aes(x = 0, xend = 7.12, y = row_id, yend = row_id),
                 colour = GRID_MAJ, linewidth = 0.25) +
    # Vertical major gridlines confined to the entropy dumbbell zone
    geom_segment(data = grid_x,
                 aes(x = x, xend = x, y = 0.5, yend = n_rows + 0.5),
                 colour = GRID_WARM, linewidth = 0.30, inherit.aes = FALSE) +
    # Vertical rule separating entropy dumbbell zone from within-unit lemma r column
    annotate("segment", x = 7.36, xend = 7.36, y = 0.5, yend = n_rows + 1.35,
             colour = GRID_WARM, linewidth = 0.38) +
    # Column headers above top row
    annotate("text", x = 0, y = n_rows + 1.05, hjust = 0, vjust = 0.4,
             label = "Entropy (bits)", size = 7.0 / .pt, fontface = "bold",
             colour = INK2, family = "Helvetica") +
    annotate("text", x = 8.82, y = n_rows + 1.05, hjust = 1, vjust = 0.4,
             label = "Lemma r", size = 7.0 / .pt, fontface = "bold",
             colour = INK2, family = "Helvetica") +
    # Dumbbell connecting segment (slate: BiLSTM <= MGL; plum: BiLSTM > MGL)
    geom_segment(aes(x = h_tree_mgl, xend = h_tree_lstm, y = row_id, yend = row_id),
                 colour = df$seg_col, linewidth = 0.62) +
    # Vowel-tier MGL endpoint: solid filled dark circle
    geom_point(aes(x = h_tree_mgl, y = row_id),
               shape = 16, size = 1.50, colour = INK) +
    # Neural BiLSTM endpoint: white-filled diamond double-encoded by direction colour
    geom_point(aes(x = h_tree_lstm, y = row_id),
               shape = 23, size = 1.42, stroke = 0.60, fill = "white", colour = df$seg_col) +
    # Within-language lemma Pearson r sub-column
    geom_text(aes(x = 8.82, y = row_id, label = r_txt),
              hjust = 1, size = 7.0 / .pt, colour = df$r_col, family = "Helvetica") +
    scale_x_continuous(breaks = c(0, 2, 4, 6), labels = c("0", "2", "4", "6"), expand = c(0, 0)) +
    scale_y_continuous(breaks = df$row_id, labels = df$short_lang, expand = c(0, 0)) +
    coord_cartesian(xlim = c(-0.20, 8.95), ylim = c(0.35, n_rows + 1.55)) +
    labs(
      title = sprintf("%s   %s (%d languages)", panel_tag, pos_title, n_rows),
      subtitle = sprintf("Cross-unit r = %.2f, \u03c1 = %.2f | Med. lemma r = %.2f",
                         r_unit, rho_unit, med_rlem),
      x = expression("Conditional paradigm entropy " * italic(H)[tree] * " (bits)"),
      y = NULL
    ) +
    theme_track2() +
    theme(
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      axis.text.y = element_text(colour = INK_BODY, size = 7.0, margin = margin(r = 2)),
      axis.text.x = element_text(colour = INK2, size = 7.2),
      axis.title.x = element_text(colour = INK_BODY, size = 7.8, margin = margin(t = 4)),
      plot.title = element_text(colour = INK, face = "bold", size = 8.8, margin = margin(b = 1)),
      plot.subtitle = element_text(colour = INK2, size = 7.1, margin = margin(b = 3)),
      plot.margin = margin(2, 5, 4, 3)
    )
}

df_v <- subset(orth, pos == "V")
df_n <- subset(orth, pos == "N")

n_v_lower <- sum(df_v$h_tree_lstm <= df_v$h_tree_mgl)
n_n_lower <- sum(df_n$h_tree_lstm <= df_n$h_tree_mgl)
n_lower_tot  <- n_v_lower + n_n_lower
n_higher_tot <- nrow(orth) - n_lower_tot

# Dedicated crisp top key banner (double-encoded shape + fill + colour)
p_key <- ggplot() +
  # Item 1: Vowel-tier MGL (filled dark circle)
  annotate("point", x = 0.015, y = 0.5, shape = 16, size = 1.85, colour = INK) +
  annotate("text",  x = 0.033, y = 0.5, hjust = 0, vjust = 0.5,
           label = "Vowel-tier MGL", size = 7.2 / .pt, fontface = "bold",
           colour = INK_BODY, family = "Helvetica") +
  # Item 2: BiLSTM <= MGL (slate segment + open diamond)
  annotate("segment", x = 0.255, xend = 0.292, y = 0.5, yend = 0.5,
           colour = COL_DIR_LOWER, linewidth = 0.75) +
  annotate("point", x = 0.292, y = 0.5, shape = 23, size = 1.65, stroke = 0.65,
           fill = "white", colour = COL_DIR_LOWER) +
  annotate("text", x = 0.310, y = 0.5, hjust = 0, vjust = 0.5,
           label = sprintf("BiLSTM \u2264 MGL (%d/%d)", n_lower_tot, nrow(orth)),
           size = 7.2 / .pt, colour = COL_DIR_LOWER, family = "Helvetica") +
  # Item 3: BiLSTM > MGL (plum segment + open diamond)
  annotate("segment", x = 0.615, xend = 0.652, y = 0.5, yend = 0.5,
           colour = COL_DIR_HIGHER, linewidth = 0.75) +
  annotate("point", x = 0.652, y = 0.5, shape = 23, size = 1.65, stroke = 0.65,
           fill = "white", colour = COL_DIR_HIGHER) +
  annotate("text", x = 0.670, y = 0.5, hjust = 0, vjust = 0.5,
           label = sprintf("BiLSTM > MGL (%d/%d)", n_higher_tot, nrow(orth)),
           size = 7.2 / .pt, colour = COL_DIR_HIGHER, family = "Helvetica") +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
  theme_void() +
  theme(
    plot.background = element_rect(fill = "white", colour = NA),
    plot.margin = margin(2, 4, 1, 4)
  )

pV <- build_pos_panel(df_v, "a", "Verbs")
pN <- build_pos_panel(df_n, "b", "Nouns")

fig8 <- p_key / (pV | pN) + plot_layout(heights = c(0.032, 0.968))
save_track2_fig(fig8, fig_dir, "fig8_mgl_vs_lstm_by_language", width = 6.5, height = 8.0, dpi = 300)
