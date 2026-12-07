# Figure 5 (Track 1): Mundlak Phylogenetic Decomposition & Top-4 Family Trajectories
# Outputs: fig5_grambank_family_trajectories.{png,pdf}

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
fig_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else normalizePath("analyses/grambank/figures", mustWork = FALSE)
root_dir <- normalizePath(file.path(fig_dir, "../../.."), mustWork = FALSE)
source(file.path(fig_dir, "_style.R"))

ld   <- read.csv(file.path(root_dir, "analyses/grambank/data/language_data.csv"), stringsAsFactors = FALSE)
sem1 <- read.csv(file.path(root_dir, "analyses/grambank/latent_sem/results_domain/sem_1factor_results.csv"), stringsAsFactors = FALSE)
ex   <- load_track1_f3_exposure(root_dir, set_name = "main", min_n = 3L)

# --- Panel A: Pure Mundlak Within/Between-Family Decomposition & Contrast (2PL IRT-SEM) ---
mun_rows <- subset(sem1, arch == "MA_2pl" & spec == "mundlak_wb" & set == "main" & min_n_ind == 3L)
stopifnot(all(DOMAIN_ORDER %in% mun_rows$domain))

rows_a <- list()
p_wb_map <- numeric(length(DOMAIN_ORDER))
names(p_wb_map) <- DOMAIN_ORDER

for (dom_id in DOMAIN_ORDER) {
  r_mun <- subset(mun_rows, domain == dom_id)
  stopifnot(nrow(r_mun) == 1L)
  p_wb_map[[dom_id]] <- r_mun$p_wb_diff_pos

  q_w <- get_exact_q80(r_mun, "b")
  q_b <- get_exact_q80(r_mun, "b_between")
  q_d <- get_exact_q80(r_mun, "b_wb_diff")

  rows_a[[length(rows_a) + 1L]] <- data.frame(
    domain   = dom_id,
    row_key  = c("within", "between", "contrast"),
    mean     = c(r_mun$b_mean, r_mun$b_between_mean, r_mun$b_wb_diff_mean),
    lo95     = c(r_mun$b_q025, r_mun$b_between_q025, r_mun$b_wb_diff_q025),
    hi95     = c(r_mun$b_q975, r_mun$b_between_q975, r_mun$b_wb_diff_q975),
    lo80     = c(q_w$lo80, q_b$lo80, q_d$lo80),
    hi80     = c(q_w$hi80, q_b$hi80, q_d$hi80),
    col      = c(DOMAIN_COLS[[dom_id]], DOMAIN_COLS[[dom_id]], COL_DIFF),
    shp      = c(DOMAIN_SHAPES_FILLED[[dom_id]], DOMAIN_SHAPES_OPEN[[dom_id]], 18),
    pt_size  = c(1.75, 1.75, 2.15),
    stringsAsFactors = FALSE
  )
}
dfA <- do.call(rbind, rows_a)
dfA$row_key <- factor(dfA$row_key, levels = c("contrast", "between", "within"))

xlim_a <- range(c(dfA$lo95, dfA$hi95, -1.50, 1.40), na.rm = TRUE)
xlim_a <- xlim_a + c(-0.04, 0.04) * diff(xlim_a)

y_labels_a <- c(
  contrast = expression("Contrast (" * Delta[WB] * ")"),
  between  = "Between-family",
  within   = "Within-family"
)

make_panel_a_dom <- function(dom_id, show_y = FALSE) {
  d <- subset(dfA, domain == dom_id)
  col_txt <- DOMAIN_TXT_COLS[[dom_id]]
  p_pos <- p_wb_map[[dom_id]]
  sub_expr <- bquote(italic(P)(Delta[WB] > 0) == .(sprintf("%.2f", p_pos)))

  ggplot(d, aes(x = mean, y = row_key)) +
    annotate("rect", xmin = -0.15, xmax = 0.15, ymin = -Inf, ymax = Inf,
             fill = ROPE_FILL, alpha = 0.78) +
    geom_vline(xintercept = 0, colour = INK_BODY, linewidth = 0.38, linetype = "dashed") +
    geom_errorbar(aes(xmin = lo95, xmax = hi95, colour = I(col)),
                  width = 0, orientation = "y", linewidth = 0.46, alpha = 0.54) +
    geom_errorbar(aes(xmin = lo80, xmax = hi80, colour = I(col)),
                  width = 0, orientation = "y", linewidth = 1.28) +
    geom_point(aes(colour = I(col), shape = I(shp), size = I(pt_size)),
               fill = "white", stroke = 0.65) +
    scale_x_continuous(breaks = c(-1.0, 0.0, 1.0), labels = c("-1", "0", "+1")) +
    scale_y_discrete(labels = y_labels_a) +
    coord_cartesian(xlim = xlim_a, clip = "off") +
    labs(
      title = DOMAIN_SHORT[[dom_id]],
      subtitle = sub_expr,
      x = NULL,
      y = NULL
    ) +
    theme_track1() +
    theme(
      plot.title.position = "panel",
      plot.title = element_text(colour = col_txt, face = "bold", size = 7.7, margin = margin(b = 1)),
      plot.subtitle = element_text(colour = INK2, size = 7.0, margin = margin(b = 2)),
      axis.text.y = if (show_y) element_text(colour = INK_BODY, size = 7.2) else element_blank(),
      axis.text.x = element_text(colour = INK2, size = 7.0),
      panel.grid.major.y = element_line(colour = GRID_MIN, linewidth = 0.25),
      plot.margin = margin(2, 4.5, 1, if (show_y) 4 else 3)
    )
}

pA_hdr <- ggplot() +
  annotate("text", x = 0.004, y = 0.76, hjust = 0, vjust = 0.5,
           label = "a   Mundlak phylogenetic decomposition across all 5 domains (2PL IRT-SEM)",
           size = 9.0 / .pt, fontface = "bold", colour = INK, family = "Helvetica") +
  annotate("text", x = 0.004, y = 0.22, hjust = 0, vjust = 0.5,
           label = expression("Filled: within-family | Open: between-family | Diamond: contrast (" * Delta[WB] * " = within \u2212 between); shaded: \u00b10.15 ROPE"),
           size = 7.1 / .pt, colour = INK2, family = "Helvetica") +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
  theme_void() +
  theme(plot.margin = margin(2, 0, 2, 0))

pA_row <- (make_panel_a_dom("v_breadth", show_y = TRUE) |
           make_panel_a_dom("n_breadth", show_y = FALSE) |
           make_panel_a_dom("v_irreg",   show_y = FALSE) |
           make_panel_a_dom("n_irreg",   show_y = FALSE) |
           make_panel_a_dom("np_agr",    show_y = FALSE)) +
  plot_layout(widths = c(1.0, 1.0, 1.0, 1.0, 1.0))

pA_xlab <- ggplot() +
  annotate("text", x = 0.57, y = 0.55, hjust = 0.5, vjust = 0.5,
           label = expression("Slope / contrast per SD of cross-family " * italic(f)[3] * " (thick: 80% CI; thin: 95% CI)"),
           size = 7.6 / .pt, colour = INK_BODY, family = "Helvetica") +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
  theme_void() +
  theme(plot.margin = margin(0, 0, 4, 0))

# --- Panel B: Decluttered 2-Row Split Across the 4 Largest Multi-Language Families (n >= 12) ---
dom_b <- list(
  list(id = "v_breadth", lbl = "Verb breadth",  pres = "v_breadth_present", cod = "v_breadth_coded", min_c = 6L, row_grp = "breadth"),
  list(id = "n_breadth", lbl = "Noun breadth",  pres = "n_breadth_present", cod = "n_breadth_coded", min_c = 3L, row_grp = "breadth"),
  list(id = "v_irreg",   lbl = "Verb irreg.",   pres = "v_irreg_present",   cod = "v_irreg_coded",   min_c = 3L, row_grp = "irreg_np"),
  list(id = "n_irreg",   lbl = "Noun irreg.",   pres = "n_irreg_present",   cod = "n_irreg_coded",   min_c = 2L, row_grp = "irreg_np"),
  list(id = "np_agr",    lbl = "NP agreement",  pres = "np_agr_present",    cod = "np_agr_coded",    min_c = 5L, row_grp = "irreg_np")
)

d_all <- merge(subset(ld, in_main == 1L & !is.na(family) & nzchar(family) & family != "Isolate"),
               ex[, c("glottocode", "f3_raw", "f3_scaled")],
               by = "glottocode")

# Rank families with n >= 12 by total f3_fixed languages, breaking ties by total coded domain observations
fam_counts <- as.data.frame(table(family = d_all$family), stringsAsFactors = FALSE)
fam_counts <- fam_counts[fam_counts$Freq >= 12L, , drop = FALSE]
fam_counts$sum_obs <- vapply(fam_counts$family, function(f) {
  sub <- d_all[d_all$family == f, , drop = FALSE]
  sum(vapply(dom_b, function(db) {
    sum(!is.na(sub[[db$cod]]) & sub[[db$cod]] >= db$min_c)
  }, integer(1)))
}, integer(1))
fam_counts <- fam_counts[order(-fam_counts$Freq, -fam_counts$sum_obs, fam_counts$family), ]
top4 <- head(fam_counts, 4L)
fams <- top4$family
fam_titles <- setNames(sprintf("%s (n=%d)", top4$family, top4$Freq), fams)

d_fam <- d_all[d_all$family %in% fams, , drop = FALSE]

rows_b <- list()
for (db in dom_b) {
  ok <- !is.na(d_fam[[db$cod]]) & d_fam[[db$cod]] >= db$min_c
  sub <- d_fam[ok, , drop = FALSE]
  rows_b[[length(rows_b) + 1L]] <- data.frame(
    fam_panel = fam_titles[sub$family],
    domain    = db$id,
    dom_lbl   = db$lbl,
    row_grp   = db$row_grp,
    f3_scaled = sub$f3_scaled,
    share     = sub[[db$pres]] / sub[[db$cod]],
    stringsAsFactors = FALSE
  )
}
dfB <- do.call(rbind, rows_b)
dfB$fam_panel <- factor(dfB$fam_panel, levels = unname(fam_titles))
b_lbls <- vapply(dom_b, `[[`, character(1), "lbl")
dfB$dom_lbl <- factor(dfB$dom_lbl, levels = b_lbls)

col_b <- setNames(unname(DOMAIN_COLS[DOMAIN_ORDER]), b_lbls)
shp_b <- setNames(unname(DOMAIN_SHAPES_FILLED[DOMAIN_ORDER]), b_lbls)
lty_b <- setNames(unname(DOMAIN_LTY[DOMAIN_ORDER]), b_lbls)

xmax_b <- max(dfB$f3_scaled, na.rm = TRUE) * 1.05

# Compute OLS segments clipped cleanly to [0, 1]
ols_rows <- list()
for (fp in levels(dfB$fam_panel)) {
  for (dl in levels(dfB$dom_lbl)) {
    g <- dfB[dfB$fam_panel == fp & dfB$dom_lbl == dl, , drop = FALSE]
    if (nrow(g) < 2L || length(unique(g$f3_scaled)) < 2L) next
    fit <- lm(share ~ f3_scaled, data = g)
    a <- unname(coef(fit)[1]); b <- unname(coef(fit)[2])
    xr <- range(g$f3_scaled)
    rg <- unique(g$row_grp)[1]
    if (abs(b) < 1e-12) {
      if (a >= -1e-9 && a <= 1 + 1e-9) {
        ya <- pmin(1, pmax(0, a))
        ols_rows[[length(ols_rows) + 1L]] <- data.frame(
          fam_panel = factor(fp, levels = levels(dfB$fam_panel)),
          dom_lbl   = factor(dl, levels = levels(dfB$dom_lbl)),
          row_grp   = rg,
          x0 = xr[1], y0 = ya, x1 = xr[2], y1 = ya
        )
      }
    } else {
      lx <- if (b > 0) max(xr[1], -a / b) else max(xr[1], (1 - a) / b)
      hx <- if (b > 0) min(xr[2], (1 - a) / b) else min(xr[2], -a / b)
      if (lx <= hx) {
        ols_rows[[length(ols_rows) + 1L]] <- data.frame(
          fam_panel = factor(fp, levels = levels(dfB$fam_panel)),
          dom_lbl   = factor(dl, levels = levels(dfB$dom_lbl)),
          row_grp   = rg,
          x0 = lx, y0 = pmin(1, pmax(0, a + b * lx)),
          x1 = hx, y1 = pmin(1, pmax(0, a + b * hx))
        )
      }
    }
  }
}
df_ols <- do.call(rbind, ols_rows)

dfB_r1 <- subset(dfB, row_grp == "breadth")
dfB_r2 <- subset(dfB, row_grp == "irreg_np")
ols_r1 <- subset(df_ols, row_grp == "breadth")
ols_r2 <- subset(df_ols, row_grp == "irreg_np")

pB_hdr <- ggplot() +
  annotate("text", x = 0.004, y = 0.76, hjust = 0, vjust = 0.5,
           label = expression(bold("b   Observed domain shares vs. cross-family ") * bolditalic(f)[bold("3")] * bold(" across the 4 largest families (n \u2265 12)")),
           size = 9.0 / .pt, fontface = "bold", colour = INK, family = "Helvetica") +
  annotate("text", x = 0.004, y = 0.22, hjust = 0, vjust = 0.5,
           label = "Top 4 families by n (tie at n = 12 broken by complete 5-domain coverage); OLS lines clipped to [0%, 100%]",
           size = 7.1 / .pt, colour = INK2, family = "Helvetica") +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
  theme_void() +
  theme(plot.margin = margin(2, 0, 2, 0))

pB_r1 <- ggplot(dfB_r1, aes(x = f3_scaled, y = share, colour = dom_lbl, shape = dom_lbl, linetype = dom_lbl)) +
  geom_point(size = 1.0, alpha = 0.42) +
  geom_segment(data = ols_r1,
               aes(x = x0, y = y0, xend = x1, yend = y1, colour = dom_lbl, linetype = dom_lbl),
               linewidth = 0.78, inherit.aes = FALSE) +
  facet_wrap(~fam_panel, nrow = 1) +
  scale_colour_manual(values = col_b, guide = "none") +
  scale_shape_manual(values = shp_b, guide = "none") +
  scale_linetype_manual(values = lty_b, guide = "none") +
  scale_x_sqrt(breaks = c(0, 1, 3, 6), labels = NULL) +
  scale_y_continuous(breaks = c(0, 0.5, 1.0), labels = c("0%", "50%", "100%")) +
  coord_cartesian(xlim = c(0, max(6.6, xmax_b)), ylim = c(-0.04, 1.04)) +
  labs(
    subtitle = "Row 1: Enumerative breadth",
    x = NULL,
    y = "Coded present"
  ) +
  theme_track1() +
  theme(
    plot.subtitle = element_text(colour = COL_BREADTH, face = "bold", size = 7.6, margin = margin(t = 2, b = 3)),
    panel.border = element_rect(colour = "#dfded6", fill = NA, linewidth = 0.35),
    strip.text = element_text(colour = INK_BODY, face = "bold", size = 7.4, margin = margin(b = 3)),
    axis.text.x = element_blank(),
    axis.text.y = element_text(colour = INK2, size = 7.0),
    axis.title.y = element_text(colour = INK_BODY, size = 7.5),
    panel.spacing = unit(6, "pt"),
    plot.margin = margin(2, 4, 2, 4)
  )

pB_r2 <- ggplot(dfB_r2, aes(x = f3_scaled, y = share, colour = dom_lbl, shape = dom_lbl, linetype = dom_lbl)) +
  geom_point(size = 1.0, alpha = 0.42) +
  geom_segment(data = ols_r2,
               aes(x = x0, y = y0, xend = x1, yend = y1, colour = dom_lbl, linetype = dom_lbl),
               linewidth = 0.78, inherit.aes = FALSE) +
  facet_wrap(~fam_panel, nrow = 1) +
  scale_colour_manual(values = col_b, guide = "none") +
  scale_shape_manual(values = shp_b, guide = "none") +
  scale_linetype_manual(values = lty_b, guide = "none") +
  scale_x_sqrt(breaks = c(0, 1, 3, 6), labels = c("0", "1", "3", "6")) +
  scale_y_continuous(breaks = c(0, 0.5, 1.0), labels = c("0%", "50%", "100%")) +
  coord_cartesian(xlim = c(0, max(6.6, xmax_b)), ylim = c(-0.04, 1.04)) +
  labs(
    subtitle = "Row 2: Irregularity & NP agreement",
    x = expression("Language-level cross-family " * italic(f)[3] * " (" %*% 10^-3 * ", sqrt scale)"),
    y = "Coded present"
  ) +
  theme_track1() +
  theme(
    plot.subtitle = element_text(colour = COL_IRREG_TXT, face = "bold", size = 7.6, margin = margin(t = 2, b = 3)),
    panel.border = element_rect(colour = "#dfded6", fill = NA, linewidth = 0.35),
    strip.text = element_blank(),
    axis.text.x = element_text(colour = INK2, size = 7.0),
    axis.text.y = element_text(colour = INK2, size = 7.0),
    axis.title.x = element_text(colour = INK_BODY, size = 7.8, margin = margin(t = 3)),
    axis.title.y = element_text(colour = INK_BODY, size = 7.5),
    panel.spacing = unit(6, "pt"),
    plot.margin = margin(2, 4, 2, 4)
  )

# Unified 5-domain bottom legend (all 5 domains explicitly rendered with matching line + marker)
leg_df <- data.frame(
  x0   = c(0.03, 0.22, 0.41, 0.60, 0.79),
  lbl  = b_lbls,
  col  = unname(DOMAIN_COLS[DOMAIN_ORDER]),
  shp  = unname(DOMAIN_SHAPES_FILLED[DOMAIN_ORDER]),
  lty  = unname(DOMAIN_LTY[DOMAIN_ORDER]),
  stringsAsFactors = FALSE
)
pB_leg <- ggplot(leg_df) +
  geom_segment(aes(x = x0, xend = x0 + 0.042, y = 0.5, yend = 0.5,
                   colour = I(col), linetype = I(lty)), linewidth = 0.78) +
  geom_point(aes(x = x0 + 0.021, y = 0.5, colour = I(col), shape = I(shp)), size = 1.8) +
  geom_text(aes(x = x0 + 0.052, y = 0.5, label = lbl),
            hjust = 0, vjust = 0.5, size = 7.2 / .pt, colour = INK_BODY, family = "Helvetica") +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
  theme_void() +
  theme(plot.margin = margin(2, 0, 2, 0))

fig5 <- pA_hdr /
        wrap_elements(full = pA_row) /
        pA_xlab /
        pB_hdr /
        pB_r1 /
        pB_r2 /
        pB_leg +
  plot_layout(heights = c(0.15, 0.62, 0.08, 0.15, 0.68, 0.72, 0.10))

save_track1_fig(fig5, fig_dir, "fig5_grambank_family_trajectories", width = 6.5, height = 6.1, dpi = 300)
