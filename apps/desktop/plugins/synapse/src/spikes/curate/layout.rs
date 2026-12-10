//! The views shown and where: the table and Similar units in fixed columns on the left, the
//! plots in a grid; panels made once and kept.

use super::*;

impl CurationWorkspace {
    /// Shows or hides `kind`, then arranges the views again.
    pub(super) fn toggle_view(&mut self, kind: ViewKind, window: &mut Window, cx: &mut Context<Self>) {
        match self.visible.iter().position(|&k| k == kind) {
            Some(i) => {
                self.visible.remove(i);
            }
            None => {
                self.visible.push(kind);
                self.visible.sort_by_key(|k| ViewKind::ALL.iter().position(|a| a == k));
            }
        }
        self.apply_layout(window, cx);
        self.compute(cx);
    }

    /// A view's tab was closed.
    pub(super) fn closed(&mut self, kind: ViewKind, cx: &mut Context<Self>) {
        self.visible.retain(|&k| k != kind);
        cx.notify();
    }

    pub(super) fn panel(&mut self, kind: ViewKind, cx: &mut Context<Self>) -> Entity<CurationPanel> {
        let ws = cx.weak_entity();
        let relayout = self.relayout.clone();
        self.panels
            .entry(kind)
            .or_insert_with(|| {
                cx.new(|cx| CurationPanel {
                    ws,
                    relayout,
                    kind,
                    focus: cx.focus_handle(),
                    chart: None,
                    held: false,
                    _chart: None,
                })
            })
            .clone()
    }

    /// The visible views: the table on the left, Similar units in a column of its own beside it
    /// (a plot added or closed does not move it), the plots in rows of `columns`.
    pub(super) fn apply_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let plot_kinds: Vec<ViewKind> =
            self.visible.iter().copied().filter(|k| !matches!(k, ViewKind::Table | ViewKind::Similarity)).collect();
        let cols = match self.grid {
            Grid::Auto => (plot_kinds.len() as f32).sqrt().ceil().max(1.0) as usize,
            Grid::Columns(n) => n.max(1),
        };
        let mut grid = DockLayout::v_split();
        let mut any = false;
        for chunk in plot_kinds.chunks(cols) {
            let mut row = DockLayout::h_split();
            for &k in chunk {
                let p = self.panel(k, cx);
                row = row.child(DockLayout::tabs().panel_view(panel_handle(p), cx), None);
            }
            grid = grid.child(row, None);
            any = true;
        }
        // Fixed columns on the left: the table, then Similar units; the grid takes the rest
        let mut columns: Vec<(ViewKind, f32)> = Vec::new();
        if self.visible.contains(&ViewKind::Table) {
            columns.push((ViewKind::Table, TABLE_W));
        }
        if self.visible.contains(&ViewKind::Similarity) {
            columns.push((ViewKind::Similarity, SIMILAR_W));
        }
        let root = if columns.is_empty() {
            grid
        } else {
            let mut root = DockLayout::h_split();
            for (kind, width) in columns {
                let p = self.panel(kind, cx);
                root = root.child(DockLayout::tabs().panel_view(panel_handle(p), cx), Some(px(width)));
            }
            if any {
                root = root.child(grid, None);
            }
            root
        };
        // Rebuilding takes the panels out of the dock (they report it while this workspace is
        // being updated): flagged so they do not take it for the user closing them
        self.relayout.set(true);
        self.dock.update(cx, |d, cx| d.set_center(root, window, cx));
        self.relayout.set(false);
        cx.notify();
    }

    pub(super) fn set_grid(&mut self, grid: Grid, window: &mut Window, cx: &mut Context<Self>) {
        self.grid = grid;
        self.apply_layout(window, cx);
    }
}
