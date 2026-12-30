// The unit list: every unit of the open sorting, to sort, filter, label and merge.
// It draws; dspk answers what the units are and holds the edits, so this file can change while
// someone curates, and an edit made anywhere else shows here.
import { View, div, uniform_list } from "gpui-kit";
import { h_flex, v_flex, Button } from "gpui-base";
import { ask, colors, edit_document, next, redo, save, set_value, undo, value, values, watch } from "kitchen";
import { Sorting, name_of } from "./sorting.js";

const COLUMNS = [
  { key: "unit", title: "Unit", width: 64, show: (v) => String(v) },
  { key: "label", title: "Label", width: 96, show: (v) => v },
  { key: "spikes", title: "Spikes", width: 80, show: (v) => v.toLocaleString("en-US") },
  { key: "rate", title: "Rate (Hz)", width: 88, show: (v) => v.toFixed(2) },
  { key: "snr", title: "SNR", width: 72, show: (v) => v.toFixed(1) },
  { key: "isi", title: "ISI viol.", width: 80, show: (v) => v.toFixed(3) },
  { key: "score", title: "Score", width: 72, show: (v) => v.toFixed(2) },
];
const LABELS = ["good", "mua", "noise"];
const PAGE = 1000; // what one answer holds at most
// The units selected, when dspk shares them with its panels
const SELECTED = "units";

export default class Units extends View {
  init(_props, cx) {
    this.column = "spikes";
    this.descending = true;
    this.label = null;
    this.selected = new Set();
    this.units = [];
    this.labels = [];
    this.total = 0;
    this.message = "Reading…";
    this.asked = 0;
    this.sorting = new Sorting((cx) => this.load(cx));
    this.run(cx, () => this.sorting.follow(cx));
    this.shares = values().includes(SELECTED);
    if (this.shares) {
      this.selected = new Set(value(SELECTED) ?? []);
      this.run(cx, () => this.follow_selection(cx));
    }
  }

  // Does `work` in a task; what goes wrong is said at the bottom
  run(cx, work) {
    cx.spawn(async (cx) => {
      try {
        await work();
      } catch (error) {
        this.message = String(error.message ?? error);
      }
      cx.notify();
    });
  }

  async follow_selection(cx) {
    const events = await watch({ values: [SELECTED] });
    for (let event; (event = await next(events)); ) {
      this.selected = new Set(event.value ?? []);
      cx.notify();
    }
  }

  load(cx) {
    const turn = ++this.asked;
    const doc = this.sorting.info?.doc;
    if (!doc) {
      this.units = [];
      this.message = null;
      cx.notify();
      return;
    }
    this.run(cx, async () => {
      const { column, descending, label } = this;
      const units = [];
      let page;
      do {
        page = await ask("curation.units", { doc, column, descending, label, offset: units.length, limit: PAGE });
        if (turn !== this.asked) return; // a newer question is on its way
        units.push(...page.units);
      } while (page.units.length && units.length < page.kept);
      this.units = units;
      this.labels = page.labels;
      this.total = page.total;
      this.message = null;
    });
  }

  select(units, cx) {
    this.selected = new Set(units);
    if (this.shares) set_value(SELECTED, units);
    cx.notify();
  }

  // The list follows by the event every change makes, this one too
  edit(edit, cx) {
    const { doc } = this.sorting.info;
    this.run(cx, async () => {
      const { made } = await edit_document(doc, [edit]);
      if (edit.op === "merge") this.select([made[0].unit], cx);
    });
  }

  button(id, text, { on = false, off = false, click }) {
    const c = colors();
    return Button.new(id)
      .h(26).px(10).rounded(5).items_center().justify_center().text_sm()
      .border(1).border_color(c.border)
      .bg(on ? c.accent : c.control)
      .text_color(on ? c.on_accent : c.text)
      .disabled(off)
      .when(off, (el) => el.opacity(0.4))
      .on_click((_event, cx) => click(cx))
      .child(text);
  }

  toolbar() {
    const info = this.sorting.info;
    const units = [...this.selected];
    const filter = (label) =>
      this.button(`only-${label ?? "all"}`, label ?? "All", {
        on: this.label === label,
        click: (cx) => { this.label = label; this.load(cx); },
      });
    return h_flex().flex_wrap().gap(6).p(8)
      .child(filter(null))
      .children(this.labels.map(filter))
      .child(div().flex_1())
      .children(LABELS.map((label) =>
        this.button(`set-${label}`, `Mark ${label}`, {
          off: units.length === 0,
          click: (cx) => this.edit({ op: "label", units, label }, cx),
        })))
      .child(this.button("merge", "Merge", {
        off: units.length < 2,
        click: (cx) => this.edit({ op: "merge", units }, cx),
      }))
      .child(this.button("undo", "Undo", { off: !info.can_undo, click: (cx) => this.run(cx, () => undo(info.doc)) }))
      .child(this.button("redo", "Redo", { off: !info.can_redo, click: (cx) => this.run(cx, () => redo(info.doc)) }))
      .child(this.button("save", "Save", { off: !info.unsaved, click: (cx) => this.run(cx, () => save(info.doc)) }));
  }

  header() {
    const c = colors();
    return h_flex().px(8).h(28).border_b(1).border_color(c.border)
      .children(COLUMNS.map(({ key, title, width }) =>
        Button.new(`by-${key}`).w(width).h(28).items_center().justify_start().text_sm()
          .text_color(this.column === key ? c.text : c.text_muted)
          .on_click((_event, cx) => {
            this.descending = this.column === key ? !this.descending : key !== "unit" && key !== "label";
            this.column = key;
            this.load(cx);
          })
          .child(this.column === key ? `${title} ${this.descending ? "↓" : "↑"}` : title)));
  }

  row(unit) {
    const c = colors();
    const on = this.selected.has(unit.unit);
    return div().id(`unit-${unit.unit}`).flex().flex_row().items_center().w_full().px(8).h(26).text_sm()
      .bg(on ? c.accent : c.panel)
      .text_color(on ? c.on_accent : c.text)
      .on_click((_event, cx) => {
        const units = new Set(this.selected);
        if (!units.delete(unit.unit)) units.add(unit.unit);
        this.select([...units], cx);
      })
      .children(COLUMNS.map(({ key, width, show }) =>
        div().w(width).child(unit[key] == null ? "–" : show(unit[key]))));
  }

  // No sorting is open: those of the folder
  choose() {
    const c = colors();
    const { choices } = this.sorting;
    const text = this.message ?? (choices.length ? "Open a sorting:" : "There is no sorting in this folder.");
    return v_flex().size_full().bg(c.panel).p(12).gap(6)
      .child(div().text_sm().text_color(c.text_muted).child(text))
      .children(choices.map((path) =>
        this.button(`open-${path}`, path, { click: (cx) => this.run(cx, () => this.sorting.open(path, cx)) })));
  }

  render(_cx) {
    const { info } = this.sorting;
    if (!info) return this.choose();
    const c = colors();
    const unsaved = info.unsaved ? " · not saved" : "";
    const status = `${name_of(info.path)} · ${this.units.length} of ${this.total} units · ${this.selected.size} selected${unsaved}`;
    return v_flex().size_full().bg(c.panel)
      .child(this.toolbar())
      .child(this.header())
      .child(
        uniform_list("units", this.units.length, (i) => `unit-${this.units[i].unit}`,
          (range, _cx) => this.units.slice(range.start, range.end).map((u) => this.row(u)))
          .flex_1().min_h(0))
      .child(h_flex().px(8).h(26).text_sm().text_color(c.text_muted).child(this.message ?? status));
  }
}
