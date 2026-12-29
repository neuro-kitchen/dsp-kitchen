// The unit list: every unit of the open sorting, to sort, filter, label and merge.
// It draws; dspk answers what the units are (`units`), writes (`save`) and holds the edits meanwhile
// (`keep`), so this file can change while someone curates.
import { View, div, uniform_list } from "gpui-kit";
import { h_flex, v_flex, Button } from "gpui-base";
import { call, keep, kept, may_write } from "dspk";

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

const ask = async (method, body) => JSON.parse(await call(method, JSON.stringify({ path: "", ...body })));

export default class Units extends View {
  init(_props, cx) {
    this.column = "spikes";
    this.descending = true;
    this.label = null;
    this.selected = new Set();
    this.units = [];
    this.labels = [];
    this.total = 0;
    // null: the saved edits, which the first answer brings
    const { ops = null, saved = 0 } = JSON.parse(kept() ?? "{}");
    this.ops = ops;
    this.saved = saved;
    this.message = "Reading…";
    this.asked = 0;
    this.load(cx);
  }

  load(cx) {
    const turn = ++this.asked;
    cx.spawn(async (cx) => {
      try {
        const { column, descending, label, ops } = this;
        const answer = await ask("units", { column, descending, label, ops });
        if (turn !== this.asked) return; // a newer question is on its way
        if (this.ops === null) this.saved = answer.ops.length;
        this.ops = answer.ops;
        this.keep();
        this.units = answer.units;
        this.labels = answer.labels;
        this.total = answer.total;
        this.nextId = answer.next_id;
        const here = new Set(answer.units.map((u) => u.unit));
        this.selected = new Set([...this.selected].filter((u) => here.has(u)));
        this.message = null;
      } catch (error) {
        this.message = String(error.message ?? error);
      }
      cx.notify();
    });
  }

  keep() {
    keep(JSON.stringify({ ops: this.ops, saved: this.saved }));
  }

  edit(op, cx) {
    this.ops = [...this.ops, op];
    this.keep();
    this.load(cx);
  }

  undo(cx) {
    this.ops = this.ops.slice(0, -1);
    this.keep();
    this.load(cx);
  }

  save(cx) {
    const ops = this.ops;
    cx.spawn(async (cx) => {
      try {
        await ask("save", { ops });
        this.saved = ops.length;
        this.keep();
        this.message = "Saved";
      } catch (error) {
        this.message = String(error.message ?? error);
      }
      cx.notify();
    });
  }

  merge(cx) {
    const units = [...this.selected];
    this.selected = new Set([this.nextId]);
    this.edit({ op: "merge", units, into: this.nextId }, cx);
  }

  button(cx, id, text, { on = false, off = false, click }) {
    const c = cx.theme().colors;
    return Button.new(id)
      .h(26).px(10).rounded(5).items_center().justify_center().text_sm()
      .border(1).border_color(c.border)
      .bg(on ? c.primary : c.background)
      .text_color(on ? c.primary_foreground : c.foreground)
      .disabled(off)
      .when(off, (el) => el.opacity(0.4))
      .on_click((_event, cx) => click(cx))
      .child(text);
  }

  toolbar(cx) {
    const none = this.selected.size === 0 || this.ops === null;
    const filter = (label) =>
      this.button(cx, `only-${label ?? "all"}`, label ?? "All", {
        on: this.label === label,
        click: (cx) => { this.label = label; this.load(cx); },
      });
    return h_flex().flex_wrap().gap(6).p(8)
      .child(filter(null))
      .children(this.labels.map(filter))
      .child(div().flex_1())
      .children(LABELS.map((label) =>
        this.button(cx, `set-${label}`, `Mark ${label}`, {
          off: none,
          click: (cx) => this.edit({ op: "label", units: [...this.selected], label }, cx),
        })))
      .child(this.button(cx, "merge", "Merge", { off: this.selected.size < 2, click: (cx) => this.merge(cx) }))
      .child(this.button(cx, "undo", "Undo", { off: !this.ops?.length, click: (cx) => this.undo(cx) }))
      .child(this.button(cx, "save", "Save", {
        off: !may_write() || !this.ops || this.ops.length === this.saved,
        click: (cx) => this.save(cx),
      }));
  }

  header(cx) {
    const c = cx.theme().colors;
    return h_flex().px(8).h(28).border_b(1).border_color(c.border)
      .children(COLUMNS.map(({ key, title, width }) =>
        Button.new(`by-${key}`).w(width).h(28).items_center().justify_start().text_sm()
          .text_color(this.column === key ? c.foreground : c.muted_foreground)
          .on_click((_event, cx) => {
            this.descending = this.column === key ? !this.descending : key !== "unit" && key !== "label";
            this.column = key;
            this.load(cx);
          })
          .child(this.column === key ? `${title} ${this.descending ? "↓" : "↑"}` : title)));
  }

  row(unit, cx) {
    const c = cx.theme().colors;
    const on = this.selected.has(unit.unit);
    return div().id(`unit-${unit.unit}`).flex().flex_row().items_center().w_full().px(8).h(26).text_sm()
      .bg(on ? c.accent : c.background)
      .text_color(on ? c.accent_foreground : c.foreground)
      .on_click((_event, cx) => {
        if (!this.selected.delete(unit.unit)) this.selected.add(unit.unit);
        cx.notify();
      })
      .children(COLUMNS.map(({ key, width, show }) =>
        div().w(width).child(unit[key] == null ? "–" : show(unit[key]))));
  }

  render(cx) {
    const c = cx.theme().colors;
    const unsaved = this.ops && this.ops.length !== this.saved ? " · not saved" : "";
    return v_flex().size_full().bg(c.background)
      .child(this.toolbar(cx))
      .child(this.header(cx))
      .child(
        uniform_list("units", this.units.length, (i) => `unit-${this.units[i].unit}`,
          (range, cx) => this.units.slice(range.start, range.end).map((u) => this.row(u, cx)))
          .flex_1().min_h(0))
      .child(h_flex().px(8).h(26).text_sm().text_color(c.muted_foreground)
        .child(this.message ?? `${this.units.length} of ${this.total} units · ${this.selected.size} selected${unsaved}`));
  }
}
