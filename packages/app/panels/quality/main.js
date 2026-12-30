// The quality of the open sorting: per label how many units, their SNR and ISI violations, and the
// units that need a look. A click on one selects it in dspk.
import { View, div, uniform_list } from "gpui-kit";
import { h_flex, v_flex, Button } from "gpui-base";
import { ask, colors, set_value, values } from "kitchen";
import { Sorting, name_of } from "./sorting.js";

// What needs a look: a unit not yet called noise or mua that is past one of these. Yours to change.
const LOW_SNR = 4;
const HIGH_ISI = 0.1; // the ISI violation ratio
const LOW_PRESENCE = 0.9;

const PAGE = 1000; // what one answer holds at most
const SELECTED = "units"; // the units selected, when dspk shares them with its panels
const COLUMNS = [["Label", 96], ["Units", 64], ["SNR", 120], ["ISI viol.", 136]];

// "least – middle – most" of the numbers there are
function range(units, key, digits) {
  const numbers = units.map((u) => u[key]).filter((v) => v != null).sort((a, b) => a - b);
  if (!numbers.length) return "–";
  const at = (i) => numbers[i].toFixed(digits);
  return `${at(0)} – ${at(numbers.length >> 1)} – ${at(numbers.length - 1)}`;
}

function reasons(unit) {
  if (unit.label === "noise" || unit.label === "mua") return [];
  const why = [];
  if (unit.snr != null && unit.snr < LOW_SNR) why.push(`SNR ${unit.snr.toFixed(1)}`);
  if (unit.isi != null && unit.isi > HIGH_ISI) why.push(`ISI violations ${unit.isi.toFixed(3)}`);
  if (unit.presence != null && unit.presence < LOW_PRESENCE) why.push(`present ${Math.round(unit.presence * 100)}%`);
  return why;
}

export default class Quality extends View {
  init(_props, cx) {
    this.labels = []; // { label, count, snr, isi }
    this.look = []; // { unit, label, why }
    this.message = "Reading…";
    this.asked = 0;
    this.sorting = new Sorting((cx) => this.load(cx));
    this.run(cx, () => this.sorting.follow(cx));
  }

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

  load(cx) {
    const turn = ++this.asked;
    const doc = this.sorting.info?.doc;
    if (!doc) {
      this.message = null;
      cx.notify();
      return;
    }
    this.run(cx, async () => {
      const units = [];
      let page;
      do {
        page = await ask("curation.units", { doc, offset: units.length, limit: PAGE });
        if (turn !== this.asked) return; // a newer question is on its way
        units.push(...page.units);
      } while (page.units.length && units.length < page.kept);
      this.labels = page.labels.map((label) => {
        const of = units.filter((u) => u.label === label);
        return { label, count: of.length, snr: range(of, "snr", 1), isi: range(of, "isi", 3) };
      });
      this.look = units
        .map((u) => ({ unit: u.unit, label: u.label, why: reasons(u) }))
        .filter((u) => u.why.length)
        .sort((a, b) => b.why.length - a.why.length || a.unit - b.unit);
      this.message = null;
    });
  }

  line(id, cells, color) {
    return h_flex().id(id).px(8).h(26).text_sm().text_color(color)
      .children(cells.map((text, i) => div().w(COLUMNS[i][1]).child(text)));
  }

  row({ unit, label, why }) {
    const c = colors();
    return div().id(`look-${unit}`).flex().flex_row().items_center().w_full().px(8).h(26).text_sm().text_color(c.text)
      .on_click((_event, _cx) => {
        if (values().includes(SELECTED)) set_value(SELECTED, [unit]);
      })
      .child(div().w(64).child(String(unit)))
      .child(div().w(96).text_color(c.text_muted).child(label))
      .child(div().flex_1().text_color(c.warning).child(why.join(", ")));
  }

  // No sorting is open: those of the folder
  choose() {
    const c = colors();
    const { choices } = this.sorting;
    const text = this.message ?? (choices.length ? "Open a sorting:" : "There is no sorting in this folder.");
    return v_flex().size_full().bg(c.panel).p(12).gap(6)
      .child(div().text_sm().text_color(c.text_muted).child(text))
      .children(choices.map((path) =>
        Button.new(`open-${path}`).h(26).px(10).rounded(5).items_center().text_sm()
          .border(1).border_color(c.border).bg(c.control).text_color(c.text)
          .on_click((_event, cx) => this.run(cx, () => this.sorting.open(path, cx)))
          .child(path)));
  }

  render(_cx) {
    const { info } = this.sorting;
    if (!info) return this.choose();
    const c = colors();
    const heading = this.look.length ? `${this.look.length} units need a look` : "No unit needs a look";
    return v_flex().size_full().bg(c.panel)
      .child(this.line("titles", COLUMNS.map(([title]) => title), c.text_muted).border_b(1).border_color(c.border))
      .children(this.labels.map(({ label, count, snr, isi }) =>
        this.line(`label-${label}`, [label, String(count), snr, isi], c.text)))
      .child(h_flex().px(8).h(30).text_sm().text_color(c.text_muted).child(heading))
      .child(
        uniform_list("look", this.look.length, (i) => `look-${this.look[i].unit}`,
          (range, _cx) => this.look.slice(range.start, range.end).map((u) => this.row(u)))
          .flex_1().min_h(0))
      .child(h_flex().px(8).h(26).text_sm().text_color(c.text_muted)
        .child(this.message ?? `${name_of(info.path)} · SNR and violations: least – median – most`));
  }
}
