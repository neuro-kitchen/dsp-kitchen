// The sorting a panel shows: the one open in dspk, whichever screen or agent opened it, or one the
// user picks. It is one document for all of them: their edits arrive here, and ours there. (Each
// panel has its own copy of this file: a panel is one folder, to copy and change.)
import { ask, next, open_document, watch } from "kitchen";

const KIND = "curation";
const SOURCE = "dspk:sorting";

export const name_of = (path) => path.split(/[/\\]/).pop();

export class Sorting {
  // `changed(cx)`: it is another document, or somebody changed it
  constructor(changed) {
    this.changed = changed;
    this.info = null;
    this.choices = []; // the folder's sortings, while none is open
  }

  // Follows the open sorting until the panel goes
  async follow(cx) {
    const events = await watch({ all_docs: true });
    const { docs } = await ask("docs");
    this.info = docs.filter((d) => d.kind === KIND).pop() ?? null;
    if (!this.info) await this.look();
    this.changed(cx);
    for (let event; (event = await next(events)); ) {
      if (event.changed === "missed") {
        this.changed(cx);
        continue;
      }
      if (event.changed !== "doc" || event.info.kind !== KIND) continue;
      if (this.info && event.info.doc !== this.info.doc) continue;
      if (event.closed) {
        this.info = null;
        await this.look();
      } else {
        // What is known already: a save changes no revision
        if (this.info?.revision > event.info.revision) continue;
        this.info = event.info;
      }
      this.changed(cx);
    }
  }

  async look() {
    const { sources } = await ask("sources");
    this.choices = sources.filter((s) => s.type === SOURCE).map((s) => s.path);
  }

  // Opens a sorting of the folder; it stays open while this panel does
  async open(path, cx) {
    this.info = (await open_document(KIND, path)).info;
    this.changed(cx);
  }
}
