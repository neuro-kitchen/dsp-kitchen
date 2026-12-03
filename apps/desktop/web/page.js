// dsp-kitchen's own page scripts, loaded by the shared start page (kitchen-web `web/start/`,
// `app.json` → `scripts`) before the app: WebTransport for the app, folder picking, and files
// dropped on the page.
// ---- WebTransport for the app (as lucem's) ------------------------------------------------------
// Messages are a 4-byte big-endian length, then the bytes. `open(url, hash)` connects (a
// self-signed certificate is accepted by its SHA-256 only) and opens the control stream (who the
// page is, as JSON); `request(bytes)` opens a stream for one request and resolves with its answer.
// The request stream's close is not awaited: a server that answers at once ends the stream first,
// and the close then "fails" with STOP_SENDING although the answer is there.
const frame = (bytes) => {
  const out = new Uint8Array(4 + bytes.length);
  new DataView(out.buffer).setUint32(0, bytes.length);
  out.set(bytes, 4);
  return out;
};
// The bytes received sit in `buf[start..end]`, which doubles when full: a large answer comes in
// thousands of pieces, and copying all of them again at each piece held the page for seconds.
const framed = (reader) => {
  let buf = new Uint8Array(1 << 16), start = 0, end = 0;
  const need = async (n) => {
    while (end - start < n) {
      const { value, done } = await reader.read();
      if (done) throw new Error("the stream closed");
      if (end + value.length > buf.length) {
        const kept = end - start;
        const roomy = new Uint8Array(Math.max(2 * buf.length, kept + value.length));
        roomy.set(buf.subarray(start, end));
        buf = roomy;
        start = 0;
        end = kept;
      }
      buf.set(value, end);
      end += value.length;
    }
  };
  return {
    async next() {
      await need(4);
      const len = new DataView(buf.buffer, buf.byteOffset + start).getUint32(0);
      await need(4 + len);
      // A view, not a copy: a later piece is written after it, or into a new buffer
      const out = buf.subarray(start + 4, start + 4 + len);
      start += 4 + len;
      return out;
    },
  };
};
if ("WebTransport" in window) {
  window.dspkTransport = {
    async open(url, hash) {
      const options = hash && hash.length ? { serverCertificateHashes: [{ algorithm: "sha-256", value: hash.slice() }] } : {};
      const wt = new WebTransport(url, options);
      await wt.ready;
      const control = await wt.createBidirectionalStream();
      const writer = control.writable.getWriter();
      const reader = framed(control.readable.getReader());
      const encoder = new TextEncoder(), decoder = new TextDecoder();
      return {
        control: {
          send: async (text) => writer.write(frame(encoder.encode(text))),
          next: async () => decoder.decode(await reader.next()),
        },
        async request(bytes) {
          const stream = await wt.createBidirectionalStream();
          const w = stream.writable.getWriter();
          await w.write(frame(bytes));
          w.close().catch(() => {});
          return framed(stream.readable.getReader()).next();
        },
        close() {
          wt.close();
        },
      };
    },
  };
}

// A project's place (or a `.zarr`) picked with the File System Access API (Chrome, Edge): the
// browser asks "Let site view files?", which is what happens (the files stay on the computer;
// the page reads them). Open file… uses the plain file chooser instead: no question there.
// Resolves to [{path: "<folder>/<path inside>", file}], or null when the user cancels.
// Browsers without it (Firefox, Safari) use the page's file input instead.
if (window.showDirectoryPicker) {
  window.dspkPickFolder = async () => {
    let root;
    try {
      root = await window.showDirectoryPicker({ mode: "read" });
    } catch {
      return null;
    }
    // Every file, but not hidden folders (.git, .venv…) nor deeper than recordings sit
    // (a Zarr's chunks are a few levels down), and at most MAX files: a large folder
    // (a home, a project) would take minutes to list
    // Names first, then the Files in parallel batches (a File is a handle: nothing is read until
    // a chunk is): an NWB-Zarr of ~20,000 files took minutes one getFile() at a time
    const handles = [];
    const MAX = 200000, DEPTH = 10;
    const walk = async (dir, prefix, depth) => {
      for await (const [name, handle] of dir.entries()) {
        if (handles.length >= MAX) return;
        if (handle.kind === "file") handles.push([`${prefix}/${name}`, handle]);
        else if (!name.startsWith(".") && depth < DEPTH) await walk(handle, `${prefix}/${name}`, depth + 1);
      }
    };
    await walk(root, root.name, 0);
    const out = [];
    for (let i = 0; i < handles.length; i += 512) {
      out.push(...(await Promise.all(handles.slice(i, i + 512).map(async ([path, h]) => ({ path, file: await h.getFile() })))));
    }
    return out;
  };
}
// Something dropped on the page (a recording's `.zarr`, a `.wav`, a `.bin` and its `.meta`): its
// files with their paths, handed to the app (`window.dspkDrop`, set by the app when it starts).
// A drop needs no permission prompt, even for a folder: the user handed the page these files.
// Folders are walked with the entries API (every browser), hidden folders skipped.
{
  const MAX = 200000, DEPTH = 10;
  const hint = document.createElement("div");
  hint.textContent = "Drop to open it in this browser (nothing is uploaded)";
  hint.style.cssText =
    "position:fixed;inset:12px;display:none;place-items:center;border:2px dashed var(--accent);border-radius:12px;" +
    "background:color-mix(in srgb, var(--bg) 85%, transparent);color:var(--fg);font:16px system-ui,sans-serif;z-index:10;pointer-events:none";
  document.body.append(hint);
  const files = (dragged) => [...(dragged?.types ?? [])].includes("Files");
  let depth = 0;
  window.addEventListener("dragenter", (e) => { if (files(e.dataTransfer)) { depth++; hint.style.display = "grid"; } }, true);
  window.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; hint.style.display = "none"; } }, true);
  window.addEventListener("dragover", (e) => { if (files(e.dataTransfer)) e.preventDefault(); }, true);
  window.addEventListener("drop", (e) => {
    if (!files(e.dataTransfer)) return;
    e.preventDefault();
    depth = 0;
    hint.style.display = "none";
    // The entries must be taken now: the drop's list is gone once this handler returns
    const roots = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
    const out = [];
    const fileOf = (entry) => new Promise((ok, fail) => entry.file(ok, fail));
    const children = (dir) => new Promise((ok, fail) => {
      const reader = dir.createReader(), all = [];
      const next = () => reader.readEntries((batch) => (batch.length ? (all.push(...batch), next()) : ok(all)), fail);
      next();
    });
    const walk = async (entry, prefix, level) => {
      if (out.length >= MAX) return;
      const path = prefix ? `${prefix}/${entry.name}` : entry.name;
      if (entry.isFile) out.push({ path, entry });
      else if (entry.isDirectory && !entry.name.startsWith(".") && level < DEPTH) {
        for (const child of await children(entry)) await walk(child, path, level + 1);
      }
    };
    (async () => {
      for (const root of roots) await walk(root, "", 0);
      const picked = [];
      for (let i = 0; i < out.length; i += 512) {
        picked.push(...(await Promise.all(out.slice(i, i + 512).map(async ({ path, entry }) => ({ path, file: await fileOf(entry) })))));
      }
      window.dspkDrop?.(picked);
    })().catch((err) => console.error("drop:", err));
  }, true);
}
