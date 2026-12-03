//! The server picker's model: the folders read so far, the one shown, the selection, the history.
//! No window and no network: the view asks for what [`Model::wanted`] names and hands it back.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use dspk_stream::protocol::wire;

/// What an entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Folder,
    Recording,
    Sorting,
    Other,
}

impl Kind {
    pub fn title(self) -> &'static str {
        match self {
            Kind::Folder => "Folder",
            Kind::Recording => "Recording",
            Kind::Sorting => "Sorting",
            Kind::Other => "File",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub kind: Kind,
    /// Bytes (0: not known, as for a folder).
    pub size: u64,
    /// Seconds since 1970 (0: not known).
    pub modified: u64,
}

impl Entry {
    pub fn from_wire(e: &wire::FileEntry) -> Self {
        let kind = match wire::FileKind::try_from(e.kind).unwrap_or(wire::FileKind::Other) {
            wire::FileKind::Directory => Kind::Folder,
            wire::FileKind::Recording => Kind::Recording,
            wire::FileKind::Sorting => Kind::Sorting,
            _ => Kind::Other,
        };
        Self { name: e.name.clone(), kind, size: e.size, modified: e.modified_unix }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Icons,
    List,
    Columns,
}

/// What the footer's menu shows; the rest is grey.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Show {
    All,
    Recordings,
    Sortings,
}

impl Show {
    pub const ALL: [Show; 3] = [Show::All, Show::Recordings, Show::Sortings];

    pub fn title(self) -> &'static str {
        match self {
            Show::All => "Recordings and sortings",
            Show::Recordings => "Recordings",
            Show::Sortings => "Sortings",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortBy {
    Name,
    Date,
    Size,
    Kind,
}

/// `dir/name` (`""` is the server's data root).
pub fn join(dir: &str, name: &str) -> String {
    if dir.is_empty() { name.to_string() } else { format!("{dir}/{name}") }
}

/// The folder `path` is in.
pub fn parent(path: &str) -> Option<&str> {
    (!path.is_empty()).then(|| path.rsplit_once('/').map_or("", |(p, _)| p))
}

/// The name in `dir` that leads to `to`; nothing when `to` is `dir` or not inside it (the columns
/// also show the folder inside the one that is open).
pub fn step_towards(dir: &str, to: &str) -> Option<String> {
    let rest = if dir.is_empty() { to } else { to.strip_prefix(dir)?.strip_prefix('/')? };
    rest.split('/').next().filter(|n| !n.is_empty()).map(str::to_string)
}

/// `dir` and the folders it is in, the root first.
pub fn chain(dir: &str) -> Vec<String> {
    let mut out = vec![dir.to_string()];
    let mut at = dir;
    while let Some(p) = parent(at) {
        out.push(p.to_string());
        at = p;
    }
    out.reverse();
    out
}

#[derive(Clone, Debug)]
pub struct Model {
    pub dir: String,
    /// The name selected in `dir`.
    pub selected: Option<String>,
    pub layout: Layout,
    pub show: Show,
    pub sort: (SortBy, bool),
    pub query: String,
    folders: BTreeMap<String, Result<Vec<Entry>, String>>,
    asked: Vec<String>,
    back: Vec<String>,
    forward: Vec<String>,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            dir: String::new(),
            selected: None,
            layout: Layout::Columns,
            show: Show::All,
            sort: (SortBy::Name, true),
            query: String::new(),
            folders: BTreeMap::new(),
            asked: Vec::new(),
            back: Vec::new(),
            forward: Vec::new(),
        }
    }
}

impl Model {
    /// Whether `e` can be picked (a folder always can).
    pub fn usable(&self, e: &Entry) -> bool {
        match e.kind {
            Kind::Folder => true,
            Kind::Recording => self.show != Show::Sortings,
            Kind::Sorting => self.show != Show::Recordings,
            Kind::Other => false,
        }
    }

    /// The folders the layout shows, left to right.
    pub fn columns(&self) -> Vec<String> {
        if self.layout != Layout::Columns {
            return vec![self.dir.clone()];
        }
        let mut out = chain(&self.dir);
        if let Some(e) = self.entry().filter(|e| e.kind == Kind::Folder) {
            out.push(join(&self.dir, &e.name));
        }
        out
    }

    /// The folders shown and not read yet, each named once.
    pub fn wanted(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        for d in self.columns() {
            if !self.folders.contains_key(&d) && !self.asked.contains(&d) {
                self.asked.push(d.clone());
                out.push(d);
            }
        }
        out
    }

    pub fn arrived(&mut self, dir: &str, answer: Result<Vec<Entry>, String>) {
        self.asked.retain(|d| d != dir);
        self.folders.insert(dir.to_string(), answer);
    }

    /// Reads the folders shown again.
    pub fn reload(&mut self) {
        for d in self.columns() {
            self.folders.remove(&d);
        }
    }

    /// What is in `dir`, as shown (`None`: not read yet).
    pub fn list(&self, dir: &str) -> Option<Result<Vec<Entry>, String>> {
        let all = match self.folders.get(dir)? {
            Ok(all) => all,
            Err(e) => return Some(Err(e.clone())),
        };
        let query = if dir == self.dir { self.query.to_lowercase() } else { String::new() };
        let mut out: Vec<Entry> = all
            .iter()
            // The app's own cache folders
            .filter(|e| !(e.kind == Kind::Folder && (e.name == "cache" || e.name.ends_with(".cache"))))
            .filter(|e| query.is_empty() || e.name.to_lowercase().contains(&query))
            .cloned()
            .collect();
        let (by, up) = self.sort;
        out.sort_by(|a, b| {
            let names = a.name.to_lowercase().cmp(&b.name.to_lowercase());
            let o = match by {
                SortBy::Name => names,
                SortBy::Date => a.modified.cmp(&b.modified).then(names),
                SortBy::Size => a.size.cmp(&b.size).then(names),
                SortBy::Kind => a.kind.title().cmp(b.kind.title()).then(names),
            };
            let folders_first = (b.kind == Kind::Folder).cmp(&(a.kind == Kind::Folder));
            let o: Ordering = if up { o } else { o.reverse() };
            folders_first.then(o)
        });
        Some(Ok(out))
    }

    /// The selected entry.
    pub fn entry(&self) -> Option<Entry> {
        let name = self.selected.as_ref()?;
        self.folders.get(&self.dir)?.as_ref().ok()?.iter().find(|e| &e.name == name).cloned()
    }

    /// The selected entry's path.
    pub fn path(&self) -> Option<String> {
        self.entry().map(|e| join(&self.dir, &e.name))
    }

    fn step(&mut self, dir: &str) {
        self.dir = dir.to_string();
        self.selected = None;
        self.query.clear();
    }

    /// Shows `dir`.
    pub fn go(&mut self, dir: &str) {
        if dir != self.dir {
            self.back.push(self.dir.clone());
            self.forward.clear();
            self.step(dir);
        }
    }

    pub fn can_back(&self) -> bool {
        !self.back.is_empty()
    }

    pub fn can_forward(&self) -> bool {
        !self.forward.is_empty()
    }

    pub fn back(&mut self) {
        if let Some(d) = self.back.pop() {
            self.forward.push(self.dir.clone());
            self.step(&d);
        }
    }

    pub fn forward(&mut self) {
        if let Some(d) = self.forward.pop() {
            self.back.push(self.dir.clone());
            self.step(&d);
        }
    }

    /// Up one folder, the one left selected.
    pub fn up(&mut self) {
        if let Some(p) = parent(&self.dir).map(str::to_string) {
            let left = self.dir.rsplit('/').next().unwrap_or_default().to_string();
            self.go(&p);
            self.selected = Some(left);
        }
    }

    /// Selects `name` of `dir` (one of the columns).
    pub fn pick(&mut self, dir: &str, name: &str) {
        self.go(dir);
        self.selected = Some(name.to_string());
    }

    /// Moves the selection `by` among what can be picked.
    pub fn move_by(&mut self, by: i64) {
        let Some(Ok(list)) = self.list(&self.dir) else { return };
        let list: Vec<&Entry> = list.iter().filter(|e| self.usable(e)).collect();
        let Some(last) = list.len().checked_sub(1) else { return };
        let at = self.selected.as_ref().and_then(|s| list.iter().position(|e| &e.name == s));
        let next = at.map_or(0, |i| (i as i64 + by).clamp(0, last as i64) as usize);
        self.selected = Some(list[next].name.clone());
    }

    /// Selects the first entry whose name starts with `typed` (case ignored).
    pub fn jump(&mut self, typed: &str) {
        let Some(Ok(list)) = self.list(&self.dir) else { return };
        let typed = typed.to_lowercase();
        if let Some(e) = list.iter().find(|e| self.usable(e) && e.name.to_lowercase().starts_with(&typed)) {
            self.selected = Some(e.name.clone());
        }
    }
}

/// `5.2 GB`, `340 kB` (`""`: not known).
pub fn size_text(bytes: u64) -> String {
    if bytes == 0 { String::new() } else { kitchen_shell::picker::human_size(bytes) }
}

/// `2026-12-03`, in UTC (`""`: not known).
pub fn date_text(secs: u64) -> String {
    if secs == 0 {
        return String::new();
    }
    // Days since 1970 to year, month, day (the civil calendar, years from March)
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(name: &str, kind: Kind, size: u64) -> Entry {
        Entry { name: name.into(), kind, size, modified: 0 }
    }

    fn model() -> Model {
        let mut m = Model::default();
        assert_eq!(m.wanted(), vec![""]);
        assert!(m.wanted().is_empty(), "asked once");
        let root = vec![
            e("b.bin", Kind::Recording, 5),
            e("Day", Kind::Folder, 0),
            e("a.bin", Kind::Recording, 9),
            e("x.cache", Kind::Folder, 0),
            e("notes.txt", Kind::Other, 1),
        ];
        m.arrived("", Ok(root));
        m
    }

    fn names(m: &Model, dir: &str) -> Vec<String> {
        m.list(dir).unwrap().unwrap().into_iter().map(|e| e.name).collect()
    }

    #[test]
    fn a_folder_lists_folders_first_and_sorts() {
        let mut m = model();
        assert_eq!(names(&m, ""), ["Day", "a.bin", "b.bin", "notes.txt"]);
        m.sort = (SortBy::Size, false);
        assert_eq!(names(&m, ""), ["Day", "a.bin", "b.bin", "notes.txt"]);
        m.sort = (SortBy::Name, false);
        assert_eq!(names(&m, ""), ["Day", "notes.txt", "b.bin", "a.bin"]);
        m.query = "B.".into();
        assert_eq!(names(&m, ""), ["b.bin"]);
    }

    #[test]
    fn a_selected_folder_opens_the_next_column_and_back_returns() {
        let mut m = model();
        m.pick("", "Day");
        assert_eq!(m.columns(), ["", "Day"]);
        assert_eq!(m.wanted(), vec!["Day"]);
        m.arrived("Day", Ok(vec![e("s.sorting.zarr", Kind::Sorting, 0)]));
        m.pick("Day", "s.sorting.zarr");
        assert_eq!(m.path().as_deref(), Some("Day/s.sorting.zarr"));
        m.back();
        assert_eq!((m.dir.as_str(), m.can_back(), m.can_forward()), ("", false, true));
        m.forward();
        m.up();
        assert_eq!((m.dir.as_str(), m.selected.as_deref()), ("", Some("Day")));
    }

    #[test]
    fn keys_skip_what_cannot_be_picked() {
        let mut m = model();
        m.move_by(1);
        assert_eq!(m.selected.as_deref(), Some("Day"));
        m.move_by(9);
        assert_eq!(m.selected.as_deref(), Some("b.bin"), "not notes.txt");
        m.show = Show::Sortings;
        m.jump("a");
        assert_eq!(m.selected.as_deref(), Some("b.bin"), "recordings are grey");
        m.show = Show::All;
        m.jump("A");
        assert_eq!(m.selected.as_deref(), Some("a.bin"));
    }

    #[test]
    fn a_failed_folder_says_why_and_is_read_again() {
        let mut m = Model::default();
        m.wanted();
        m.arrived("", Err("gone".into()));
        assert_eq!(m.list(""), Some(Err("gone".into())));
        m.reload();
        assert_eq!(m.wanted(), vec![""]);
    }

    #[test]
    fn dates_and_paths_read_as_expected() {
        assert_eq!(date_text(1_796_256_000), "2026-12-03");
        assert_eq!(date_text(951_782_400), "2000-02-29");
        assert_eq!(date_text(0), "");
        assert_eq!(chain("a/b"), ["", "a", "a/b"]);
        assert_eq!((parent("a"), parent("")), (Some(""), None));
    }

    #[test]
    fn a_column_marks_the_folder_that_leads_to_the_open_one() {
        let step = |dir, to| step_towards(dir, to);
        assert_eq!(step("", "a/b").as_deref(), Some("a"));
        assert_eq!(step("a", "a/b/c").as_deref(), Some("b"));
        // The column of a folder inside the open one, the open one itself, and a look-alike name
        assert_eq!(step("zfm", ""), None);
        assert_eq!(step("a", "a"), None);
        assert_eq!(step("a", "ab/c"), None);
        assert_eq!(step("é", "e"), None);
    }
}
