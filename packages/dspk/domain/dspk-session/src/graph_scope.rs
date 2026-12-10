//! The part of a session's graph that belongs to one recording: what the Pipeline shows while
//! that recording is open. Nodes are grouped by connection (a chain and everything joined to
//! it); a group with a source of the recording is shown, a group whose sources are all other
//! recordings' is kept aside (unchanged, merged back when the shown part is edited), and a group
//! with no source (just added) is shown.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::graph::{GraphDoc, NodeKind};

/// (shown, kept aside) for `recording`.
pub fn split(graph: &GraphDoc, recording: &Path) -> (GraphDoc, GraphDoc) {
    let index: HashMap<&str, usize> = graph.nodes.iter().enumerate().map(|(i, n)| (n.id.as_str(), i)).collect();
    // Groups by connection (union-find over the edges)
    let mut parent: Vec<usize> = (0..graph.nodes.len()).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for e in &graph.edges {
        if let (Some(&a), Some(&b)) = (index.get(e.from.as_str()), index.get(e.to.as_str())) {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            parent[ra] = rb;
        }
    }
    // A group is aside when it has sources and none is this recording's
    let (mut ours, mut sourced) = (HashSet::new(), HashSet::new());
    for (i, n) in graph.nodes.iter().enumerate() {
        if let NodeKind::Source { recording: r } = &n.kind {
            let g = root(&mut parent, i);
            sourced.insert(g);
            if r.path == recording {
                ours.insert(g);
            }
        }
    }
    let aside: HashSet<String> = (0..graph.nodes.len())
        .filter(|&i| {
            let g = root(&mut parent, i);
            sourced.contains(&g) && !ours.contains(&g)
        })
        .map(|i| graph.nodes[i].id.clone())
        .collect();
    let part = |keep: bool| GraphDoc {
        nodes: graph.nodes.iter().filter(|n| aside.contains(&n.id) != keep).cloned().collect(),
        edges: graph.edges.iter().filter(|e| aside.contains(&e.from) != keep).cloned().collect(),
    };
    (part(true), part(false))
}

/// `shown` (edited) with `aside` back in: the whole session graph.
pub fn merge(mut shown: GraphDoc, aside: &GraphDoc) -> GraphDoc {
    let have: HashSet<String> = shown.nodes.iter().map(|n| n.id.clone()).collect();
    shown.nodes.extend(aside.nodes.iter().filter(|n| !have.contains(&n.id)).cloned());
    shown.edges.extend(aside.edges.iter().cloned());
    shown
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::graph::{EdgeDoc, GraphNode};
    use crate::session::RecordingRef;

    fn source(id: &str, path: &str) -> GraphNode {
        GraphNode {
            id: id.into(),
            x: 0.0,
            y: 0.0,
            kind: NodeKind::Source {
                recording: RecordingRef {
                    path: PathBuf::from(path),
                    source: None,
                    channels: None,
                    start_sec: None,
                    end_sec: None,
                },
            },
        }
    }

    fn graph() -> GraphDoc {
        let mut g = GraphDoc::default();
        g.nodes = vec![source("s1", "/a.bin"), source("s2", "/b.bin")];
        // A node after each source (its kind does not matter to the split)
        let mut op1 = g.nodes[0].clone();
        op1.id = "f1".into();
        let mut op2 = g.nodes[1].clone();
        op2.id = "f2".into();
        g.nodes.extend([op1, op2]);
        g.edges = vec![EdgeDoc { from: "s1".into(), to: "f1".into() }, EdgeDoc { from: "s2".into(), to: "f2".into() }];
        g
    }

    #[test]
    fn only_the_open_recordings_chains_are_shown() {
        let g = graph();
        let (shown, aside) = split(&g, Path::new("/a.bin"));
        let ids = |g: &GraphDoc| g.nodes.iter().map(|n| n.id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&shown), ["s1", "f1"]);
        assert_eq!(ids(&aside), ["s2", "f2"]);
        assert_eq!(shown.edges.len() + aside.edges.len(), 2);
        let back = merge(shown, &aside);
        assert_eq!(back.nodes.len(), 4);
        assert_eq!(back.edges.len(), 2);
    }
}
