//! The operations of a core beyond the built-in ones ([`Offers`]): the scripts and the recipes of
//! its folder, and those its program adds.

use std::path::Path;
use std::sync::{Arc, RwLock};

use dspk_pipeline::Node;
use dspk_pipeline::script_info::{ScriptInfo, scan};
use dspk_session::catalog;
use dspk_session::recipe::{RecipeDoc, builtin, library};
use kitchen_services::project::ProjectLayout;

/// The scripts and recipes offered now.
#[derive(Default)]
pub struct Offers(RwLock<Offered>);

#[derive(Default)]
struct Offered {
    scripts: Vec<ScriptInfo>,
    recipes: Vec<RecipeDoc>,
}

impl Offers {
    /// Those of the project in `folder` (`.dspk/ops`, `.dspk/recipes`) and the recipes that come
    /// with dspk.
    pub(crate) fn of(folder: &Path) -> Arc<Self> {
        let project = ProjectLayout::new(folder, crate::APP);
        let (recipes, unread) = library(&project.recipes_dir());
        for why in unread {
            tracing::warn!("recipe not read: {why}");
        }
        let offers = Self::default();
        offers.set(scan(&project.ops_dir()), builtin());
        offers.add(Vec::new(), recipes);
        Arc::new(offers)
    }

    fn set(&self, scripts: Vec<ScriptInfo>, recipes: Vec<RecipeDoc>) {
        *self.0.write().unwrap_or_else(|e| e.into_inner()) = Offered { scripts, recipes };
    }

    /// Adds `scripts` and `recipes`, each in place of the one of its path or name.
    pub(crate) fn add(&self, scripts: Vec<ScriptInfo>, recipes: Vec<RecipeDoc>) {
        let mut now = self.0.write().unwrap_or_else(|e| e.into_inner());
        now.scripts.retain(|s| !scripts.iter().any(|new| new.path == s.path));
        now.recipes.retain(|r| !recipes.iter().any(|new| new.name == r.name));
        now.scripts.extend(scripts);
        now.recipes.extend(recipes);
    }

    /// The scripts that can run.
    pub fn scripts(&self) -> Vec<ScriptInfo> {
        let now = self.0.read().unwrap_or_else(|e| e.into_inner());
        now.scripts.iter().filter(|s| s.usable()).cloned().collect()
    }

    /// The script at `path`, when it is offered and can run.
    pub fn script(&self, path: &Path) -> Option<ScriptInfo> {
        let now = self.0.read().unwrap_or_else(|e| e.into_inner());
        now.scripts.iter().find(|s| s.path == path && s.usable()).cloned()
    }

    /// The recipes.
    pub fn recipes(&self) -> Vec<RecipeDoc> {
        self.0.read().unwrap_or_else(|e| e.into_inner()).recipes.clone()
    }

    /// The recipe `name`.
    pub fn recipe(&self, name: &str) -> Option<RecipeDoc> {
        let now = self.0.read().unwrap_or_else(|e| e.into_inner());
        now.recipes.iter().find(|r| r.name == name).cloned()
    }

    /// The node a new `op` starts from.
    pub(crate) fn template(&self, op: &str) -> Option<Node> {
        catalog::template(op, &self.scripts())
    }
}
