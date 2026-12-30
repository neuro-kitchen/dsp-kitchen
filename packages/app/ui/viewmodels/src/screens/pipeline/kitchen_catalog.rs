//! dsp-kitchen's operations for kitchen's Pipeline workspace: the catalog the core answers with
//! too ([`dspk_session::catalog`]), and where an op is explained.

pub use dspk_session::catalog::{
    RECIPES_FAMILY, SCRIPTS_FAMILY, call_line, kitchen_catalog, kitchen_presets, recipe_op, template, types,
};

use super::node_params::{OpLinks, op_links};

/// Where `op` is explained and written.
pub fn help(op: &str) -> Option<OpLinks> {
    template(op, &[]).map(|n| op_links(&n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_op_says_where_it_is_explained() {
        assert!(help("notch").unwrap().docs.ends_with("#notch"));
        assert!(help("notches").is_none());
    }
}
