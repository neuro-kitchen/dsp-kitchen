//! Each point's nearest centre, shared by k-means and e-means: the original kernels
//! ([`original`]) and the norm identity through matmul ([`norm_identity`]), picked by [`Assign`].

pub(crate) mod norm_identity;
pub(crate) mod original;

use serde::{Deserialize, Serialize};

/// How k-means and e-means find each point's nearest centre ([`crate::cluster::KMeansOptions::assign`],
/// [`crate::cluster::EMeansOptions::assign`]). Both give the same labels up to near-ties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Assign {
    /// [`Self::NormIdentity`] where it was measured faster on cuda and wgpu with the same result
    /// (per algorithm: [`norm_identity::prefers_kmeans`], [`norm_identity::prefers_emeans`]),
    /// else [`Self::Original`]; always [`Self::Original`] while tuned choices are pinned.
    #[default]
    Auto,
    /// One unit per point, `‖x − c‖²` element by element for every centre (`assign/original.rs`).
    Original,
    /// `‖x‖² + ‖c‖² − 2 x·c`, the dots from one matmul per block of points, then an argmin pass
    /// (`assign/norm_identity.rs`). Distances clamped at 0 where a point sits on a centre.
    NormIdentity,
}

impl Assign {
    /// Every variant and its name (`"auto"`, `"original"`, `"norm-identity"`).
    pub const ALL: [(Self, &'static str); 3] =
        [(Self::Auto, "auto"), (Self::Original, "original"), (Self::NormIdentity, "norm-identity")];

    /// The variant's name.
    pub fn name(self) -> &'static str {
        Self::ALL.iter().find(|(v, _)| *v == self).map_or("auto", |(_, n)| n)
    }

    /// Whether to run the norm identity; `auto` is the algorithm's measured rule at this size.
    pub(crate) fn norm_identity(self, auto: bool) -> bool {
        match self {
            Self::Auto => auto && !crate::base::compute::tuned_choices_pinned(),
            Self::Original => false,
            Self::NormIdentity => true,
        }
    }
}

impl std::str::FromStr for Assign {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .find(|(_, n)| *n == s)
            .map(|(v, _)| *v)
            .ok_or_else(|| format!("unknown assignment {s:?}: {}", Self::ALL.map(|(_, n)| n).join(", ")))
    }
}

impl std::fmt::Display for Assign {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assign_names_round_trip() {
        for (way, name) in Assign::ALL {
            assert_eq!(name.parse::<Assign>(), Ok(way));
            assert_eq!(way.to_string(), name);
        }
        assert!("direct".parse::<Assign>().is_err());
    }
}
