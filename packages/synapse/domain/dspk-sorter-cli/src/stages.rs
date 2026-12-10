//! Where each parameter belongs, said by the sorter programs in `describe` (so apps group them
//! without a list of their own): its **stage** (Preprocessing, Detection, Clustering, Template
//! matching, Merging, Drift, Run, Other) and, for an on/off parameter that turns a step on, the
//! values it **enables** (`do_bandpass` → `bandpass_low_hz`, `bandpass_high_hz`).

/// The stages, in the order a sort runs them, with the name prefixes that mark them.
pub const STAGES: [(&str, &[&str]); 7] = [
    (
        "Preprocessing",
        &[
            "do_car",
            "do_common_reference",
            "common_reference_",
            "do_bandpass",
            "bandpass_",
            "filter_order",
            "do_notch",
            "notch_",
            "do_whiten",
            "whitening_",
            "invert_sign",
            "artifact_threshold",
            "remove_channel_delays",
            "noise_",
        ],
    ),
    (
        "Detection",
        &[
            "detect_",
            "detection_",
            "th_",
            "nt_ms",
            "nt0min",
            "n_peaks_per_channel",
            "min_n_peaks",
            "ms_before",
            "ms_after",
            "radius_um",
            "scheme",
            "phase1_",
            "snippet_",
            "prototype_peaks",
            "matched_filter_chunks",
            "nskip",
        ],
    ),
    (
        "Clustering",
        &[
            "template_clustering",
            "n_templates",
            "n_pcs",
            "templates_from_data",
            "clustering_",
            "isosplit_",
            "isocut_",
            "min_cluster_size",
            "k_init",
            "npca_",
            "svd_",
            "split_",
            "min_size_split",
            "n_pca_features",
            "features_radius_um",
            "n_svd_",
            "hdbscan_",
            "sparsify_threshold",
            "min_snr",
            "max_jitter_ms",
            "mean_sd_ratio_threshold",
            "max_iterations_per_pass",
            "skip_alignment",
        ],
    ),
    (
        "Template matching",
        &[
            "peeler_",
            "fine_detector_",
            "omp_",
            "template_",
            "max_peels",
            "classifier_",
            "classification_",
            "training_",
            "max_num_snippets_",
            "pca_exact_cap",
        ],
    ),
    (
        "Merging",
        &["global_merge_", "merge_", "final_merge", "duplicate_spike_ms", "min_firing_rate", "remove_spike_outliers"],
    ),
    ("Drift", &["drift_"]),
    ("Run", &["batch_size", "chunk_sec", "seed", "reproducible", "parallel"]),
];

/// The stage of parameter `name` (`Other` when none says it).
pub fn stage_of(name: &str) -> &'static str {
    if name == "nt" {
        return "Detection";
    }
    STAGES.iter().find(|(_, p)| p.iter().any(|p| name.starts_with(p))).map_or("Other", |(s, _)| s)
}

/// For an on/off parameter, the parameters among `names` it turns on: `do_X` and `X_enabled`
/// lead `X_*`; `final_merges` leads `final_merge_*`; `do_whiten` leads `whitening_*`.
pub fn enables<'a>(name: &str, is_switch: bool, names: &[&'a str]) -> Vec<&'a str> {
    if !is_switch {
        return Vec::new();
    }
    let key = name.strip_prefix("do_").or_else(|| name.strip_suffix("_enabled")).unwrap_or(name);
    let mut prefixes = vec![format!("{key}_")];
    match key {
        "final_merges" => prefixes.push("final_merge_".into()),
        "whiten" => prefixes.push("whitening_".into()),
        _ => {}
    }
    if key == name && prefixes.len() == 1 {
        return Vec::new();
    }
    names.iter().copied().filter(|n| *n != name && prefixes.iter().any(|p| n.starts_with(p.as_str()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameters_find_their_stage() {
        assert_eq!(stage_of("do_bandpass"), "Preprocessing");
        assert_eq!(stage_of("th_learned"), "Detection");
        assert_eq!(stage_of("nt"), "Detection");
        assert_eq!(stage_of("drift_smoothing"), "Drift");
        assert_eq!(stage_of("something_new"), "Other");
    }

    #[test]
    fn a_switch_leads_its_values() {
        let names = [
            "do_bandpass",
            "bandpass_low_hz",
            "bandpass_high_hz",
            "do_whiten",
            "whitening_range",
            "final_merges",
            "final_merge_ms",
            "global_merge_enabled",
            "global_merge_threshold",
            "seed",
        ];
        assert_eq!(enables("do_bandpass", true, &names), ["bandpass_low_hz", "bandpass_high_hz"]);
        assert_eq!(enables("do_whiten", true, &names), ["whitening_range"]);
        assert_eq!(enables("final_merges", true, &names), ["final_merge_ms"]);
        assert_eq!(enables("global_merge_enabled", true, &names), ["global_merge_threshold"]);
        assert!(enables("seed", true, &names).is_empty());
        assert!(enables("do_bandpass", false, &names).is_empty());
    }
}
