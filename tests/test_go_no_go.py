from global_prior.go_no_go import assess_go_no_go, assess_pivot_conditions


def test_unknown_evidence_never_claims_a_pass() -> None:
    result = assess_go_no_go({})
    assert all(gate.status == "unknown" for gate in result.values())


def test_criteria_policies_match_section_26() -> None:
    evidence = {
        "geosvr_reproduced_one_scene": True,
        "voxel_states_exported": True,
        "shared_grid_aggregation_correct": True,
        "one_scene_overfit_succeeds": True,
        "clean_improved_scene_count": 0,
        "corruption_robustness_consistent": True,
        "ambiguous_regions_improve_with_clean_preserved": False,
    }
    result = assess_go_no_go(evidence)
    assert result["july16"].status == "pass"
    assert result["july20"].status == "pass"
    assert result["july18"].status == "unknown"


def test_pivot_conditions_distinguish_trigger_continue_and_unknown() -> None:
    assert assess_pivot_conditions({}).decision == "unknown"
    continue_evidence = {
        "exporter_integration_days": 3,
        "global_beats_local_heldout_masks": True,
        "corrections_consistently_oversmooth": False,
        "heldout_scene_generalization": True,
        "prior_inference_too_expensive": False,
    }
    assert assess_pivot_conditions(continue_evidence).decision == "continue"
    continue_evidence["corrections_consistently_oversmooth"] = True
    assert assess_pivot_conditions(continue_evidence).decision == "pivot"
