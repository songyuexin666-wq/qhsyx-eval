"""Actual raw_graph ABI, independent C6 switches and delivered frame matching."""
import numpy as np
import pytest
from test_world_model_observations import setup
from graph_scorer.c3.world_model.raw_graph import RawGraphFeatures
from graph_scorer.c3.world_model.dynamic_semantic_kb import DynamicSemanticKB,KB_SCHEMA
from graph_scorer.c3.world_model.nsr_delivered import delivered_frame
from graph_scorer.c3.planning.feasibility_contract import Boundary


@pytest.mark.parametrize('history,topology,adaptive',[(False,False,False),(False,True,False),(True,False,False),(True,True,False),(True,True,True)])
def test_raw_graph_extension_is_optin_and_independent_of_c6(setup,history,topology,adaptive):
    _,_,make=setup
    boundary,_,decision=make(1.)
    snapshot=decision.planning_snapshot
    frame=delivered_frame(snapshot,Boundary('scene:episode',0,snapshot.snapshot_id,snapshot.revision),
        robot_ids=tuple(boundary.metadata['robot_ids']),telemetry={},robot_manifest={},
        compiler_receipt=None,delivered_tracks=[],skill_state={},information_cutoff=1.)
    opts=dict(include_history=history,include_topology=topology,adaptive_history_enabled=adaptive)
    old=RawGraphFeatures(**opts)(boundary,decision)
    encoder=RawGraphFeatures(**opts,kb_enabled=True)
    kb=DynamicSemanticKB();kb.reset('scene:episode')
    current=encoder(boundary,decision,kb=kb,condition_frame=frame)
    assert set(current)==set(old)|{'kb_reliability','kb_reliability_valid'}
    for key,value in old.items():np.testing.assert_array_equal(current[key],value)
    assert current['kb_reliability'].shape==(128,3,10,7)
    assert not current['kb_reliability_valid'].any()
    manifest=encoder.extension_manifest()
    assert manifest['schema']==KB_SCHEMA and manifest['kb_enabled']
    assert (manifest['include_history'],manifest['include_topology'],manifest['adaptive_history_enabled'])==(history,topology,adaptive)
    with pytest.raises(ValueError,match='current delivered'):encoder(boundary,decision,kb=kb)
