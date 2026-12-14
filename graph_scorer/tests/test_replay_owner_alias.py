"""Actual finalize parity for canonical run replay owners (review N1)."""
import json
import pytest
from test_training_provenance_v2 import _b_fixture


def alias(run):
    replay=run/'replay';physical=run/'replay_data'
    replay.rename(physical)
    replay.symlink_to(physical,target_is_directory=True)


@pytest.mark.parametrize('aliased',[False,True])
@pytest.mark.parametrize('missing',[False,True])
def test_actual_b_finalize_preserves_reset_coverage_through_alias(request,aliased,missing):
    run,replay,finalize=_b_fixture(request)
    if missing:
        path=run/'reset_identities.json';doc=json.loads(path.read_text())
        doc['resets']=[];path.write_text(json.dumps(doc))
    if aliased:alias(run)
    if missing:
        with pytest.raises(ValueError,match='reset identity coverage incomplete'):
            finalize('task_disjoint')
    else:
        result=finalize('task_disjoint')
        assert result['independence']['status']=='verified'
        assert result['independence']['coverage']['replay_roots']==1


@pytest.mark.parametrize('tamper',[None,'x'])
@pytest.mark.parametrize('compression',['none','zlib1'])
def test_real_teacher_import_alias_keeps_owner_and_inventory_tails(request,monkeypatch,tamper,compression):
    import c3_training_provenance as provenance
    from test_training_provenance_v2 import test_actual_teacher_import_and_mutable_cache_pass_c5
    original=provenance.publish_reset_identities
    def publish_then_alias(run,*args,**kwargs):
        result=original(run,*args,**kwargs)
        alias(run)
        return result
    monkeypatch.setattr(provenance,'publish_reset_identities',publish_then_alias)
    # Executes real Replay, teacher import, persisted empty-tail inventory and
    # actual finalize. The tampered teacher must still be rejected by its owner.
    test_actual_teacher_import_and_mutable_cache_pass_c5(compression,request,tamper)
