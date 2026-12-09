"""Protocol association, pending release and menu-quality final review contracts."""
from copy import deepcopy
import json
from pathlib import Path
import re
import shlex
import sys
import numpy as np
import pytest


def protocol_dataset(root, suite='A', condition=None):
    from c3_benchmark_suites import (scheduled_variants, condition_spec, write_json,
                                    digest, file_hash)
    from test_final_review_integration import trajectory
    protocol=root/'protocol';protocol.mkdir()
    for name,count in [('A',10),('B',5)]:
        rows=[dict(scene_id=f'house{i}',task_variants=scheduled_variants(name,f'house{i}',
            [dict(variant_id='find'),dict(variant_id='place')])) for i in range(count)]
        write_json(protocol/f'suite_{name}.json',dict(worker_scenes=rows))
    doc=dict(schema='c3_b1_suite_protocol_v1',
        suites=dict(A=dict(episodes=60),B=dict(episodes=120)),
        files={p.name:file_hash(p) for p in protocol.iterdir()})
    doc['protocol_sha256']=digest(doc)
    write_json(protocol/'protocol.json',doc)
    selected=json.loads((protocol/f'suite_{suite}.json').read_text())
    if suite=='B':
        selected=condition_spec(selected,condition)
    spec=root/'selected.json';write_json(spec,selected)
    dataset=root/'dataset';dataset.mkdir()
    episodes=[]
    for scene in selected['worker_scenes']:
        for v in scene['task_variants']:
            path=dataset/f'episode_{len(episodes)}.npz'
            values=trajectory(1000+len(episodes)*3)
            np.savez_compressed(path,**{k if k=='plan' else 'obs__'+k:a for k,a in values.items()})
            episodes.append(dict(file=path.name,sha256=file_hash(path),
                protocol_episode_id=v['protocol_episode_id'],scene_id=scene['scene_id'],
                variant_id=v['variant_id'],condition_id=v['condition_id'],
                episode_seed=v['reset_seed'],semantic_seed=v['semantic_seed'],
                interaction_failure_seed=v['interaction_failure_seed']))
    manifest=dict(schema='c3_frozen_observed_openloop',seed=20261208,burnin=1,
        max_horizon=20,worker_spec_sha256=file_hash(spec),episodes=episodes)
    manifest['frozen_sha256']=digest(manifest)
    write_json(dataset/'manifest.json',manifest)
    return protocol,dataset,spec


@pytest.mark.parametrize('suite,condition',[('A',None),('B','default'),('B','miss'),
                                           ('B','delay'),('B','interaction_failure')])
def test_audit_view_checks_exact_protocol_then_copies(tmp_path,suite,condition):
    from c3_benchmark_suites import audit_view,file_hash
    protocol,dataset,spec=protocol_dataset(tmp_path,suite,condition)
    before={p.name:file_hash(p) for p in dataset.iterdir()}
    out=tmp_path/'view'
    result=audit_view(dataset,out,protocol)
    assert result['status']=='pending_per_run_finalize'
    assert {p.name:file_hash(p) for p in dataset.iterdir()}==before
    assert all(file_hash(out/name)==value for name,value in before.items())
    identity=json.loads((out/'common_identity.json').read_text())
    assert identity['suite']==suite and identity['condition']==(condition or 'default')
    assert identity['episode_count']==(60 if suite=='A' else 30)
    assert identity['worker_spec_sha256']==file_hash(spec)


@pytest.mark.parametrize('damage',['wrong_spec','missing','duplicate','foreign_id',
                                  'wrong_scene','wrong_seed','wrong_condition','wrong_variant'])
def test_audit_view_rejects_false_association_before_creating_directory(tmp_path,damage):
    from c3_benchmark_suites import audit_view,digest,write_json
    protocol,dataset,_=protocol_dataset(tmp_path,'B','miss')
    path=dataset/'manifest.json';doc=json.loads(path.read_text());doc.pop('frozen_sha256')
    if damage=='wrong_spec':doc['worker_spec_sha256']='0'*64
    elif damage=='missing':doc['episodes'].pop()
    elif damage=='duplicate':doc['episodes'][1]['protocol_episode_id']=doc['episodes'][0]['protocol_episode_id']
    elif damage=='foreign_id':doc['episodes'][0]['protocol_episode_id']='A:foreign:t0:r0:default'
    elif damage=='wrong_scene':doc['episodes'][0]['scene_id']='foreign'
    elif damage=='wrong_seed':doc['episodes'][0]['episode_seed']+=1
    elif damage=='wrong_condition':doc['episodes'][0]['condition_id']='delay'
    else:doc['episodes'][0]['variant_id']='different'
    doc['frozen_sha256']=digest(doc);write_json(path,doc)
    out=tmp_path/'view'
    with pytest.raises(ValueError,match='protocol|quota|assignment'):
        audit_view(dataset,out,protocol)
    assert not out.exists()


def pending_seal(protocol,root):
    """Hash-bound synthetic envelope, never evidence of physical solvability."""
    from c3_benchmark_suites import digest,file_hash,write_json
    doc=dict(schema='c3_b1_prospective_seal_v1',protocol_path=str(protocol),
        protocol_sha256=json.loads((protocol/'protocol.json').read_text())['protocol_sha256'],
        files={str(protocol/'protocol.json'):file_hash(protocol/'protocol.json')},
        status='prospective_protocol_with_actual_physical_evidence')
    doc['seal_sha256']=digest(doc)
    path=root/'seal.json';write_json(path,doc)
    return path


@pytest.mark.parametrize('damage',[None,'formal_ready','task_solvability','protocol','seal'])
def test_pending_release_never_self_promotes_or_rebinds(tmp_path,damage):
    from c3_benchmark_suites import (create_release_qualification,
        verify_release_qualification,digest,write_json,file_hash)
    protocol,_,_=protocol_dataset(tmp_path)
    seal=pending_seal(protocol,tmp_path);out=tmp_path/'qualification.json'
    before={str(p):file_hash(p) for p in [seal,*protocol.iterdir()]}
    result=create_release_qualification(protocol,seal,out)
    assert result['task_solvability']=='pending' and result['formal_ready'] is False
    assert verify_release_qualification(out,protocol,seal)==result
    assert {p:file_hash(p) for p in before}==before
    doc=json.loads(out.read_text())
    if damage=='formal_ready':doc['formal_ready']=True
    elif damage=='task_solvability':doc['task_solvability']='accepted'
    elif damage=='protocol':doc['protocol_sha256']='a'*64
    elif damage=='seal':doc['seal_sha256']='b'*64
    if damage:
        doc.pop('qualification_sha256');doc['qualification_sha256']=digest(doc)
        write_json(out,doc)
        with pytest.raises(ValueError,match='qualification|pending|protocol|seal'):
            verify_release_qualification(out,protocol,seal)
    else:
        with pytest.raises(ValueError,match='solvability.*pending'):
            verify_release_qualification(out,protocol,seal,require_formal=True)


def test_profile_groups_count_overlaps_and_separate_losses():
    from profile_c3_latency_and_menu import menu_coverage,cpu_fixture
    report=menu_coverage(cpu_fixture(),[8,64])
    for name,total,at8,at64 in [('interaction',96,1,3),('joint',231,1,45),('coalition',21,1,3)]:
        group=report['groups'][name]
        assert group['full_count']==group['pruned_count']==total
        assert group['atom_pruning_miss_fraction']==0
        for k,selected in [('8',at8),('64',at64)]:
            row=group['by_k'][k]
            assert row['selected_count']==selected
            assert row['k_pruning_miss_fraction']==pytest.approx((total-selected)/total)
            assert row['full_miss_fraction']==pytest.approx((total-selected)/total)
    report=menu_coverage(cpu_fixture(),[8],max_atoms_per_robot=2)
    for name,total,pruned,selected in [('interaction',96,9,4),('joint',231,6,1),('coalition',21,0,0)]:
        group=report['groups'][name]
        assert (group['full_count'],group['pruned_count'],group['by_k']['8']['selected_count'])==(total,pruned,selected)
        assert group['atom_pruning_miss_fraction']==pytest.approx((total-pruned)/total)
        assert group['by_k']['8']['full_miss_fraction']==pytest.approx((total-selected)/total)
    coalition=report['groups']['coalition']['by_k']['8']
    assert coalition['k_pruning_miss_fraction'] is None
    assert coalition['k_pruning_status']=='empty_denominator'


def test_profile_groups_distinguish_incomplete_and_empty_denominators():
    from profile_c3_latency_and_menu import menu_coverage,cpu_fixture
    from dataclasses import replace
    snapshot=cpu_fixture()
    empty=menu_coverage(replace(snapshot,bindings=()),[8])['groups']
    for group in empty.values():
        assert group['full_count']==group['pruned_count']==0
        assert group['atom_pruning_miss_fraction'] is None
        assert group['atom_pruning_status']=='empty_denominator'
        assert group['by_k']['8']['full_miss_fraction'] is None
    capped=menu_coverage(snapshot,[8],max_candidates=2)['groups']
    for group in capped.values():
        assert group['full_count'] is None
        assert group['atom_pruning_miss_fraction'] is None
        assert group['atom_pruning_status']=='unknown_denominator'
        assert group['by_k']['8']['selected_count'] is None
        assert group['by_k']['8']['full_miss_fraction'] is None


def test_handoff_commands_pass_real_argument_entrypoints(monkeypatch):
    import evaluate_c3_world_model as entry
    handoff=(Path(__file__).resolve().parents[2]/'docs/yingqi/HANDOFF.md').read_text()
    collect=re.search(r'evaluate_c3_world_model.py collect (.*?)\n  "\$L"',handoff,re.S).group(1)
    collect=collect.replace(chr(92)+chr(10),' ')
    seen=[]
    monkeypatch.setattr(entry,'collect',lambda args:seen.append(args))
    monkeypatch.setattr(sys,'argv',['evaluate','collect',*shlex.split(collect)])
    entry.main()
    assert seen[0].episodes==30 and seen[0].burnin==1
    score=re.search(chr(96)+r'evaluate_c3_world_model.py score (.*?)'+chr(96),handoff).group(1)
    def batch_entry(args):
        # Same documented B30 cardinality consumed by the scoring entrypoint.
        assert args.batch_size>0 and 30%args.batch_size==0
    monkeypatch.setattr(entry,'score',batch_entry)
    monkeypatch.setattr(sys,'argv',['evaluate','score',*shlex.split(score)])
    entry.main()


def test_copied_handoff_blocks_stop_at_pending_gate(tmp_path):
    import os
    import subprocess
    from c3_benchmark_suites import create_release_qualification
    protocol,_,_=protocol_dataset(tmp_path)
    directory=tmp_path/'manifests';directory.mkdir()
    seal=pending_seal(protocol,directory)
    target=directory/'b1_physical_seal.json';seal.rename(target)
    create_release_qualification(protocol,target,directory/'b1_release_qualification.json')
    repo=Path(__file__).resolve().parents[2]
    handoff=(repo/'docs/yingqi/HANDOFF.md').read_text()
    blocks=re.findall(chr(96)*3+'bash'+chr(10)+'(.*?)'+chr(96)*3,handoff,re.S)
    blocked=[block for block in blocks if 'check-release' in block]
    assert len(blocked)==2
    for i,block in enumerate(blocked):
        sentinel=tmp_path/f'should_not_run_{i}'
        result=subprocess.run(['bash','-c',block+chr(10)+'touch '+shlex.quote(str(sentinel))],
            cwd=repo,env=dict(os.environ,L=sys.executable,W=str(tmp_path),P=str(protocol)),
            text=True,capture_output=True,timeout=10)
        assert result.returncode!=0 and 'task solvability acceptance pending' in result.stderr
        assert not sentinel.exists()
    assert not (tmp_path/'results').exists()
