import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
from c3_dreamerv3_habitat_env import HabitatObservedProvider
from c3_nsr_evaluation import LIFT_EXECUTOR, LIFT_AGENT, LIFT_TRAIN, D1_DATA, dev_migration



def test_region_requires_local_clearance_and_connected_portal():
    p = object.__new__(HabitatObservedProvider)
    xyz = np.array([1.45,0.,1.65])
    p.agents={'wheeled':NS(get_state=lambda:NS(position=xyz))}
    p.robot_floor_id={'wheeled':0}
    detail=dict(last_block_reason='floor_or_navmesh',endpoint_gap_m=.224)
    p.route_execution_details={'wheeled':detail}
    p._closed_door_blocks=lambda *args:False
    pf=NS(is_navigable=lambda x:True, nav_mesh_settings=NS(agent_radius=1.),
          snap_point=lambda x:np.array([0.,0.,1.65]),try_step=lambda a,b:b)
    p.sim=NS(pathfinder=pf)
    f=dict(current_floor=0,floor_levels_m=[0.,3.],portal_xz=[0.,1.02],boarding_radius_m=2.75)
    ok=lambda:p._boarding_shortfall('wheeled',f)
    assert ok()
    for key,value in [('last_block_reason','body_clearance'),('last_block_reason','closed_door'),
                      ('endpoint_gap_m',.36)]:
        prior=detail[key]
        detail[key]=value
        assert not ok()
        detail[key]=prior
    p.robot_floor_id['wheeled']=1
    assert not ok()
    p.robot_floor_id['wheeled']=0
    p._closed_door_blocks=lambda *args:True
    assert not ok()
    p._closed_door_blocks=lambda *args:False
    pf.try_step=lambda a,b:a
    assert not ok()
    np.testing.assert_array_equal(xyz,[1.45,0.,1.65])


def test_fixed_model_migration(tmp_path):
    req=dict(steps=2000,seed=20261208,stage='train')
    train=dict(git_sha=LIFT_TRAIN,request=req,method='lift_nsr',suite='dev',phase='smoke')
    (tmp_path/'run_manifest.json').write_text(json.dumps(train))
    ex=dict(scope='dev_engineering_smoke',checkpoint_agent_sha256=LIFT_AGENT)
    inputs=dict(frozen_sha256=D1_DATA)
    old,new=[dict(sources={k:v[i] for k,v in LIFT_EXECUTOR.items()}) for i in (0,1)]
    check=lambda:dev_migration(tmp_path,ex,inputs,old,new)
    assert check()['reason']=='elevator_executor_only'
    inputs['independence']=True
    assert not check()
    inputs['independence']=False
    new['sources']['extra']='changed'
    assert not check()


def test_fixed_pair(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'baselines'))
    from elevator_fixed import compare
    episodes=[dict(index=i,scene_id='s',variant_id='WYY7iVyf5p8:pick_place_cup',
               episode_seed=i,initial_observation_sha256=str(i),task_complete=False,
               steps=1,collision_count=1,energy_wh=1.) for i in range(10)]
    a=dict(episodes=episodes,episode_count=10,checkpoint_id='c',checkpoint_agent_sha256=LIFT_AGENT,
           frozen_sha256=D1_DATA,policy_impl_sha256='p',action_selection='greedy',policy_platform='cuda',
           evaluation_config={},discount_gamma=.997,checkpoint=dict(config_sha256='d'))
    b=dict(a,nsr_audit=dict(dev_migration=dict(reason='elevator_executor_only')),
           episodes=[dict(e,task_complete=True) for e in episodes])
    assert compare(a,b)['delta']['task_complete']==1
    b['episodes'][0]['episode_seed']=11
    with pytest.raises(ValueError):
        compare(a,b)
