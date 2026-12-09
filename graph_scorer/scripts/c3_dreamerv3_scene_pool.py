"""Resolve the delivered 50-scene curriculum into Habitat worker assignments."""
from __future__ import annotations

import json
import gzip
import hashlib
import math
from pathlib import Path


def _one(paths, label):
    paths = sorted(Path(path).resolve() for path in paths if Path(path).is_file())
    if not paths:
        raise FileNotFoundError(f'{label} is missing')
    return paths[0]


def _elevator(root, scene_id):
    directory = root / 'elevator' / scene_id
    scene = _one(directory.glob('scenes/*.scene_instance.json'), f'{scene_id} scene')
    dataset = _one(directory.glob('*scene_dataset_config.json'), f'{scene_id} dataset config')
    navmeshes = list(directory.glob('**/*.navmesh'))
    preferred = [path for path in navmeshes
                 if 'pre_elevator_exclusion' not in path.name
                 and any(token in path.name for token in ('g1', 'human'))]
    navmesh = _one(preferred or navmeshes, f'{scene_id} navmesh')
    return scene, navmesh, dataset


def _elevator_task_variants(root, scene_id):
    """Build full-floor exploration tasks with two admissible visit orders."""
    directory = root/'elevator'/scene_id
    if scene_id == 'habitat_three_floor_asset':
        metadata = json.loads((directory/'navmesh_metadata.json').read_text())
        levels = [float(value) for value in metadata['metadata']['floor_levels_m']]
        cabin = [float(value) for value in metadata['elevator']['cabin_xz']]
        portal = [float(value) for value in metadata['elevator']['portal_xz']]
        call_xz = [-2.68,-3.56]
        spawn = [portal[0],levels[0],portal[1]]
        # Farthest observed-grid point inside the portal-connected NavMesh
        # component on each floor. The previous markers belonged to unrelated
        # islands, making the corresponding semantic task impossible.
        goals = {1:([-11.21,levels[1],-8.20],'二楼巡检标记'),
                 2:([-11.21,levels[2],-8.20],'三楼巡检标记')}
        # Every SELECT moves one floor. The return route explicitly walks
        # 0 -> 1 -> 2 -> 1 -> 0 instead of jumping 0 -> 2.
        orders = ((1,2),(1,2,1,0))
    elif scene_id == 'g1_simple_two_floor_elevator':
        metadata = json.loads((directory/'elevator_navmesh_exclusion.json').read_text())
        levels = [float(row['floor_y_m']) for row in metadata['floors']]
        cabin, portal = [0.,-.35], [0.,1.02]
        call_xz = [.68,1.02]
        spawn = [1.37,levels[0],1.55]
        goals = {1:([1.37,levels[1],1.55],'二楼巡检标记'),
                 0:([1.37,levels[0],1.55],'一楼返程巡检标记')}
        orders = ((1,),(1,0))
    else:
        return ()
    if len(levels) < 2 or not set(range(1,len(levels))).issubset(goals):
        raise ValueError('verified elevator task must define every non-ground floor')
    facility_id = f'elevator:{scene_id}'
    common = dict(facility_id=facility_id,type='elevator',
        floor_levels_m=levels,cabin_xz=cabin,portal_xz=portal,
        boarding_radius_m=2.75,capacity=3,
        required_occupants=['g1','go2','wheeled'])
    floor_name = lambda floor: ('一楼' if floor == 0 else
        '二楼' if floor == 1 else '三楼' if floor == 2 else f'{floor+1}楼')
    variants = []
    for order in orders:
        subtasks = [dict(id=f'cover_floor{floor}',type='coverage',priority=3,
                         floor=floor,coverage_target_pct=95)
                    for floor in range(len(levels))]
        targets,precedence,instruction_parts = [],[],[]
        previous_task = ''
        current = 0
        inspected = set()
        for leg,destination in enumerate(order):
            step = destination - current
            if step not in (-1, 1):
                raise ValueError('elevator task orders must use adjacent floors')
            call_id=f'call_floor{current}_leg{leg}'
            direction = 'up' if step == 1 else 'down'
            select_id=f'select_{direction}_leg{leg}'
            inspect_id=f'inspect_floor{destination}'
            call_label=f'{floor_name(current)}{("上行" if step == 1 else "下行")}电梯呼叫按钮'
            select_label=f'{floor_name(current)}电梯{("上行" if step == 1 else "下行")}按钮'
            inspect = destination in goals and (
                scene_id != 'habitat_three_floor_asset' or destination not in inspected)
            subtasks.extend([
                {'id':call_id,'type':'manipulate','priority':3,'floor':current,
                 'semantic_goal':{'target_kind':'structure_class','operation':'press',
                                  'quantifier':'any','label':call_label}},
                {'id':select_id,'type':'manipulate','priority':3,'floor':current,
                 'semantic_goal':{'target_kind':'structure_class','operation':'press',
                                  'quantifier':'any','label':select_label}}])
            if previous_task:
                precedence.append([previous_task,call_id])
            precedence.append([call_id,select_id])
            previous_task=select_id
            if inspect:
                goal_position,goal_label=goals[destination]
                subtasks.append({'id':inspect_id,'type':'semantic_search','priority':3,
                    'floor':destination,'semantic_goal':{'target_kind':'object_instance',
                    'operation':'locate','quantifier':'any','label':goal_label}})
                precedence.append([select_id,inspect_id])
                previous_task=inspect_id
                inspected.add(destination)
            targets.extend([
                dict(target_id=f'track:{scene_id}:call:{leg}',kind='button',
                     label=call_label,position_xyz=[call_xz[0],levels[current],call_xz[1]],
                     detection_radius_m=3.,facility=dict(
                         **common,action='call',served_floor=current)),
                dict(target_id=f'track:{scene_id}:select:{leg}:{direction}',kind='button',
                     label=select_label,position_xyz=[portal[0],levels[current],portal[1]],
                     detection_radius_m=3.,facility=dict(
                         **common,action='select',served_floor=current,
                         floor_step=step,
                         minimum_departure_coverage_pct=95.))])
            if inspect:
                targets.append(dict(target_id=f'track:{scene_id}:goal:{destination}',
                    kind='receptacle',label=goal_label,position_xyz=goal_position,
                    detection_radius_m=1.8))
            instruction_parts.append(
                f'按{call_label}和{select_label}前往{floor_name(destination)}'
                + (f'并找到{goal_label}' if inspect else ''))
            current=destination
        subtasks.append({'id':'maintain_team_link','type':'comm_relay','priority':2})
        taskir={'schema_version':'taskir_v3','preference':{'profile':'success_first'},
                'risk_attitude':'mean','subtasks':subtasks,'precedence':precedence}
        order_name='_'.join(map(str,order))
        variants.append(dict(
            variant_id=f'{scene_id}:team:all_floors_{order_name}',
            instruction=('探索全部楼层且每层覆盖率达到95%；'+'；'.join(instruction_parts)
                         +'；完成全部巡检任务，尽可能减少步数并保持团队通信连接'),
            taskir=taskir,skill_targets=targets,spawn_center_xyz=spawn))
    return tuple(variants)


def _replicacad(root, scene_id):
    dataset_root = (root / '../ReplicaCAD_dataset').resolve()
    scene = dataset_root / 'configs/scenes' / f'{scene_id}.scene_instance.json'
    navmesh = dataset_root / 'navmeshes' / f'{scene_id}.navmesh'
    dataset = dataset_root / 'replicaCAD.scene_dataset_config.json'
    for path in (scene, navmesh, dataset):
        if not path.is_file():
            raise FileNotFoundError(path)
    return scene.resolve(), navmesh.resolve(), dataset.resolve()


def _replicacad_door_task(scene_id):
    """Open one real ReplicaCAD door before inspecting the region behind it."""
    door_label = '房间门'
    goal_label = '门后巡检标记'
    taskir = {
        'schema_version':'taskir_v3','preference':{'profile':'success_first'},
        'risk_attitude':'mean','subtasks':[
            {'id':'cover_building','type':'coverage','priority':2,
             'coverage_target_pct':95},
            {'id':'open_shared_door','type':'manipulate','priority':3,
             'semantic_goal':{'target_kind':'structure_class','operation':'open',
                              'quantifier':'any','label':door_label}},
            {'id':'inspect_behind_door','type':'semantic_search','priority':3,
             'semantic_goal':{'target_kind':'structure_class','operation':'locate',
                              'quantifier':'any','label':goal_label}},
            {'id':'maintain_team_link','type':'comm_relay','priority':2}],
        'precedence':[['open_shared_door','inspect_behind_door']]}
    return dict(instruction=(f'打开{door_label}，让轮式车通过并到达{goal_label}；'
                             '探索全部可达区域且覆盖率达到95%，尽可能减少步数并保持团队通信连接'),
                taskir=taskir,
        spawn_center_xyz=[-.35,.1,-1.4],skill_targets=[
            dict(target_id=f'track:{scene_id}:door2',kind='door',label=door_label,
                 # Base interaction anchor on the near side of the physical
                 # gate. The handle pose remains inside the atomic OPEN skill.
                 position_xyz=[-.35,.1,-2.0],detection_radius_m=3.,
                 physical=dict(articulated_template='door2',joint_position_offset=0,
                               open_joint_position=-1.7,closed_joint_position=0.,
                               gate_axis='z',gate_coordinate=-2.65,
                               gate_span_axis='x',gate_span=[-1.4,.7])),
            dict(target_id=f'track:{scene_id}:behind_door',kind='receptacle',
                 label=goal_label,position_xyz=[-.35,.1,-4.1],
                 detection_radius_m=3.,
                 completion_robot_id='wheeled',completion_radius_m=.8,
                 requires_open_target_id=f'track:{scene_id}:door2')])


def _mp3d(root, scene_id):
    directory = root / 'interactive_objects_mp3d_ycb/mp3d' / scene_id
    sanitized = directory / f'{scene_id}.habitat_geometry_only.glb'
    scene = sanitized if sanitized.is_file() else directory / f'{scene_id}.glb'
    navmesh = directory / f'{scene_id}.navmesh'
    for path in (scene, navmesh):
        if not path.is_file():
            raise FileNotFoundError(path)
    return scene.resolve(), navmesh.resolve(), None


def _mp3d_pick_place(root, scene_id, *, screening_path=None):
    """Build an observed high-level pick/place episode from delivered metadata."""
    path = root / 'interactive_objects_mp3d_ycb/mp3d_episodes.json.gz'
    if not path.is_file():
        raise FileNotFoundError(path)
    screening_file = (Path(screening_path) if screening_path is not None
                      else Path(__file__).with_name(
                          'c3_mp3d_body_reachable_pairs.json'))
    screening = json.loads(screening_file.read_text())
    if (screening.get('schema') != 'c3_mp3d_body_reachable_pairs_v1'
            or hashlib.sha256(path.read_bytes()).hexdigest()
                != screening.get('episode_dataset_sha256')):
        raise ValueError('MP3D body-reachability screening does not match episode data')
    if scene_id not in screening['scenes']:
        raise ValueError(f'MP3D body-reachability screening missing scene: {scene_id}')
    selected = screening['scenes'][scene_id]
    with gzip.open(path,'rt') as stream:
        episodes = json.load(stream)['episodes']
    matches = []
    for episode in episodes:
        if f'/{scene_id}/' not in str(episode.get('scene_id','')):
            continue
        cups = [row for row in episode.get('rigid_objs',())
                if 'cup' in str(row[0]).lower() or 'mug' in str(row[0]).lower()]
        goals = list(episode.get('goal_receptacles',()))
        if cups and goals:
            for cup in cups:
                for goal in goals:
                    cup_y = float(cup[1][1][3])
                    cup_xz = (float(cup[1][0][3]),float(cup[1][2][3]))
                    goal_xz = (float(goal[1][0][3]),float(goal[1][2][3]))
                    planar_distance = math.dist(cup_xz,goal_xz)
                    vertical_delta = abs(float(goal[1][1][3])-cup_y)
                    matches.append((vertical_delta > 1.,planar_distance,vertical_delta,
                                    int(episode['episode_id']),cup,goal))
    if not matches:
        raise ValueError(f'no cup pick/place episode for MP3D scene: {scene_id}')
    if selected is None:
        # No G1-body-reachable same-floor pair exists in this scene. Keep a
        # locate-only cup; never schedule an unsatisfiable PICK/PLACE variant.
        _, planar_distance, _, episode_id, cup, goal = min(matches)
    else:
        qualified = [row for row in matches
                     if row[3] == selected['episode_id']
                     and str(row[4][0]) == selected['cup_handle']
                     and str(row[5][0]) == selected['receptacle_handle']
                     and not row[0]]
        if len(qualified) != 1:
            raise ValueError(f'MP3D screened pair not found exactly once: {scene_id}')
        _, planar_distance, _, episode_id, cup, goal = qualified[0]
    point = lambda matrix:[float(matrix[0][3]),float(matrix[1][3]),float(matrix[2][3])]
    handle = str(goal[0]).lower()
    receptacle_label = ('篮子' if 'basket' in handle else
                        '柜子' if 'cabinet' in handle else
                        '桌子' if 'table' in handle else '容器')
    placement = f'放进{receptacle_label}' if receptacle_label in ('篮子','柜子') else f'放到{receptacle_label}上'
    cup_id = f'track:{scene_id}:cup'
    goal_id = f'track:{scene_id}:receptacle'
    taskir = {
        'schema_version':'taskir_v3','preference':{'profile':'success_first'},
        'risk_attitude':'mean','subtasks':[
            {'id':'cover_building','type':'coverage','priority':2,
             'coverage_target_pct':95},
            {'id':'pick_cup','type':'manipulate','priority':3,'semantic_goal':{
                'target_kind':'object_instance','operation':'pick','quantifier':'any','label':'杯子'}},
            {'id':'place_cup','type':'manipulate','priority':3,'semantic_goal':{
                'target_kind':'object_instance','operation':'place','quantifier':'any',
                'label':receptacle_label}},
            {'id':'maintain_team_link','type':'comm_relay','priority':2}],
        'precedence':[['pick_cup','place_cup']]}
    return dict(instruction=(f'把杯子{placement}；探索全部可达区域且覆盖率达到95%，'
                             '尽可能减少步数并保持团队通信连接'),taskir=taskir,
                spawn_center_xyz=point(cup[1]),
                skill_targets=[
                    dict(target_id=cup_id,kind='object',label='杯子',
                         position_xyz=point(cup[1]),detection_radius_m=2.),
                    dict(target_id=goal_id,kind='receptacle',label=receptacle_label,
                         position_xyz=point(goal[1]),detection_radius_m=3.)],
                source_episode_id=episode_id,source_object_config=str(cup[0]),
                source_receptacle_handle=str(goal[0]),
                source_receptacle_planar_distance_m=planar_distance,
                source_receptacle_vertical_delta_m=abs(point(goal[1])[1]-point(cup[1])[1]),
                source_body_reachable=selected is not None)


def _mp3d_task_variants(root, scene_id, *, screening_path=None):
    """Alternate search and manipulation objectives over the same true cup."""
    pick_place = _mp3d_pick_place(root,scene_id,screening_path=screening_path)
    body_reachable = pick_place['source_body_reachable']
    pick_place['variant_id'] = f'{scene_id}:pick_place_cup'
    cup_target = next(row for row in pick_place['skill_targets']
                      if row['kind'] == 'object')
    locate = dict(
        variant_id=f'{scene_id}:explore_and_find_cup',
        instruction=('探索当前建筑并找到杯子；任务期间保持团队通信连接，'
                     '优先保证任务成功并缩短完成时间'),
        taskir={
            'schema_version':'taskir_v3','preference':{'profile':'success_first'},
            'risk_attitude':'mean','subtasks':[
                {'id':'cover_building','type':'coverage','priority':2,
                 'coverage_target_pct':95},
                {'id':'find_cup','type':'semantic_search','priority':3,
                 'semantic_goal':{'target_kind':'object_instance','operation':'locate',
                                  'quantifier':'any','label':'杯子'}},
                {'id':'maintain_team_link','type':'comm_relay','priority':2}],
            'precedence':[]},
        # Do not spawn on the answer for a search task. Habitat selects a real
        # navigable start while the noisy semantic teacher retains the exact
        # cup pose internally until it is actually approached.
        spawn_center_xyz=None,
        skill_targets=[dict(cup_target)])
    return (locate,pick_place) if body_reachable else (locate,)


def _autonomous_exploration_task():
    return dict(
        instruction=('探索全部可达区域且覆盖率达到95%，尽可能减少步数，'
                     '同时保持团队通信连接'),
        taskir={
            'schema_version':'taskir_v3','preference':{'profile':'coverage_first'},
            'risk_attitude':'mean','subtasks':[
                {'id':'cover_building','type':'coverage','priority':3,
                 'coverage_target_pct':95},
                {'id':'maintain_team_link','type':'comm_relay','priority':2}],
            'precedence':[]})


def load_scene_pool(manifest_path):
    """Return a category-round-robin pool with verified loadable scene files."""
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    categories = manifest.get('categories')
    if not isinstance(categories, list) or not categories:
        raise ValueError('scene manifest categories must be a nonempty list')
    root = path.parent
    resolved = []
    declared_total = 0
    for category in categories:
        name = str(category['name'])
        scenes = category.get('scenes', [])
        if int(category.get('count', -1)) != len(scenes):
            raise ValueError(f'scene manifest count mismatch for {name}')
        declared_total += len(scenes)
        rows = []
        for value in scenes:
            scene_id = str(value['id'] if isinstance(value, dict) else value)
            if name == 'elevator_multifloor':
                scene, navmesh, dataset = _elevator(root, scene_id)
            elif name in ('openable_doors', 'general_physical'):
                scene, navmesh, dataset = _replicacad(root, scene_id)
            elif name == 'interactive_objects_cups':
                scene, navmesh, dataset = _mp3d(root, scene_id)
            else:
                raise ValueError(f'unsupported scene category: {name}')
            row = dict(scene_id=scene_id, scene_category=name,
                       interaction=str(category.get('interaction', '')),
                       scene=str(scene), navmesh=str(navmesh))
            if dataset is not None:
                row['scene_dataset_config'] = str(dataset)
            if name == 'elevator_multifloor':
                variants = _elevator_task_variants(root,scene_id)
                if variants:
                    row.update(variants[0])
                    row['task_variants'] = list(variants)
                else:
                    row.update(_autonomous_exploration_task())
            if name == 'openable_doors':
                row.update(_replicacad_door_task(scene_id))
            if name == 'interactive_objects_cups':
                variants = _mp3d_task_variants(root,scene_id)
                row.update(variants[0])
                row['task_variants'] = list(variants)
            if name == 'general_physical':
                row.update(_autonomous_exploration_task())
            row['program_contract_version'] = 'c3_generated_task_program_v2'
            for variant in row.get('task_variants', ()):
                variant['program_contract_version'] = 'c3_generated_task_program_v2'
            rows.append(row)
        resolved.append(rows)
    if int(manifest.get('total_scenes', -1)) != declared_total:
        raise ValueError('scene manifest total_scenes does not match categories')
    # Interleave categories so an 8-worker run does not consume one category only.
    pool = []
    for offset in range(max(map(len, resolved))):
        pool.extend(rows[offset] for rows in resolved if offset < len(rows))
    identities = [row['scene_id'] for row in pool]
    if len(set(identities)) != len(identities):
        raise ValueError('scene manifest contains duplicate scene ids')
    return pool
