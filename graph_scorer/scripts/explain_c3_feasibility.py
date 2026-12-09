#!/usr/bin/env python3
"""Explain validated delivered frames; accepts optional explicitly bound forecasts."""
import argparse
import json
from pathlib import Path
from graph_scorer.c3.planning.contracts import PlanAction, PlanControl, RequestArm
from graph_scorer.c3.planning.feasibility_tensor import read_record
from graph_scorer.c3.world_model.symbolic_feasibility_explainer import (
    BoundForecast, SymbolicFeasibilityExplainer, frame_from_audit)


def plan_from_dict(row):
    controls=tuple(PlanControl(c['robot_id'],RequestArm(c.get('skill',c.get('arm'))),
        c.get('binding_id',''),c.get('target_id','')) for c in row['controls'])
    return PlanAction(row['plan_id'],(),(),controls=controls)


def explain_record(frame_path, plan_row, *, forecast_rows=(), scores=None):
    batch=read_record(frame_path)
    result=SymbolicFeasibilityExplainer().explain(frame_from_audit(batch.audit),
        plan_from_dict(plan_row),forecasts=[BoundForecast.from_dict(r) for r in forecast_rows],scores=scores)
    result['source_frame']=str(Path(frame_path).resolve())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame',type=Path,required=True)
    parser.add_argument('--plan',type=Path,required=True,help='Exact audited plan_id + controls JSON')
    parser.add_argument('--forecasts',type=Path)
    parser.add_argument('--scores',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=explain_record(args.frame,json.loads(args.plan.read_text()),
        forecast_rows=json.loads(args.forecasts.read_text()) if args.forecasts else (),
        scores=json.loads(args.scores.read_text()) if args.scores else None)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),schema=result['schema'],
        forecast_count=len(result['target_forecasts']),paired_count=len(result['paired_counterfactuals']))))


if __name__=='__main__': main()
