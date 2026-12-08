"""Analytic/synthetic test fixtures only; none are Gazebo performance data."""
import csv
import json
import math

import numpy as np
import pytest

from sta_controller.experiments import (PACKAGE_SOURCE, aggregate_cost, audit_run,
                                        read_csv, recovery_metrics, rms, scenario_cost)
from sta_controller.simulation_model import BASELINE_GAINS, read_config


def test_time_weighted_rmse_uses_irregular_intervals():
    assert rms([1,2,3],[0,.5,2]) == pytest.approx(math.sqrt(5.5))


def test_normalized_objective_and_worst_case_aggregation():
    config=read_config(PACKAGE_SOURCE)
    metrics={'result':'completed','true_position_rmse':.1,'true_heading_rmse':.2,
             'oscillation_index':.2,'velocity_saturation_percent':10.,'rate_limiting_percent':20.}
    assert scenario_cost(metrics,config)==pytest.approx(1.33)
    metrics['result']='failed'
    assert scenario_cost(metrics,config)==pytest.approx(101.33)
    runs=[{'result':'completed','true_position_rmse':v,'true_heading_rmse':0.} for v in (.1,.2)]
    assert aggregate_cost(runs,config)==pytest.approx(1.75)


def test_delayed_true_recovery_is_not_estimated_recovery():
    t=np.arange(0,10.1,.1)
    data=np.zeros(len(t),dtype=[('elapsed',float)]);data['elapsed']=t
    true=np.where((t>=2)&(t<5),.1,.005);estimated=np.full(len(t),.005)
    result=recovery_metrics({'physical':{'blower':{'enabled':True,'start':2.,'duration':2.}}},data,true,estimated)
    assert result['true_recovery_seconds']==pytest.approx(1.)
    assert result['estimated_recovery_seconds']==pytest.approx(0.)


def test_biased_true_tracking_does_not_count_as_absolute_recovery():
    t=np.arange(0,10.1,.1)
    data=np.zeros(len(t),dtype=[('elapsed',float)]);data['elapsed']=t
    error=np.where((t>=2)&(t<4),.2,.08)
    result=recovery_metrics({'physical':{'blower':{'enabled':True,'start':2.,'duration':2.}}},data,error,error*0)
    assert result['true_recovery_seconds'] is None
    assert result['true_return_to_pre_band_seconds']==pytest.approx(0.)
    assert result['true_recovery_threshold_m']==.02


def test_empty_telemetry_is_missing_not_zero_error(tmp_path):
    path=tmp_path/'empty.csv';path.write_text('sim_time,x,y\n')
    assert read_csv(path) is None


def synthetic_perfect_tracking_log(directory):
    """A short ideal straight reference, used only to test the audit checker."""
    from sta_controller.turtlebot3_controller import CSV_FIELDS, DEFAULTS
    parameters=dict(DEFAULTS)
    (directory/'scenario.json').write_text(json.dumps({'gains':BASELINE_GAINS}))
    (directory/'encoder_origin.json').write_text(json.dumps({'source':'joint positions only'}))
    (directory/'sta_synthetic.json').write_text(json.dumps({'parameters':parameters}))
    with (directory/'sta_synthetic.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=CSV_FIELDS);writer.writeheader()
        for index in range(3):
            row=dict.fromkeys(CSV_FIELDS,0.)
            row.update(sim_time=1+index*.033,elapsed=index*.033,dt=.033,
                       xd=index*.0033,x=index*.0033,v_ref=.1,v_raw=.1,v_cmd=.1)
            writer.writerow(row)
    (directory/'aligned_tracking.csv').write_text('sim_time,true_error\n1.0,0\n1.033,0\n1.066,0\n')
    (directory/'metrics.json').write_text(json.dumps({'true_position_rmse':0.}))


def test_audit_detects_incorrect_loaded_gain(tmp_path):
    synthetic_perfect_tracking_log(tmp_path)
    assert audit_run(tmp_path)['passed']
    metadata=json.loads((tmp_path/'scenario.json').read_text());metadata['gains']['k11']=.19
    (tmp_path/'scenario.json').write_text(json.dumps(metadata))
    result=audit_run(tmp_path)
    assert not result['passed']
    assert not result['checks']['requested_gains_loaded']


def test_audit_detects_nonfinite_control_log(tmp_path):
    synthetic_perfect_tracking_log(tmp_path)
    path=tmp_path/'sta_synthetic.csv'
    rows=list(csv.DictReader(path.open()));rows[1]['z1']='nan'
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=audit_run(tmp_path)
    assert not result['passed'] and not result['checks']['finite_data']
