from types import SimpleNamespace
from fizgig.web import memory_benchmark as m

def test_matched_settings_and_flags(tmp_path):
    c=m.settings('test',str(tmp_path),{'OPTIMIZER_ARGS':'chunk_memory_mib=128','SEED':'42','VALIDATION_HOLDOUT':True})
    assert len(c)==5 and len({v['LORA_OUTPUT_DIR'] for v in c})==5
    exclude={'__geometry_compare','LORA_NAME','LORA_OUTPUT_DIR','OPTIMIZER_ARGS'}
    assert all({k:v for k,v in x.items() if k not in exclude}=={k:v for k,v in c[0].items() if k not in exclude} for x in c)
    for x in c:
        assert [a for a in x["OPTIMIZER_ARGS"].split() if a.startswith("chunk_memory_mib=")]==["chunk_memory_mib=192"]
        cmd=['python','--compile_blocks','auto','--no-send_only_swap','--gradient_checkpointing','auto','--batch_size_auto']
        m.apply_flags(cmd,x['__geometry_compare'])
        assert cmd.count('--compile_blocks')==1 and cmd[cmd.index('--compile_blocks')+1]=='off'
        assert '--no-send_only_swap' not in cmd and '--batch_size_auto' not in cmd and '--send_only_force' in cmd
        assert 'geometry_feasibility_steps=20' in cmd and 'geometry_memory_phase=peaks' in cmd
        assert ('geometry_activation_mib=512' in cmd)==(x['__geometry_compare']=='memory-activation-sync')

def test_report_requires_actual_intervention():
    raw='[geometry-memory-config] {"offloader":"LoRAStreamOffloader","activation_mib":512}\n'
    raw+='[geometry-memory-state] {"step":1,"optimizer_state":100,"state_by_dtype":{"torch.float32":100},"activation":{"accepted":3,"live":0,"peak":512,"cap":512}}\n'
    for phase in ('forward','backward','optimizer'):
        raw+='[geometry-memory] {"step":1,"phase":"'+phase+'","ok":true,"peak_bytes":[10,20]}\n'
    r=m.parse_memory_log(raw);r['feasibility']={'updates':1}
    assert m.verify_memory_run('memory-activation-sync',r) is None
    assert m.verify_memory_run('memory-bf16',r)
    r['memory_states'][0]['activation']['accepted']=0
    assert m.verify_memory_run('memory-activation-sync',r)
    assert r['memory_phase_peaks_bytes']['backward']==[10,20]

def test_paired_queue_preserves_feasibility_and_requires_trace(tmp_path):
    common={'OPTIMIZER_ARGS':'chunk_memory_mib=128','SEED':'42','VALIDATION_HOLDOUT':True}
    c=m.settings('test',str(tmp_path),common,paired=True)
    assert [v['__geometry_compare'] for v in c]==[v[0] for v in m.PAIR_CASES]
    assert len(c)==6 and c[0]['OPTIMIZER_ARGS']==c[1]['OPTIMIZER_ARGS']
    for v in c:
        cmd=['python']
        m.apply_flags(cmd,v['__geometry_compare'])
        assert 'geometry_memory_pair='+v['__geometry_compare'] in cmd
        assert 'chunk_memory_mib=192' in v['OPTIMIZER_ARGS']
    raw='[geometry-memory-config] {"offloader":"LoRAStreamOffloader","activation_mib":0}\n'
    raw+='[geometry-memory-state] {"step":1,"optimizer_state":100,"state_by_dtype":{"torch.float32":100}}\n'
    for phase in ('forward','backward','optimizer'):
        raw+='[geometry-memory] {"step":1,"phase":"'+phase+'","ok":true,"peak_bytes":[10,20]}\n'
    r=m.parse_memory_log(raw);r['feasibility']={'updates':1}
    assert m.verify_memory_run('pair-fp32-control',r)=='Incomplete paired correctness trace.'
    raw+='[geometry-pair-step] {"step":1,"input_sha256":"x","metrics":{"a":{}}}\n'
    raw+='[geometry-pair-complete] {"initial_sha256":"y","modules":1,"sample":["a"],"horizons":[1],"expected_steps":1}\n'
    r=m.parse_memory_log(raw);r['feasibility']={'updates':1}
    assert m.verify_memory_run('pair-fp32-control',r) is None


def test_async_queue_isolated_and_requires_real_transfers():
    configs = m.settings('g','out',{'OPTIMIZER_ARGS':'x=1'},async_test=True)
    assert [c['__geometry_compare'] for c in configs] == [
        'pair-fp32-control','pair-fp32-repeat','pair-activation-sync','pair-activation-async']
    assert len({c['OPTIMIZER_ARGS'] for c in configs}) == 1
    for c in configs:
        cmd = []
        m.apply_flags(cmd,c['__geometry_compare'])
        assert ('geometry_activation_mode=async' in cmd) == (c['__geometry_compare']=='pair-activation-async')
    cfg = dict(offloader='LoRAStreamOffloader',activation_mib=512,activation_mode='async',
               activation_preflight={'passed':True})
    state = dict(step=1,state_by_dtype={'torch.float32':10},optimizer_state=10,
                 activation=dict(live=0,cap=512,peak=512,accepted=2,d2h_bytes=512,h2d_bytes=512,restores=2))
    run = dict(memory_config=[cfg],memory_phases=[dict(phase=p,step=1,ok=True,peak_bytes=[1,1])
               for p in ('forward','backward','optimizer')],memory_states=[state],feasibility={'updates':1},
               pair_complete=[dict(expected_steps=1,initial_sha256='x',modules=1,sample=['m'],horizons=[1])],
               pair_steps=[dict(step=1,input_sha256='x',metrics={'m':{}})])
    assert m.verify_memory_run('pair-activation-async',run) is None
    state['activation']['h2d_bytes']=0
    assert 'accounting' in m.verify_memory_run('pair-activation-async',run)
    cfg['activation_preflight']=None
    assert 'preflight' in m.verify_memory_run('pair-activation-async',run)


def test_fixed_queue_reinvests_headroom_without_changing_controls():
    common={'OPTIMIZER_ARGS':'chunk_memory_mib=128','SEED':'42','BLOCKS_SWAP':'16'}
    for kwargs in ({},{'paired':True},{'async_test':True}):
        assert {v['BLOCKS_SWAP'] for v in m.settings('g','out',common,**kwargs)}=={'22'}
    fixed=m.settings('g','out',common,fixed_test=True)
    assert len(fixed)==4
    assert {v['BLOCKS_SWAP'] for v in fixed}=={'18'}
    assert {v['NETWORK_DIM'] for v in fixed}=={'64'}
    cfg=dict(fixed_case='fixed-control',activation_mode='off',swap=22)
    run=dict(memory_config=[cfg],settings={'BLOCKS_SWAP':'18'})
    assert m.verify_fixed_run('fixed-control',run)=='Fixed-state block-swap configuration mismatch.'
    cfg['swap']=18
    assert m.verify_fixed_run('fixed-control',run)=='Incomplete fixed-state backward trials.'


def test_swap15_queue_preserves_round8():
    common={'OPTIMIZER_ARGS':'chunk_memory_mib=128'}
    assert len(m.settings('g','out',common,suite_test=True))==9
    c=m.settings('g','out',common,swap15_test=True)
    assert [(v['__geometry_compare'],v['BLOCKS_SWAP']) for v in c]==[
        ('suite-control','18'),('suite-repeat','18'),('suite-followup16','16'),('suite-swap15','15')]
    for v in c:
        cmd=[]; m.apply_flags(cmd,v['__geometry_compare'])
        assert 'geometry_fixed_probe='+v['__geometry_compare'] in cmd
        assert v['NETWORK_DIM']==v['NETWORK_ALPHA']=='64'
        assert v['DATASET_MEGAPIXELS']=='0.25'


def test_round9_queue():
    c=m.settings('g','out',{'OPTIMIZER_ARGS':'chunk_memory_mib=128'},round9_test=True)
    assert [(v['__geometry_compare'],v['BLOCKS_SWAP']) for v in c]==[
        ('r9-control18','18'),('r9-repeat18','18'),('r9-perf-fp32-18','18'),('r9-perf-bf16-18','18'),('r9-perf-bf16-16','16')]
    for v in c:
        cmd=[];m.apply_flags(cmd,v['__geometry_compare'])
        assert 'geometry_memory_pair='+v['__geometry_compare'] in cmd
        assert 'geometry_optimizer_timing=1' in cmd
        assert ('momentum_storage=bf16' in v['OPTIMIZER_ARGS'])==('bf16' in v['__geometry_compare'])
        assert not any('geometry_fixed_probe=' in arg for arg in cmd)


def test_round9b_fp32_queue():
    c=m.settings('g','out',{'OPTIMIZER_ARGS':'chunk_memory_mib=128 momentum_storage=bf16 momentum_block=64'},round9b_test=True)
    assert [v['__geometry_compare'] for v in c]==['r9b-control21','r9b-repeat21','r9b-clear21','r9b-clear-perf21']
    for v in c:
        assert v['BLOCKS_SWAP']=='21'
        assert 'momentum_storage=fp32' in v['OPTIMIZER_ARGS']
        assert 'momentum_storage=bf16' not in v['OPTIMIZER_ARGS']
        cmd=[];m.apply_flags(cmd,v['__geometry_compare'])
        assert 'geometry_memory_pair='+v['__geometry_compare'] in cmd
        assert not any('geometry_fixed_probe=' in arg for arg in cmd)


def test_full_quality_queue():
    from fizgig.web import geometry_benchmark as g
    c=g.quality_suite_settings('g','out')
    assert len(c)==6
    assert [v['__geometry_compare'] for v in c[-2:]]==list(m.FULL_QUALITY_NAMES)
    assert all(v['MAX_TRAIN_EPOCHS']=='1' and not v['SAMPLE_ENABLED'] for v in c[:4])
    for v in c[-2:]:
        assert v['MAX_TRAIN_EPOCHS']=='5' and v['SAMPLE_ENABLED'] and v['SAMPLE_AT_FIRST']
        assert v['BLOCKS_SWAP']=='21' and 'momentum_storage=fp32' in v['OPTIMIZER_ARGS']
        assert not g.is_feasibility(v['__geometry_compare'])
    cmd=[]; m.pin_training_flags(cmd)
    assert '--gradient_checkpointing' in cmd and '--family_option' not in cmd


def test_common_gradient_evidence_gate():
    from copy import deepcopy
    names=['a','b','c','d','e']
    metrics=dict(grad_error=0.,grad_reference=1.,grad_relative=0.,
                 update_error=0.,update_reference=1.,update_norm=1.,update_relative=0.)
    row=dict(same_gradient_bitwise=True,same_gradient=metrics,
             measured_gradient_perturbation={**metrics,'update_error':2.,'update_relative':2.})
    run=dict(pair_complete=[dict(sample=names)],pair_steps=[dict(common_gradient_cpu=dict(
        device='cpu',momentum='fp32',native_ns_compute='bf16',raw_sampled_gradients=True,
        modules={k:deepcopy(row) for k in names}))])
    assert m.verify_common_gradient(run) is None
    rows=run['pair_steps'][0]['common_gradient_cpu']['modules']
    rows['a']['same_gradient_bitwise']=False
    assert m.verify_common_gradient(run)
    rows['a']['same_gradient_bitwise']=True
    rows['a']['same_gradient']['update_reference']=0.
    rows['a']['same_gradient']['update_relative']=None
    assert m.verify_common_gradient(run) is None
    rows['a']['measured_gradient_perturbation']['grad_error']=float('nan')
    assert m.verify_common_gradient(run)


def test_full_quality_evidence_gate():
    from copy import deepcopy
    def arm(case):
        combined=case=='r9q-combined21'
        return dict(case=case,name=case,status='finished',wall_seconds=100.,
            settings=dict(SAMPLE_PROMPT='first\nsecond',SAMPLE_SEED='1234',VALIDATION_IMAGES='2'),
            memory_config=[dict(full_quality_case=case,mode='off',swap=21,
                offloader='LoRAStreamOffloader',checkpointing=True,early_gradient_clear=combined,
                suite_features=['dequant','rmsnorm','swiglu'] if combined else [])],
            quality_inputs=[dict(steps_per_epoch=20,holdout_keys=['a','b'],
                prompts=['first','second'],sample_seed=1234)],
            quality_epochs=[dict(epoch=i,updates=20*i,state_by_dtype={'torch.float32':100},
                optimizer_state=100,training_seconds=10.,cuda_peaks_bytes=[100,200]) for i in range(1,6)],
            validation=[dict(step=i*20,loss=.1) for i in range(6)],
            samples=[f'{case}/sample/{case}_e{i:06d}_{j:02d}_20261129000000_{1234+j}.png' for i in range(6) for j in range(2)],
            sample_prompts_by_epoch={str(i):['first','second'] for i in range(6)},
            performance=dict(step_ms=100.))
    a=arm('r9q-control21'); b=arm('r9q-combined21')
    assert m.verify_full_quality(a['case'],a) is None
    assert m.verify_full_quality(b['case'],b,a) is None
    broken=deepcopy(b); broken['samples']=broken['samples'][:2]
    assert m.verify_full_quality(b['case'],broken,a)
    broken=deepcopy(b); broken['performance']['step_ms']=-1
    assert m.verify_full_quality(b['case'],broken,a)
    broken=deepcopy(b); broken['validation'][-1]['loss']=float('nan')
    assert m.verify_full_quality(b['case'],broken,a)
    broken=deepcopy(b); broken['quality_inputs'][0]['holdout_keys']=['a','c']
    assert m.verify_full_quality(b['case'],broken,a)
    broken=deepcopy(b); broken['sample_prompts_by_epoch']['5']=['changed','second']
    assert m.verify_full_quality(b['case'],broken,a)
    broken=deepcopy(b); broken['quality_inputs'][0]['steps_per_epoch']=21
    for i,e in enumerate(broken['quality_epochs'],1): e['updates']=21*i
    for i,v in enumerate(broken['validation']): v['step']=21*i
    assert m.verify_full_quality(b['case'],broken,a)



def test_highres_queue_and_bucket_guard(tmp_path):
    from fizgig.web import geometry_benchmark as g, memory_benchmark as m
    assert len(g.quality_suite_settings('legacy', str(tmp_path))) == 6
    for swap in (24,26):
        cases = g.highres_settings('g', str(tmp_path), swap)
        assert len(cases) == 6
        assert [(v['NETWORK_DIM'], v['MAX_TRAIN_EPOCHS']) for v in cases] == [('16','2'),('16','5'),('16','5'),('32','2'),('32','5'),('32','5')]
        assert all(v['BLOCKS_SWAP']==str(swap) and v['DATASET_MEGAPIXELS']=='1.00'
                   and v['ENABLE_BUCKET'] is True and v['BUCKET_NO_UPSCALE'] is False
                   and v['FAMILY_EMA']=='0.98 (recommended)' and 'momentum_storage=fp32' in v['OPTIMIZER_ARGS'] for v in cases)
        assert m.highres_gate(cases[1]['__geometry_compare'], {}) is not None
        assert m.quality_control(cases[2]['__geometry_compare']) == cases[1]['__geometry_compare']
    assert m.highres_bucket_ok(['1024x1024','800x1200'])
    assert not m.highres_bucket_ok(['496x496'])
    assert not m.highres_bucket_ok(['1024x1024','496x496'])


def test_highres_three_auto_holdouts():
    from copy import deepcopy
    from fizgig.web import geometry_benchmark as g
    case = 'hires-r16-preflight24'
    settings = g.highres_settings('g', 'out', 24)[0]
    prompts = settings['SAMPLE_PROMPT'].splitlines()
    run = dict(case=case, name=case, status='finished', wall_seconds=100., settings=settings,
        memory_config=[dict(full_quality_case=case, mode='off', swap=24,
            offloader='LoRAStreamOffloader', checkpointing=True, early_gradient_clear=False, suite_features=[])],
        quality_inputs=[dict(steps_per_epoch=29, holdout_keys=['a','b','c'], holdout_selected_count=3,
                             prompts=prompts, sample_seed=1234, buckets=['1024x1024'], bucket_no_upscale=False, ema_decay=.98, epoch_safety=3, park_vae=True)],
        quality_epochs=[dict(epoch=i, updates=29*i, state_by_dtype={'torch.float32':100},
                             optimizer_state=100, training_seconds=90., cuda_peaks_bytes=[100,200]) for i in (1,2)],
        validation=[dict(step=i*29, loss=.1) for i in range(3)],
        samples=[f'{case}/sample/{case}_e{i:06d}_{j:02d}_20261129000000_{1234+j}.png' for i in range(3) for j in range(4)],
        sample_prompts_by_epoch={str(i):prompts for i in range(3)},
        performance=dict(step_ms=100., vram_source='nvml_device_used', vram_total_gb=12., vram_peak_gb=11.))
    checked = {'after-preview','after-validation','epoch-start','first-update','after-clear','after-save'}
    records = []
    for epoch in range(3):
        phases = ['before-preview','before-decode','after-decode','after-preview','before-validation','after-validation']
        if epoch:
            phases += ['epoch-start','first-update','epoch-end','after-clear','before-save','after-save']
        for phase in phases:
            updates = 0 if not epoch else (epoch-1)*29 if phase=='epoch-start' else (epoch-1)*29+1 if phase=='first-update' else epoch*29
            records.append(dict(phase=phase, epoch=epoch, updates=updates, verified=phase in checked,
                allocated_bytes=100, reserved_bytes=200, driver_free_bytes=100, driver_total_bytes=300,
                gradient_bytes=0, alloc_retries=0, oom=0))
    run['quality_boundaries'] = records
    assert settings['VALIDATION_IMAGES']=='4'
    assert m.verify_full_quality(case, run) is None
    assert m.highres_gate('hires-r16-control24', {case:run, 'hires-r16-control24':dict(settings=settings)}) is None
    bad=deepcopy(run); bad['quality_boundaries'].pop()
    assert m.verify_full_quality(case, bad)
    bad=deepcopy(run); bad['quality_inputs'][0]['bucket_no_upscale']=True
    assert m.verify_full_quality(case, bad)
    bad=deepcopy(run); bad['quality_inputs'][0]['holdout_selected_count']=4
    assert m.verify_full_quality(case, bad)
    bad=deepcopy(run); bad.update(status='failed', reason='actual bucket check failed')
    assert 'actual bucket check failed' in m.highres_gate('hires-r16-control24', {case:bad, 'hires-r16-control24':dict(settings=settings)})
    bad=deepcopy(run); bad['performance']['vram_peak_gb']=11.8
    assert '600 MiB' in m.highres_gate('hires-r16-control24', {case:bad, 'hires-r16-control24':dict(settings=settings)})


def test_highres_vae_toggle_report(tmp_path):
    from fizgig.web import geometry_benchmark as g, geometry_report as r
    import json
    for parked in (True, False):
        group = 'parked' if parked else 'resident'
        configs = g.highres_settings(group, str(tmp_path), 24, park_vae=parked)
        assert all(v['__geometry_park_vae'] is parked for v in configs)
        root = tmp_path / group
        r.create(root, 'dataset', configs)
        report = json.loads((root / 'matrix-geometry-report.json').read_text(encoding='utf-8'))
        assert all(run['settings']['__geometry_park_vae'] is parked for run in report['runs'])
