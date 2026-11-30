"""Fixed first-stage Krea 2 memory experiment: independent interventions."""
import os
import json
import math
import re

STEPS = 20
CHUNK_MEMORY_MIB = 192
FIXED_BLOCKS_SWAP = 18
CASES = (
    ('memory-fp32-control', 'fp32', 0),
    ('memory-bf16', 'bf16', 0),
    ('memory-int8-64', 'int8', 0),
    ('memory-splitmax-64', 'splitmax', 0),
    ('memory-activation-sync', 'fp32', 512),
)
PAIR_CASES = (
    ('pair-fp32-control', 'fp32', 0),
    ('pair-fp32-repeat', 'fp32', 0),
    ('pair-bf16', 'bf16', 0),
    ('pair-int8-64', 'int8', 0),
    ('pair-splitmax-64', 'splitmax', 0),
    ('pair-activation-sync', 'fp32', 512),
)
ASYNC_CASES = (PAIR_CASES[0], PAIR_CASES[1], PAIR_CASES[-1],
               ('pair-activation-async', 'fp32', 512))
R9_CASES = (('r9-control18','fp32',0), ('r9-repeat18','fp32',0),
            ('r9-perf-fp32-18','fp32',0), ('r9-perf-bf16-18','bf16',0), ('r9-perf-bf16-16','bf16',0))
R9B_CASES = tuple((case,'fp32',0) for case in ('r9b-control21','r9b-repeat21','r9b-clear21','r9b-clear-perf21'))
R9B_NAMES = {case for case, _, _ in R9B_CASES}
LEGACY_FULL_QUALITY_NAMES = ('r9q-control21','r9q-combined21')
HIGHRES_CASES = {f'hires-r{rank}-{arm}{swap}': (rank, swap, arm)
                 for rank in (16,32) for swap in (24,26)
                 for arm in ('preflight','control','combined')}
# Each recipe gets its own preflight, control and combined arm at each rank.
# CompactSOAP is an approximate optimizer, not a lossless SOAP equivalent.
ME_RECIPES = {
    'polora-reference': ('polora', '0.02', 'magnitude_scale=3 compile=False chunk_memory_mib=128 research_state_views=False', 'Polora'),
    'polora-me': ('polora', '0.02', 'magnitude_scale=3 compile=False chunk_memory_mib=128 research_state_views=True', 'Polora'),
    'soap-chunked': ('soap', '0.00025', 'memory_mode=chunked chunk_rows=128 max_precond_dim=512 weight_decay=0 precondition_frequency=10', 'ChunkedSOAP'),
    'soap-compact': ('soap', '0.00025', 'memory_mode=compact compact_rank=32 max_precond_dim=512 weight_decay=0 precondition_frequency=10', 'CompactSOAP'),
}
ME_HIGHRES_CASES = {
    f'hires-{recipe}-r{rank}-{arm}26': recipe
    for recipe in ME_RECIPES for rank in (16, 32)
    for arm in ('preflight', 'control', 'combined')
}
HIGHRES_CASES.update({
    f'hires-{recipe}-r{rank}-{arm}26': (rank, 26, arm)
    for recipe in ME_RECIPES for rank in (16, 32)
    for arm in ('preflight', 'control', 'combined')
})


# New optimizer-only closeout comparisons; existing full-validation queue is unchanged.
_TSD13_ARGS = "magnitude_scale=3 balance=False max_delta_norm=0.1 ball_iters=1 tangent_lr_scale=2 budget=snr_inv tangent_clip=1.0"
CLOSEOUT_RECIPES = {
    'polora-unchunked': ('polora', '0.02', 'magnitude_scale=3 compile=False chunk_memory_mib=0 research_state_views=False', 'Polora'),
    'polora-bounded': ('polora', '0.02', 'magnitude_scale=3 compile=False chunk_memory_mib=128 research_state_views=False', 'Polora'),
    'tsd-legacy': ('lora_tsd', '0.005', 'magnitude_scale=3 research_r13=legacy', 'LoRATSD'),
    'tsd-r13-reference': ('lora_tsd', '0.005', _TSD13_ARGS + ' research_r13=reference', 'LoRATSD'),
    'tsd-r13-compact': ('lora_tsd', '0.005', _TSD13_ARGS + ' research_r13=compact', 'LoRATSD'),
}
CLOSEOUT_CASES = {
    f'hires-closeout-{recipe}-r{rank}-{arm}26': recipe
    for rank in (16,32) for recipe in CLOSEOUT_RECIPES
    for arm in ('preflight','combined')
    if recipe != 'tsd-legacy' or rank == 16
}
HIGHRES_CASES.update({
    f'hires-closeout-{recipe}-r{rank}-{arm}26': (rank,26,arm)
    for rank in (16,32) for recipe in CLOSEOUT_RECIPES
    for arm in ('preflight','combined')
    if recipe != 'tsd-legacy' or rank == 16
})

def quality_combined(case):
    return case in CLOSEOUT_CASES or HIGHRES_CASES.get(case,(0,0,''))[2] == 'combined' or case == 'r9q-combined21'

def closeout_partner(case):
    recipe = CLOSEOUT_CASES.get(case)
    other = {'polora-bounded':'polora-unchunked','tsd-r13-compact':'tsd-r13-reference'}.get(recipe)
    if other:
        rank, swap, arm = HIGHRES_CASES[case]
        return f'hires-closeout-{other}-r{rank}-{arm}{swap}'
    return None

def highres_arm(case, arm):
    rank, swap, _ = HIGHRES_CASES[case]
    if case in CLOSEOUT_CASES:
        return f'hires-closeout-{CLOSEOUT_CASES[case]}-r{rank}-{arm}{swap}'
    recipe = ME_HIGHRES_CASES.get(case)
    prefix = f'hires-{recipe}' if recipe else 'hires'
    return f'{prefix}-r{rank}-{arm}{swap}'


def quality_recipe(case):
    return CLOSEOUT_RECIPES.get(CLOSEOUT_CASES.get(case)) or ME_RECIPES.get(ME_HIGHRES_CASES.get(case))


def quality_state_ok(case, inventory):
    dtypes = set(inventory.get('state_by_dtype', {}))
    # CompactSOAP has one integer diagnostic counter per refreshed factor;
    # its actual floating state (including nested reflectors) remains FP32.
    allowed = {'torch.float32', 'torch.int64'} if ME_HIGHRES_CASES.get(case) == 'soap-compact' else {'torch.float32'}
    if CLOSEOUT_CASES.get(case, '').startswith('tsd-r13-'):
        # Boundary check restricts FP64 state to named scalar SNR accumulators.
        allowed = {'torch.float32', 'torch.float64'}
    return bool(inventory.get('optimizer_state')) and 'torch.float32' in dtypes and dtypes <= allowed


FULL_QUALITY_NAMES = LEGACY_FULL_QUALITY_NAMES
ALL_FULL_QUALITY_NAMES = FULL_QUALITY_NAMES + tuple(HIGHRES_CASES)

def highres_gate(case, runs):
    rank, swap, arm = HIGHRES_CASES[case]
    if arm == 'preflight':
        return None
    name = highres_arm(case, 'preflight')
    pre = runs.get(name, {})
    if pre.get('status') != 'finished':
        return f"Matched two-epoch preflight {name}: {pre.get('status','missing')} — {pre.get('reason') or 'see original preflight log'}"
    problem = verify_full_quality(name, pre)
    if problem:
        return f"Matched two-epoch preflight {name}: {problem}"
    if pre.get('settings', {}).get('__geometry_park_vae') is not runs.get(case, {}).get('settings', {}).get('__geometry_park_vae'):
        return 'Preflight and training VAE residency settings differ.'
    if case in ME_HIGHRES_CASES or case in CLOSEOUT_CASES:
        fixed = ('OPTIMIZER_TYPE', 'OPTIMIZER_ARGS', 'LEARNING_RATE', 'NETWORK_DIM',
                 'NETWORK_ALPHA', 'BLOCKS_SWAP', 'SEED', 'FAMILY_EMA')
        if any(pre.get('settings', {}).get(k) != runs.get(case, {}).get('settings', {}).get(k) for k in fixed):
            return 'Preflight optimizer recipe or fixed settings differ.'
    perf = pre.get('performance', {})
    total, peak = perf.get('vram_total_gb'), perf.get('vram_peak_gb')
    if (perf.get('vram_source') != 'nvml_device_used' or not finite_number(total, strictly=True)
            or not finite_number(peak, strictly=True) or total - peak < 600/1024):
        return 'Preflight requires 600 MiB sampled NVML device headroom. At 26 swaps this rank is capacity-blocked; do not reduce precision or bypass the gate.'
    return None

def highres_bucket_ok(buckets):
    # Unique actual training shapes, not a target setting; conservative minimum.
    try:
        areas = [int(w)*int(h) for w,h in (b.split('x') for b in buckets)]
    except (TypeError, ValueError, AttributeError):
        return False
    return bool(areas and min(areas) >= 800000 and max(areas) >= 900000)

def quality_control(case):
    if case in CLOSEOUT_CASES:
        return None
    if case in HIGHRES_CASES:
        rank, swap, arm = HIGHRES_CASES[case]
        return highres_arm(case, 'control') if arm == 'combined' else None
    return 'r9q-control21' if case == 'r9q-combined21' else None
R9_NAMES = {case for case, _, _ in R9_CASES}
PAIR_NAMES = {case for case, _, _ in PAIR_CASES + ASYNC_CASES + R9_CASES + R9B_CASES}
FIXED_CASES = (
    ('fixed-control','fp32',0), ('fixed-repeat','fp32',0),
    ('fixed-sync','fp32',512), ('fixed-async','fp32',512),
)
PROFILE_CASES = (('profile-control','fp32',0), ('profile-async','fp32',512))
PROFILE_NAMES = {case for case, _, _ in PROFILE_CASES}
SUITE_FEATURES = ('dequant','grad-offload','rmsnorm','lora-temp','swiglu')
SUITE_CASES = tuple(('suite-'+x,'fp32',0) for x in ('control','repeat',*SUITE_FEATURES,'combined','swap16'))
SWAP15_CASES = tuple(('suite-'+x,'fp32',0) for x in ('control','repeat','followup16','swap15'))
SWAP15_FEATURES = ('dequant','grad-offload','rmsnorm','swiglu')
SUITE_NAMES = {case for case, _, _ in SUITE_CASES + SWAP15_CASES}
FIXED_NAMES = {case for case, _, _ in FIXED_CASES + PROFILE_CASES + SUITE_CASES + SWAP15_CASES}
CASE_MAP = {name:(storage, activation) for name,storage,activation in CASES + PAIR_CASES + ASYNC_CASES + FIXED_CASES + PROFILE_CASES + SUITE_CASES + SWAP15_CASES + R9_CASES + R9B_CASES}


def settings(group, output_root, common, paired=False, async_test=False, fixed_test=False, profile_test=False, suite_test=False, swap15_test=False, round9_test=False, round9b_test=False):
    result=[]
    for case, storage, activation in (R9B_CASES if round9b_test else R9_CASES if round9_test else SWAP15_CASES if swap15_test else SUITE_CASES if suite_test else PROFILE_CASES if profile_test else FIXED_CASES if fixed_test else ASYNC_CASES if async_test else PAIR_CASES if paired else CASES):
        args=' '.join(arg for arg in common['OPTIMIZER_ARGS'].split() if not arg.startswith('chunk_memory_mib='))
        args += f' chunk_memory_mib={CHUNK_MEMORY_MIB}'
        if case in R9B_NAMES:
            args=' '.join(a for a in args.split() if not a.startswith(('momentum_storage=', 'momentum_block=')))
            args += ' momentum_storage=fp32'
        if storage!='fp32': args += f' momentum_storage={storage} momentum_block=64'
        result.append({**common,'__geometry_compare':case,'OPTIMIZER_TYPE':'muon_me',
                       'OPTIMIZER_ARGS':args,'LORA_NAME':f'{group}-{case}',
                       'LORA_OUTPUT_DIR':os.path.join(output_root,group,case),
                       'NETWORK_DIM':'64','NETWORK_ALPHA':'64','BLOCKS_SWAP':str(21 if case in R9B_NAMES else 15 if case=='suite-swap15' else 16 if case in ('suite-swap16','suite-followup16','r9-perf-bf16-16') else FIXED_BLOCKS_SWAP if fixed_test or profile_test or suite_test or swap15_test or round9_test else 22),
                       'DATASET_MEGAPIXELS':'0.25','MAX_TRAIN_EPOCHS':'1',
                       'COMPILE_BLOCKS':'Off','SAMPLE_ENABLED':False,'SAMPLE_AT_FIRST':False,
                       'SAVE_STATE':False,'SAVE_STATE_ON_TRAIN_END':False,
                       'VALIDATION_EVERY_STEPS':'0'})
    return result


def pin_training_flags(cmd):
    """Pin the same eager/checkpoint/streaming configuration in every arm."""
    if '--batch_size_auto' in cmd:cmd.remove('--batch_size_auto')
    for flag in ('--compile_blocks','--gradient_checkpointing'):
        while flag in cmd:
            i=cmd.index(flag);del cmd[i:i+2]
    for flag in ('--send_only_swap','--no-send_only_swap','--send_only_force','--auto_reclaim_vram','--no-auto_reclaim_vram'):
        while flag in cmd:cmd.remove(flag)
    cmd.extend(['--compile_blocks','off','--gradient_checkpointing','on','--send_only_swap','--send_only_force', '--no-auto_reclaim_vram'])


def apply_flags(cmd,case):
    _,activation=CASE_MAP[case]
    pin_training_flags(cmd)
    cmd.extend(['--family_option',f'geometry_feasibility_steps={STEPS}',
                '--family_option','geometry_memory_phase=peaks','--family_option','geometry_memory_require_h2d=1',
                '--family_option',f'geometry_activation_mib={activation}','--family_option','geometry_host_floor_mib=6144'])
    if case in PAIR_NAMES:
        cmd.extend(['--family_option',f'geometry_memory_pair={case}'])
    if case in R9_NAMES or case in R9B_NAMES:
        cmd.extend(['--family_option','geometry_optimizer_timing=1'])
    if case in FIXED_NAMES:
        cmd.extend(['--family_option',f'geometry_fixed_probe={case}'])
    if case in ('pair-activation-async','fixed-async','profile-async'):
        cmd.extend(['--family_option','geometry_activation_mode=async'])


def parse_memory_log(text):
    result={'memory_phases':[],'memory_states':[],'memory_config':[],'memory_losses':[],'pair_steps':[],'pair_complete':[],'fixed_trials':[],'fixed_complete':[], 'quality_epochs':[], 'quality_inputs':[], 'quality_boundaries':[]}
    for line in text.splitlines():
        for marker,key in (('[geometry-memory] ','memory_phases'),('[geometry-memory-state] ','memory_states'),('[geometry-memory-config] ','memory_config'),('[geometry-memory-loss] ','memory_losses'),('[geometry-pair-step] ','pair_steps'),('[geometry-pair-complete] ','pair_complete'),('[geometry-fixed-trial] ','fixed_trials'),('[geometry-fixed-complete] ','fixed_complete'),('[geometry-quality-epoch] ','quality_epochs'),('[geometry-quality-input] ','quality_inputs'),('[geometry-quality-boundary] ','quality_boundaries')):
            if marker not in line:continue
            try:
                value,_=json.JSONDecoder().raw_decode(line.split(marker,1)[1])
                if isinstance(value,dict):result[key].append(value)
            except (ValueError,TypeError):pass
    maxima={}
    for rec in result['memory_phases']:
        peak=rec.get('peak_bytes')
        if rec.get('ok') and isinstance(peak,(list,tuple)) and len(peak)==2:
            key=rec.get('phase');prior=maxima.get(key,[0,0]);maxima[key]=[max(a,b) for a,b in zip(prior,peak)]
    result['memory_phase_peaks_bytes']=maxima
    return result


def finite_number(value, minimum=0, strictly=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value > minimum if strictly else value >= minimum))


def verify_common_gradient(run):
    replay = (run.get('pair_steps') or [{}])[0].get('common_gradient_cpu', {})
    sample = (run.get('pair_complete') or [{}])[0].get('sample', [])
    if (replay.get('device') != 'cpu' or replay.get('momentum') != 'fp32'
        or replay.get('native_ns_compute') != 'bf16' or replay.get('raw_sampled_gradients') is not True
        or len(sample) != 5 or len(set(sample)) != 5 or set(replay.get('modules',{})) != set(sample)):
        return 'Missing or mismatched common-gradient CPU replay.'
    for name, row in replay['modules'].items():
        if row.get('same_gradient_bitwise') is not True:
            return 'Common-gradient identity failed: '+name
        for kind in ('same_gradient','measured_gradient_perturbation'):
            metrics = row.get(kind, {})
            for key in ('grad_error','grad_reference','update_error','update_reference','update_norm'):
                if not finite_number(metrics.get(key)):
                    return 'Invalid common-gradient metric: '+name+' '+key
            for prefix in ('grad','update'):
                ref = metrics[prefix+'_reference']
                rel = metrics.get(prefix+'_relative')
                if prefix+'_relative' not in metrics or (ref == 0 and rel is not None) or (ref > 0 and not finite_number(rel)):
                    return 'Invalid common-gradient relative metric: '+name+' '+prefix
            if kind == 'same_gradient' and (metrics['grad_error'] != 0 or metrics['update_error'] > max(1e-12, metrics['update_reference']*1e-10)):
                return 'Common-gradient identity metric mismatch: '+name
    return None


def verify_memory_run(case,run):
    """A process exit code alone cannot establish that the intended arm ran."""
    storage,activation=CASE_MAP[case]
    config=run.get('memory_config',[]);phases=run.get('memory_phases',[]);states=run.get('memory_states',[])
    updates=(run.get('feasibility') or {}).get('updates',0)
    if not config or config[-1].get('offloader')!='LoRAStreamOffloader' or config[-1].get('activation_mib')!=activation:
        return 'Missing or mismatched memory configuration telemetry.'
    if case in FIXED_NAMES:
        return verify_fixed_run(case,run)
    if case in R9B_NAMES:
        early = case in ('r9b-clear21','r9b-clear-perf21')
        features = ['dequant','rmsnorm','swiglu'] if case == 'r9b-clear-perf21' else []
        cfg = config[-1]
        if cfg.get('pair_case') != case or cfg.get('swap') != 21 or cfg.get('suite_features') != features or cfg.get('early_gradient_clear') is not early:
            return 'Round 9B configuration mismatch.'
        if updates != STEPS or len(states) != STEPS:
            return 'Round 9B requires all 20 optimizer updates.'
        for state in states:
            g = state.get('forward_gradients', {})
            if (g.get('early_clear') is not early or g.get('pending') != 0
                or not isinstance(g.get('before'), int) or not isinstance(g.get('after'), int)
                or g['before'] < 0 or g['after'] < 0
                or (early and g['after'] != 0) or (not early and g['before'] != g['after'])):
                return 'Round 9B pre-forward gradient inventory mismatch.'
            if set(state.get('state_by_dtype',{})) != {'torch.float32'} or not state.get('optimizer_state'):
                return 'Round 9B must preserve FP32 optimizer state.'
        if not any(s['forward_gradients']['before'] > 0 for s in states[1:]):
            return 'Round 9B did not observe retained gradients.'
        if any(row.get('pressure_after',{}).get(k,0) for row in phases for k in ('num_alloc_retries','num_ooms')):
            return 'Round 9B allocator pressure observed; not a clean fit.'
    if case in R9_NAMES:
        expected_features = [] if case in ('r9-control18','r9-repeat18') else ['dequant','rmsnorm','swiglu']
        expected_swap = 16 if case == 'r9-perf-bf16-16' else 18
        if config[-1].get('suite_features') != expected_features or config[-1].get('swap') != expected_swap or config[-1].get('pair_case') != case:
            return 'Round 9 configuration mismatch.'
        if updates != STEPS:
            return 'Round 9 requires all 20 optimizer updates.'
        if any(row.get('pressure_after',{}).get(k,0) for row in phases for k in ('num_alloc_retries','num_ooms')):
            return 'Round 9 allocator pressure observed; not a clean fit.'
    if not updates or len(states)!=updates:return 'Incomplete memory-state telemetry.'
    if sorted(s.get('step') for s in states)!=list(range(1,updates+1)):
        return 'Unexpected memory-state steps.'
    for phase in ('forward','backward','optimizer'):
        rows=[r for r in phases if r.get('phase')==phase and r.get('ok') and r.get('peak_bytes') is not None]
        if len(rows)!=updates or sorted(r.get('step') for r in rows)!=list(range(1,updates+1)):
            return f'Incomplete {phase} phase telemetry.'
    if case == 'r9b-repeat21':
        problem = verify_common_gradient(run)
        if problem:
            return problem
    if case in PAIR_NAMES:
        complete=run.get('pair_complete',[])
        traces=run.get('pair_steps',[])
        if len(complete)!=1 or complete[0].get('expected_steps')!=updates or [r.get('step') for r in traces]!=list(range(1,updates+1)):
            return 'Incomplete paired correctness trace.'
        meta=complete[0]
        if not meta.get('initial_sha256') or not meta.get('modules') or not meta.get('sample'):
            return 'Missing paired target manifest.'
        for r in traces:
            if not r.get('input_sha256') or (r['step'] in meta['horizons'] and set(r.get('metrics',{}))!=set(meta['sample'])):
                return 'Incomplete paired inputs or sampled metrics.'
    expected={'fp32':{'torch.float32'},'bf16':{'torch.bfloat16'},'int8':{'torch.float32','torch.int8'},'splitmax':{'torch.float32','torch.int8','torch.uint8'}}[storage]
    if set(states[-1].get('state_by_dtype',{}))!=expected or not states[-1].get('optimizer_state'):
        return 'Unexpected optimizer-state format.'
    if activation:
        last=states[-1].get('activation',{})
        if not last.get('accepted') or last.get('live')!=0 or last.get('peak',0)>last.get('cap',0):
            return 'No offloaded inputs or activation budget/lifetime failure.'
    if case == 'pair-activation-async':
        if config[-1].get('activation_mode')!='async' or (config[-1].get('activation_preflight') or {}).get('passed') is not True:
            return 'Missing CUDA async activation preflight.'
        for state in states:
            a=state.get('activation',{})
            if (a.get('live')!=0 or not a.get('accepted') or a.get('peak',0)>a.get('cap',0)
                or not a.get('d2h_bytes') or a.get('h2d_bytes',0)<a['d2h_bytes']
                or a.get('restores',0)<a['accepted']):
                return 'Async activation transfer accounting/lifetime mismatch.'
    return None


def verify_fixed_run(case,run):
    config=run.get('memory_config',[])
    fit=run.get('feasibility') or {}
    rows=run.get('fixed_trials',[])
    complete=run.get('fixed_complete',[])
    if not config or config[-1].get('fixed_case')!=case:
        return 'Missing fixed-state configuration.'
    # Compare actual configuration with the saved queue settings, including older 22-swap reports.
    requested = (run.get('settings') or {}).get('BLOCKS_SWAP')
    if requested is None or str(config[-1].get('swap')) != str(requested):
        return 'Fixed-state block-swap configuration mismatch.'
    mode='async' if case in ('fixed-async','profile-async') else 'sync' if case=='fixed-sync' else 'off'
    if config[-1].get('activation_mode')!=mode:
        return 'Unexpected fixed activation mode.'
    if mode=='async' and (config[-1].get('activation_preflight') or {}).get('passed') is not True:
        return 'Missing CUDA async activation preflight.'
    repeats=2 if case in PROFILE_NAMES or case in SUITE_NAMES else 3
    total=2*repeats
    expected=[(s,t) for s in ('zero_up','nonzero_up') for t in range(1,repeats+1)]
    if fit.get('updates')!=0 or fit.get('trials')!=total or len(complete)!=1 or [ (r.get('state'),r.get('trial')) for r in rows]!=expected:
        return 'Incomplete fixed-state backward trials.'
    meta=complete[0]
    if meta.get('trials')!=total or meta.get('optimizer_updates')!=0 or not meta.get('sample') or not meta.get('modules'):
        return 'Invalid fixed-state manifest.'
    inputs={r.get('input_sha256') for r in rows}
    if len(inputs)!=1 or not next(iter(inputs)):
        return 'Fixed input changed between trials.'
    for r in rows:
        if not r.get('factor_sha256') or r['factor_sha256']!=meta.get('states',{}).get(r['state']) or not r.get('gradient_sha256') or not r.get('output_sha256') or set(r.get('metrics',{}))!=set(meta['sample']):
            return 'Incomplete fixed-state evidence.'
        for boundary in ('forward_start','forward_end','backward_end'):
            if r.get(boundary,{}).get('optimizer_state_entries')!=0:
                return 'Unexpected optimizer state or missing boundary inventory.'
        if mode!='off':
            a=r.get('activation',{})
            if a.get('live')!=0 or not a.get('accepted') or a.get('peak',0)>a.get('cap',0):
                return 'Fixed activation lifetime/accounting mismatch.'
            if mode=='async' and (not a.get('d2h_bytes') or a.get('d2h_bytes')!=a.get('h2d_bytes') or a.get('restores')!=a.get('accepted')):
                return 'Fixed async transfer mismatch.'
    if case in SUITE_NAMES:
        features=config[-1].get('suite_features')
        if not isinstance(features,list) or any(x not in SUITE_FEATURES for x in features):
            return 'Missing or invalid suite features.'
        expected_features=[] if case in ('suite-control','suite-repeat') else [case[6:]]
        if case in ('suite-followup16','suite-swap15'):
            if tuple(features)!=SWAP15_FEATURES: return 'Unexpected 15-swap probe features.'
        elif case in ('suite-combined','suite-swap16'):
            if not features: return 'Combined suite has no selected features.'
        elif features!=expected_features:
            return 'Unexpected individual suite features.'
        for row in rows:
            g=row.get('gradient_offload',{})
            if g.get('enabled')!=('grad-offload' in features):
                return 'Gradient stash mode mismatch.'
            if g.get('enabled') and (g.get('count')!=2*meta['modules'] or not g.get('bytes') or g['bytes']>g.get('cap',0) or row['backward_end'].get('gradient_payload_bytes')!=0):
                return 'Incomplete gradient stash accounting.'
    for phase in ('forward','backward'):
        actual=[r.get('step') for r in run.get('memory_phases',[]) if r.get('phase')==phase and r.get('ok') and r.get('peak_bytes')]
        if actual!=list(range(1,total+1)):
            return 'Incomplete fixed phase peaks.'
    if case in PROFILE_NAMES:
        profiles=[r for r in rows if 'peak_profile' in r]
        if len(profiles)!=1 or profiles[0]['step']!=total:
            return 'Missing final backward allocation profile.'
        profile=profiles[0]['peak_profile']
        back=next(r for r in run['memory_phases'] if r['phase']=='backward' and r['step']==total)
        if profile.get('validated') is not True:
            return 'Backward requested-memory profile failed: '+str(profile.get('error','unknown mismatch'))
        if (profile.get('measured_allocated_peak_bytes')!=back['peak_bytes'][0]
            or not profile.get('peak_requested_bytes') or profile.get('peak_requested_bytes')!=profile.get('requested_counter_peak_bytes')
            or not profile.get('events') or sum(g['bytes'] for g in profile.get('groups',[]))+profile.get('other_bytes',0)!=profile['peak_requested_bytes']):
            return 'Backward requested-memory profile failed reconciliation.'
    return None


def verify_full_quality(case, run, reference=None):
    cfg = (run.get('memory_config') or [{}])[-1]
    high = HIGHRES_CASES.get(case)
    rank, swap, arm = high or (64,21,'combined' if case == 'r9q-combined21' else 'control')
    combined = quality_combined(case)
    count = 2 if arm == 'preflight' else 5
    if (cfg.get('full_quality_case') != case or cfg.get('mode') != 'off' or cfg.get('swap') != swap
        or cfg.get('offloader') != 'LoRAStreamOffloader' or cfg.get('checkpointing') is not True
        or cfg.get('early_gradient_clear') is not combined
        or cfg.get('suite_features') != (['dequant','rmsnorm','swiglu'] if combined else [])):
        return 'Full quality configuration mismatch.'
    if any(run.get(k) for k in ('memory_phases','pair_steps','optimizer_timing','feasibility')):
        return 'Full quality run unexpectedly used heavy diagnostic instrumentation.'
    epochs = run.get('quality_epochs', [])
    if [e.get('epoch') for e in epochs] != list(range(1,count+1)):
        return 'Full quality run requires all scheduled epochs.'
    inputs = run.get('quality_inputs', [])
    if len(inputs) != 1:
        return 'Missing full quality input manifest.'
    manifest = inputs[0]
    settings = run.get('settings', {})
    if high and (str(settings.get('NETWORK_DIM')) != str(rank) or str(settings.get('NETWORK_ALPHA')) != str(rank)
                 or str(settings.get('BLOCKS_SWAP')) != str(swap) or settings.get('DATASET_MEGAPIXELS') != '1.00'
                 or settings.get('ENABLE_BUCKET') is not True or settings.get('BUCKET_NO_UPSCALE') is not False
                 or manifest.get('bucket_no_upscale') is not False or manifest.get('epoch_safety') != 3
                 or type(settings.get('__geometry_park_vae')) is not bool
                 or manifest.get('park_vae') is not settings.get('__geometry_park_vae')
                 or settings.get('FAMILY_EMA') != '0.98 (recommended)' or manifest.get('ema_decay') != 0.98
                 or not highres_bucket_ok(manifest.get('buckets', []))):
        return 'High-resolution rank, swap, EMA, upscaling or actual training buckets mismatch.'
    recipe = quality_recipe(case)
    if recipe:
        opt, lr, args, cls = recipe
        if (settings.get('OPTIMIZER_TYPE'), settings.get('LEARNING_RATE'), settings.get('OPTIMIZER_ARGS')) != (opt, lr, args):
            return 'Unexpected ME optimizer recipe.'
        if cfg.get('optimizer_class') != cls or cfg.get('optimizer_type') != opt:
            return 'Missing or incorrect live ME optimizer identity.'
    steps = manifest.get('steps_per_epoch',0)
    holdouts = manifest.get('holdout_keys', [])
    prompts = [p.strip() for p in settings.get('SAMPLE_PROMPT','').splitlines() if p.strip()]
    try:
        seed = int(settings.get('SAMPLE_SEED',0))
        expected_holdouts = int(settings.get('VALIDATION_IMAGES',0))
    except (TypeError, ValueError):
        return 'Invalid expected quality settings.'
    # The normal auto picker takes ~10% up to the requested cap, not exactly
    # that cap. Require evidence that every actually selected picture is cached.
    if high:
        selected = manifest.get('holdout_selected_count')
        if type(selected) is not int or not 1 <= selected <= expected_holdouts:
            return 'High-resolution holdout selection is missing or outside the requested cap.'
        expected_holdouts = selected
    if (not prompts or seed <= 0 or manifest.get('sample_seed') != seed or manifest.get('prompts') != prompts
        or expected_holdouts <= 0 or len(holdouts) != expected_holdouts
        or not all(isinstance(k,str) and k for k in holdouts) or len(set(holdouts)) != expected_holdouts):
        return 'Full quality holdout or prompt/seed mismatch.'
    if type(steps) is not int or steps <= 0 or any(e.get('updates') != steps*(i+1) for i,e in enumerate(epochs)):
        return 'Full quality optimizer update count mismatch.'
    if high:
        records = run.get('quality_boundaries', [])
        expected = {(phase, epoch) for epoch in range(count+1)
                    for phase in ('before-preview','before-decode','after-decode','after-preview','before-validation','after-validation')}
        expected |= {(phase, epoch) for epoch in range(1,count+1)
                     for phase in ('epoch-start','first-update','epoch-end','after-clear','before-save','after-save')}
        seen = {}
        for rec in records:
            key = (rec.get('phase'), rec.get('epoch'))
            if key in seen:
                return 'Duplicate epoch-boundary evidence.'
            seen[key] = rec
        if set(seen) != expected:
            return 'Missing or unexpected epoch-boundary evidence.'
        checked = {'after-preview','after-validation','epoch-start','first-update','after-clear','after-save'}
        for (phase, epoch), rec in seen.items():
            updates = 0 if epoch == 0 else (epoch-1)*steps if phase == 'epoch-start' else (epoch-1)*steps+1 if phase == 'first-update' else epoch*steps
            if (rec.get('updates') != updates or rec.get('verified') is not (phase in checked)
                    or any(not finite_number(rec.get(k)) for k in ('allocated_bytes','reserved_bytes','driver_free_bytes','driver_total_bytes','gradient_bytes','alloc_retries','oom'))
                    or rec['oom'] or rec['allocated_bytes'] > rec['reserved_bytes']
                    or rec['driver_total_bytes'] <= 0 or rec['driver_free_bytes'] > rec['driver_total_bytes']
                    or (phase == 'after-clear' and rec['gradient_bytes'] != 0)):
                return 'Invalid epoch-boundary restoration or memory evidence: '+phase
    if case in CLOSEOUT_CASES:
        recipe_name = CLOSEOUT_CASES[case]
        tsd = recipe_name.startswith('tsd-r13-')
        legacy = recipe_name == 'tsd-legacy'
        for e in epochs:
            probe = e.get('closeout_probe', {})
            if not probe.get('samples') or not probe.get('counts'):
                return 'Missing closeout optimizer probe.'
            if tsd and (probe['counts'].get('prepasses') != e['updates']
                        or probe['counts'].get('pairs', 0) <= 0):
                return 'TSD internal clipping prepass was not exercised.'
            if legacy and probe['counts'].get('legacy_steps') != e['updates']:
                return 'Legacy TSD optimizer step evidence mismatch.'
            if not tsd and not legacy and (probe['counts'].get('whole',0) + probe['counts'].get('indexed',0) <= 0
                            or probe['counts'].get('views',0)):
                return 'PoLoRA execution-path mismatch.'
        if legacy and cfg.get('research_r13') != 'legacy':
            return 'Wrong historical TSD source.'
        if tsd and cfg.get('research_r13') != ('compact' if CLOSEOUT_CASES[case].endswith('compact') else 'reference'):
            return 'Wrong Round 13 source.'
    if any(not quality_state_ok(case, e) for e in epochs):
        return 'Full quality run must preserve FP32 optimizer state.'
    vals=run.get('validation',[])
    if len(vals) != count+1 or [v.get('step') for v in vals] != [0]+[steps*i for i in range(1,count+1)]:
        return 'Full quality run requires matched baseline and every scheduled epoch validation.'
    if any(not finite_number(v.get('loss')) for v in vals):
        return 'Nonfinite or missing validation loss.'
    if any(not finite_number(e.get('training_seconds'), strictly=True)
           or len(e.get('cuda_peaks_bytes', [])) != 2
           or not all(finite_number(n, strictly=True) for n in e['cuda_peaks_bytes'])
           for e in epochs):
        return 'Invalid epoch training timing or CUDA peak.'
    # Stock Krea2 preview names encode the actual epoch, prompt index and seed.
    # Prompt metadata is written after each completed preview round.
    pattern = re.compile(re.escape(run.get('name','')) + r'_e(\d{6})_(\d{2})_\d{14}_(\d+)\.png')
    samples = set()
    for path in run.get('samples', []):
        m = pattern.fullmatch(path.replace('\\','/').rsplit('/',1)[-1])
        if m:
            samples.add(tuple(map(int, m.groups())))
    prompt_records = run.get('sample_prompts_by_epoch', {})
    for epoch in range(count+1):
        if prompt_records.get(str(epoch)) != prompts or any((epoch,i,seed+i) not in samples for i in range(len(prompts))):
            return 'Missing matched prompt/seed sample at epoch '+str(epoch)
    if not finite_number((run.get('performance') or {}).get('step_ms'), strictly=True) or not finite_number(run.get('wall_seconds'), strictly=True):
        return 'Missing or invalid normal training performance telemetry.'
    if combined and case not in CLOSEOUT_CASES:
        if not reference or reference.get('status') != 'finished' or verify_full_quality(quality_control(case),reference):
            return 'Missing verified full quality control.'
        if manifest != reference['quality_inputs'][0] or [e['updates'] for e in epochs] != [e['updates'] for e in reference['quality_epochs']]:
            return 'Full quality paired input/holdout/update schedule mismatch.'
        fixed = ('NETWORK_DIM','NETWORK_ALPHA','BLOCKS_SWAP','DATASET_MEGAPIXELS','SEED','BATCH_SIZE',
                 'GRADIENT_ACCUMULATION','OPTIMIZER_TYPE','OPTIMIZER_ARGS','LEARNING_RATE','LR_SCHEDULER',
                 'MAX_GRAD_NORM','FAMILY_EMA','FAMILY_PRECISION','SAMPLE_PROMPT','SAMPLE_SEED',
                 'SAMPLE_WIDTH','SAMPLE_HEIGHT','SAMPLE_STEPS','VALIDATION_SEED','VALIDATION_IMAGES','VALIDATION_TIMESTEPS')
        if any(settings.get(key) != reference['settings'].get(key) for key in fixed):
            return 'Full quality paired settings mismatch.'
    return None
