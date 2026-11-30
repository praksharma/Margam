"""Explicit results, checkpoints and bounded owned files; restricted CPU loading."""
from pathlib import Path
import os
import tempfile
import zipfile
from ..components.outputs import evaluation_points
from .model_document import capture_model, decode_document, require, number

LIMIT=256*1024*1024


def validate_run(data):
    require(isinstance(data,dict),'Invalid run archive.')
    keys={'format','version','model','result','monitors','checkpoint'}
    require(set(data)==(keys|{'owned_files'} if data.get('version')==4 else keys),'Invalid run archive.')
    require(data['format']=='margam-run' and type(data['version']) is int and data['version'] in (1,2,3,4),'Unsupported run version.')
    validate_owned_files(data.get('owned_files',{}))
    config,nodes,_=decode_document(data['model']);kinds={n['id']:n['kind'] for n in nodes}
    enabled={n['id']:n['settings'].get('enabled',True) for n in nodes}
    result=data['result']
    require(isinstance(result,dict) and set(result)=={'outputs','steps','cancelled','device'},'Invalid run result.')
    steps=result['steps']
    require(type(steps) is int and 0<=steps<=100000 and type(result['cancelled']) is bool and isinstance(result['device'],str),'Invalid run status.')
    require(isinstance(result['outputs'],dict),'Invalid run outputs.')
    for identifier,output in result['outputs'].items():
        require(kinds.get(identifier) in ('solution','comparison','export','paraview') and isinstance(output,dict),'Unknown run output.')
        require(enabled[identifier],'Disabled outputs cannot contain run results.')
        require(set(output)>={'points','values','size','steps','reference','rmse'} and set(output)<={'points','values','size','steps','reference','rmse','reference_name','max_error','fields','rmse_by_field','max_error_by_field','evaluation','point_ids','reference_provenance'},'Invalid output metadata.')
        size=output['size'];points,values=output['points'],output['values']
        supplied='evaluation' in output
        if supplied:
            from ..components.evaluation_data import validate_points
            require(size is None and isinstance(points,list) and isinstance(values,list) and 1<=len(points)==len(values)<=100000,'Invalid supplied output count.')
            validate_points(points,config,output.get('point_ids'))
        else:
            require(type(size) is int and 2<=size<=201,'Invalid output resolution.')
            require(isinstance(points,list) and isinstance(values,list) and len(points)==len(values)==len(evaluation_points(config,size)),'Invalid output point count.')
            require('point_ids' not in output,'Grid outputs cannot invent supplied point IDs.')
        for name in ('evaluation','reference_provenance'):
            if name in output:
                metadata=output[name]
                require(isinstance(metadata,dict) and set(metadata)=={'kind','source_name','sha256'} and metadata['kind']=='supplied' and isinstance(metadata['source_name'],str) and 0<len(metadata['source_name'])<=4096 and isinstance(metadata['sha256'],str) and len(metadata['sha256'])==64 and all(v in '0123456789abcdef' for v in metadata['sha256']),'Invalid supplied-data provenance.')
        vector=len(config.field_names)>1
        require(output.get('fields',['u'])==list(config.field_names),'Invalid output field contract.')
        finite_values=lambda rows:all(isinstance(row,list) and len(row)==len(config.field_names) and all(number(v) for v in row) for row in rows) if vector else all(number(v) for v in rows)
        require(all(isinstance(row,list) and len(row)==len(config.bounds[0]) and all(number(v) for v in row) for row in points) and finite_values(values),'Invalid output coordinates/values.')
        require(output['steps']==steps,'Output steps do not match the run.')
        reference=output['reference']
        require(reference is None or isinstance(reference,list) and len(reference)==len(values) and finite_values(reference),'Invalid reference values.')
        require(output['rmse'] is None or number(output['rmse']),'Invalid error metric.')
        if 'max_error' in output:require(number(output['max_error']),'Invalid maximum error.')
        if 'reference_name' in output:require(isinstance(output['reference_name'],str),'Invalid reference label.')
        for key in ('rmse_by_field','max_error_by_field'):
            if key in output:require(isinstance(output[key],dict) and set(output[key])==set(config.field_names) and all(number(v) for v in output[key].values()),'Invalid component metrics.')
    monitors=data['monitors'];require(isinstance(monitors,dict),'Invalid monitor histories.')
    from ..components.gpinn_config import gpinn_terms
    names={'pde','total',*config.constraint_names,*(gpinn_terms(config) if config.method=='gpinn' else ()),*(['pde_weighted'] if config.method=='rba' else [])}
    from ..components.losses import loss_record_keys
    def check_record(record):return isinstance(record,dict) and loss_record_keys(record,names,config.constraint_names) and all(number(v) for v in record.values())
    for identifier,records in monitors.items():
        require(kinds.get(identifier)=='monitor' and isinstance(records,list) and len(records)<=100000,'Invalid monitor records.')
        require(enabled[identifier],'Disabled monitors cannot contain retained records.')
        previous=0
        for row in records:
            require(isinstance(row,(tuple,list)) and len(row)==2 and type(row[0]) is int and previous<row[0]<=steps and check_record(row[1]),'Invalid monitor record.')
            previous=row[0]
    checkpoint=data['checkpoint']
    if checkpoint is not None:
        require(isinstance(checkpoint,dict) and {'network','optimiser','iter','loss_history','training_history'}<=set(checkpoint)<={'network','optimiser','data_fingerprint','iter','loss_history','training_history','weights','adaptive','network_spec','lra','sampling','loss_formulation','expert','marching','scale','gpinn','rba','inverse','dsgnar','fbpinn'} and checkpoint['iter']==steps,'Invalid checkpoint metadata.')
        require(('loss_formulation' in checkpoint)==(config.loss_formulation=='integral'),'Checkpoint loss formulation/config mismatch.')
        require(('sampling' in checkpoint)==bool(config.adaptive_sampling),'Checkpoint sampler/config mismatch.')
        require(('marching' in checkpoint)==(config.method=='expert' and config.expert_settings['windows']>1),'Checkpoint time marching/config mismatch.')
        require(('inverse' in checkpoint)==(config.method=='inverse_burgers'),'Checkpoint inverse method/state mismatch.')
        require(('dsgnar' in checkpoint)==(config.method=='dsgnar'),'Checkpoint DSGNAR method/state mismatch.')
        if config.method=='dsgnar':
            from ..components.dsgnar_state import validate_state
            from dataclasses import asdict
            description=asdict(config)
            for key in ('iterations','device','fbpinn_settings'):description.pop(key,None)
            validate_state(checkpoint,config.dsgnar_settings,config.loss_weights,description)
        require(('fbpinn' in checkpoint)==(config.method=='fbpinn'),'Checkpoint FBPINN method/state mismatch.')
        if config.method=='fbpinn':
            from ..components.fbpinn_config import total_subdomains
            payload=checkpoint['fbpinn']
            require(isinstance(payload,dict) and set(payload)=={'version','signature','subdomain_state'} and type(payload['version']) is int and payload['version']==1 and isinstance(payload['subdomain_state'],list) and len(payload['subdomain_state'])==total_subdomains(config) and all(type(v) is int and v in (0,1,2) for v in payload['subdomain_state']),'Invalid FBPINN checkpoint metadata.')
        require(('rba' in checkpoint)==(config.method=='rba'),'Checkpoint RBA method/state mismatch.')
        if config.method=='rba':
            import torch
            payload=checkpoint['rba']
            require(isinstance(payload,dict) and set(payload)=={'settings','attention'} and isinstance(payload['attention'],torch.Tensor) and payload['attention'].ndim==2 and payload['attention'].shape[1]==1 and 1<=len(payload['attention'])<=100000,'Invalid RBA point weights.')
        require(('gpinn' in checkpoint)==(config.method=='gpinn'),'Checkpoint gPINN method/state mismatch.')
        require(('scale' in checkpoint)==(config.method=='scale'),'Checkpoint Scale method/state mismatch.')
        require(('expert' in checkpoint)==(config.method=='expert'),'Checkpoint Expert method/state mismatch.')
        require(('lra' in checkpoint)==(config.method=='lra'),'Checkpoint LRA state/method mismatch.')
        require(('adaptive' in checkpoint)==(config.method=='self_adaptive'),'Checkpoint method/adaptive state mismatch.')
        if config.method=='self_adaptive':
            import torch
            adaptive=checkpoint['adaptive']
            require(isinstance(adaptive,dict) and set(adaptive)=={'settings','weights','optimiser'},'Invalid adaptive checkpoint.')
            adaptive_names={'pde',*(config.constraint_names if config.sa_boundary else ())}
            require(isinstance(adaptive['weights'],dict) and set(adaptive['weights'])==adaptive_names,'Invalid adaptive terms.')
            require(all(isinstance(v,torch.Tensor) and v.ndim==2 and v.shape[1]==1 and 1<=v.shape[0]<=100000 for v in adaptive['weights'].values()),'Invalid adaptive point counts.')
        require(isinstance(checkpoint['loss_history'],list) and len(checkpoint['loss_history'])==steps and all(check_record(v) for v in checkpoint['loss_history']),'Invalid checkpoint losses.')
        require(isinstance(checkpoint['training_history'],list) and len(checkpoint['training_history'])==steps and all(number(v) for v in checkpoint['training_history']),'Invalid checkpoint total losses.')
        if data['version']>=2:require(isinstance(checkpoint.get('data_fingerprint'),str),'Checkpoint data fingerprint is missing.')
    return config


def validate_owned_files(files):
    from pathlib import PurePosixPath,PureWindowsPath
    require(isinstance(files,dict) and len(files)<=4096,'Invalid owned-file payload.')
    total=0
    for name,content in files.items():
        require(isinstance(name,str) and 0<len(name)<=4096 and '\\' not in name and '\x00' not in name,'Invalid owned-file name.')
        path=PurePosixPath(name)
        require(bool(path.parts) and not PureWindowsPath(name).drive and not path.is_absolute() and path.as_posix()==name and all(part not in ('.','..') for part in path.parts),'Invalid owned-file path.')
        require(isinstance(content,bytes),'Invalid owned-file content.')
        total+=len(content)
        require(total<=LIMIT,'Owned files exceed 256 MiB.')
    names=set(files)
    require(not any(parent.as_posix() in names for name in names for parent in PurePosixPath(name).parents),'Conflicting owned-file paths.')


def archive_workspace(data):
    """Extract only validated relative files into a new private workspace."""
    from .project_workspace import ProjectWorkspace
    files=data.get('owned_files',{});validate_owned_files(files)
    workspace=ProjectWorkspace()
    try:
        for name,content in files.items():
            path=Path(workspace.resolve('margam-owned:'+name))
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
    except Exception:
        workspace.close();raise
    return workspace


def capture_run(window):
    from copy import deepcopy
    from .clipboard_files import capture_files
    result={key:value for key,value in window.result.items() if key!='config'}
    result['outputs']={identifier:{key:value for key,value in output.items() if key!='config'} for identifier,output in result['outputs'].items()}
    checkpoint=window.last_run.model.training_state() if window.last_run is not None and window.last_run.model is not None else window.loaded_checkpoint
    model_doc=capture_model(window)
    files=capture_files(deepcopy(model_doc),window.project_workspace,locked=window.is_running() or window.scene.locked,file_limit=LIMIT,total_limit=LIMIT,max_files=4096)
    return {'format':'margam-run','version':4,'model':model_doc,'result':result,
            'monitors':window.monitor_records,'checkpoint':checkpoint,'owned_files':files}


def save_run(path,data):
    import torch
    validate_run(data);path=Path(path);temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.margam-',delete=False) as stream:
            temporary=stream.name;torch.save(data,stream);stream.flush();os.fsync(stream.fileno())
        require(Path(temporary).stat().st_size<=LIMIT,'Run exceeds 256 MiB.')
        os.replace(temporary,path)
    finally:
        if temporary is not None and os.path.exists(temporary):os.unlink(temporary)


def load_run_payload(path):
    """Validate a restricted CPU payload without constructing/restoring a network."""
    import torch
    require(Path(path).stat().st_size<=LIMIT,'Run exceeds 256 MiB.')
    with zipfile.ZipFile(path) as archive:
        require(sum(entry.file_size for entry in archive.infolist())<=LIMIT,'Expanded run exceeds 256 MiB.')
    data=torch.load(path,map_location='cpu',weights_only=True)
    return data,validate_run(data)


def load_run(path):
    data,config=load_run_payload(path)
    import torch
    from copy import deepcopy
    temp_workspace=archive_workspace(data) if data.get('owned_files') else None
    try:
        if data['checkpoint'] is not None and config.method in ('expert','scale','dsgnar','fbpinn'):
            from ..templates.poisson import build_pinn
            run_cfg=temp_workspace.resolve_config(deepcopy(config),create=False) if temp_workspace is not None else deepcopy(config)
            run_cfg.device='cpu'
            model=build_pinn(run_cfg);model.load_training_state(data['checkpoint'])
            return data
        if data['checkpoint'] is not None:
            # Validate the architecture/Adam payload without opening external input
            # files: archived predictions remain viewable if those files moved.
            # Actual resume still reconstructs data and verifies the original digest.
            from ..components import PINNProblem,PointConstraint
            from ..methods import PINN
            from ..nn.factory import build_network
            config=decode_document(data['model'])[0]
            sample_cfg=temp_workspace.resolve_config(deepcopy(config),create=False) if temp_workspace is not None else config
            dimension=len(config.bounds[0])
            network=build_network(config)
            if config.method=='hard_dirichlet':
                from ..methods.hard_dirichlet import BoxDirichletNetwork
                network=BoxDirichletNetwork(network,*config.spatial_time_bounds,config.bc_values['left'])
            adaptive=data['checkpoint'].get('adaptive',{}).get('weights',{})
            attention=data['checkpoint'].get('rba',{}).get('attention')
            anchor_count=0
            pde_dummy=None
            if config.adaptive_sampling:
                from ..templates.poisson import sample_problem
                from ..components.collocation import boundary_rows,collocation_rows
                try:
                    points,sets=sample_problem(sample_cfg)
                    pde_dummy=torch.tensor(collocation_rows(sample_cfg,points,sets))
                    if sample_cfg.pde_points=='both':
                        anchor_count=len(boundary_rows(sample_cfg,sets))
                except FileNotFoundError:
                    sampling=data['checkpoint'].get('sampling',{})
                    initial_count=sampling.get('initial_count') if isinstance(sampling,dict) else None
                    pts=sampling.get('points') if isinstance(sampling,dict) else None
                    require(type(initial_count) is int and config.points<=initial_count<=100000 and isinstance(pts,torch.Tensor) and pts.ndim==2 and pts.shape[1]==dimension,'Invalid adaptive sampling checkpoint.')
                    anchor_count=initial_count-config.points if config.pde_points=='both' else 0
                    start=initial_count-anchor_count if config.adaptive_sampling.get('method')=='rar' else len(pts)-anchor_count
                    require(0<=start and start+anchor_count<=len(pts),'Invalid adaptive boundary anchor slice.')
                    pde_dummy=torch.cat((torch.zeros((config.points,dimension),dtype=pts.dtype),pts[start:start+anchor_count].detach().cpu()),dim=0) if anchor_count else torch.zeros((initial_count,dimension),dtype=pts.dtype)
            def dummy(name):
                if name=='pde' and attention is not None:return torch.zeros((len(attention),dimension))
                if name=='pde' and pde_dummy is not None:return pde_dummy
                return torch.zeros((len(adaptive[name]) if name in adaptive else 1,dimension))
            problem=PINNProblem(lambda x,u:u,dummy('pde'),[PointConstraint(name,dummy(name),0.) for name in config.constraint_names])
            from ..components.losses import apply_problem_measures
            apply_problem_measures(problem,config)
            if config.method=='inverse_burgers':
                from ..methods.inverse_burgers import InverseBurgersPINN
                model=InverseBurgersPINN(problem,network,weights=config.loss_weights,initial=config.inverse_settings).compile(lr=config.lr,device='cpu')
            elif config.method=='self_adaptive':
                from ..methods.self_adaptive import SelfAdaptivePINN
                model=SelfAdaptivePINN(problem,network,weights=config.loss_weights,loss_formulation=config.loss_formulation).compile(lr=config.lr,device='cpu',adaptive_lr=config.sa_lr,initial_weight=config.sa_initial,max_weight=config.sa_max,adapt_boundary=config.sa_boundary)
            elif config.method=='rba':
                from dataclasses import asdict
                from ..methods.rba import ResidualAttentionPINN
                model=ResidualAttentionPINN(problem,network,settings=config.rba_settings,weights=config.loss_weights,configuration=asdict(config)).compile(lr=config.lr,device='cpu')
            elif config.method=='gpinn':
                from dataclasses import asdict
                from ..methods.gpinn import GradientEnhancedPINN
                model=GradientEnhancedPINN(problem,network,coordinates=config.coordinate_names,gradient_weights=config.gpinn_weights,weights=config.loss_weights,configuration=asdict(config),residual_components=3 if config.physics=='incompressible_2d' else 1).compile(lr=config.lr,device='cpu')
            elif config.method=='lra':
                from ..methods.learning_rate_annealing import LearningRateAnnealingPINN
                model=LearningRateAnnealingPINN(problem,network,weights=config.loss_weights,loss_formulation=config.loss_formulation).compile(lr=config.lr,device='cpu',alpha=config.lra_alpha,update_interval=config.lra_interval,epsilon=config.lra_epsilon,max_weight=config.lra_max)
            else:model=PINN(problem,network,weights=config.loss_weights,loss_formulation=config.loss_formulation).compile(lr=config.lr,device='cpu')
            if config.adaptive_sampling:
                from ..components.adaptive_sampling import AdaptiveSampler
                from ..components.geometry import obstacle_spec
                if config.pde_points=='both':
                    model.problem.boundary_anchor_count=anchor_count
                model.sampling_controller=AdaptiveSampler(model,config.adaptive_sampling,config.bounds,config.seed,obstacle=obstacle_spec(config))
            if 'data_fingerprint' not in data['checkpoint']:
                require(data['version']==1 and not config.interior_data and not config.boundary_data,'Legacy archives cannot resume imported data without a fingerprint.')
                from ..templates.poisson import build_pinn
                legacy=deepcopy(config);legacy.device='cpu'
                data['checkpoint']['data_fingerprint']=build_pinn(legacy).data_fingerprint()
            state=dict(data['checkpoint'],data_fingerprint=model.data_fingerprint())
            model.load_training_state(state)
        return data
    finally:
        if temp_workspace is not None:
            temp_workspace.close()
