"""VTU vertex point clouds for the concrete channel/cylinder examples."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def point_grid(data):
    points=np.asarray(data['points'],dtype=float);values=np.asarray(data['values'],dtype=float)
    fields=list(data.get('fields',['u']))
    if values.ndim==1:values=values[:,None]
    if points.ndim!=2 or points.shape[1] not in (1,2,3) or not len(points) or not np.isfinite(points).all() or values.shape!=(len(points),len(fields)) or not np.isfinite(values).all():raise ValueError('VTU point export requires finite spatial 1D/2D/3D points and matching fields.')
    if len(set(fields))!=len(fields) or any(not isinstance(f,str) or not f.strip() or f=='velocity' for f in fields):raise ValueError('Invalid VTU field names.')
    return points,fields,values


def point_document(grid,time=None):
    from .paraview_export import _array
    points,fields,values=grid;n=len(points)
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian');mesh=ET.SubElement(root,'UnstructuredGrid')
    if time is not None:
        field=ET.SubElement(mesh,'FieldData');array=_array(field,'TimeValue',[time]);array.set('NumberOfTuples','1')
    piece=ET.SubElement(mesh,'Piece',NumberOfPoints=str(n),NumberOfCells=str(n))
    point_data=ET.SubElement(piece,'PointData',Scalars=fields[0])
    for i,name in enumerate(fields):_array(point_data,name,values[:,i])
    spatial_dim=points.shape[1]
    if spatial_dim==3 and fields in (['u','v','w'],['u','v','w','p']):
        point_data.set('Vectors','velocity');_array(point_data,'velocity',values[:,:3],3)
    elif (spatial_dim in (2,3) and fields in (['u','v'],['u','v','p'])) or (spatial_dim==2 and fields==['u','v','w']):
        point_data.set('Vectors','velocity');_array(point_data,'velocity',np.column_stack((values[:,:2],np.zeros(n))),3)
    spatial=ET.SubElement(piece,'Points');_array(spatial,'Points',np.column_stack((points,np.zeros((n,3-points.shape[1])))),3)
    cells=ET.SubElement(piece,'Cells')
    for name,rows in (('connectivity',range(n)),('offsets',range(1,n+1)),('types',[1]*n)):
        array=ET.SubElement(cells,'DataArray',type='Int64' if name!='types' else 'UInt8',Name=name,format='ascii');array.text=' '.join(map(str,rows))
    ET.SubElement(piece,'CellData')
    return ET.ElementTree(root)


def _project_steady_parametric(data):
    """Strip trailing parametric axes for steady VTU exports after verifying finiteness."""
    config=data.get('config')
    if not getattr(config,'parametric_axes',()):return data
    st_dim=len(getattr(config,'spatial_time_bounds',config.bounds)[0])
    full_dim=len(config.bounds[0])
    try:points=np.asarray(data['points'],dtype=float)
    except (KeyError,TypeError,ValueError):return data
    if points.ndim==2 and points.shape[1]==full_dim and full_dim>st_dim:
        if not np.isfinite(points).all():raise ValueError('VTU point export requires finite spatial 1D/2D/3D points and matching fields.')
        return dict(data,points=points[:,:st_dim].tolist())
    return data


def export_vtu(path,data):
    from .paraview_export import _write,_reference_arrays
    path=Path(path)
    if path.suffix.lower()!='.vtu':raise ValueError('A point cloud needs a .vtu filename.')
    if getattr(data.get('config'),'is_time_dependent',False):raise ValueError('Use a PVD collection for space–time predictions.')
    projected=_project_steady_parametric(data)
    _write(path,_reference_arrays(point_document(point_grid(projected)),projected));return path


def _all_int64_ids(ids):
    if ids is None:
        return False
    try:
        numbers=[int(v) for v in ids]
        return all(str(a)==str(b) and -2**63<=a<2**63 for a,b in zip(numbers,ids))
    except (ValueError,TypeError):
        return False


def supplied_document(data,time=None,*,emit_numeric_id=None):
    """Point-cloud fields, source row identity and lossless integer/text IDs."""
    import json
    from .paraview_export import _array
    grid=point_grid(data);tree=point_document(grid,time);points,fields,values=grid
    mesh=tree.getroot().find('UnstructuredGrid');pd=mesh.find('Piece/PointData')
    def integer_array(parent,name,rows,kind='Int64'):
        a=ET.SubElement(parent,'DataArray',type=kind,Name=name,NumberOfComponents='1',format='ascii');a.text=' '.join(str(v) for v in rows);return a
    rows=data.get('source_rows',list(range(len(points))))
    if len(rows)!=len(points):raise ValueError('Source row metadata does not match points.')
    integer_array(pd,'source_row',rows)
    ids=data.get('point_ids')
    if ids is not None:
        from .evaluation_data import validate_ids
        validate_ids(ids,points.tolist())
        fd=mesh.find('FieldData')
        if fd is None:fd=ET.SubElement(mesh,'FieldData')
        encoded=json.dumps(ids,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        a=integer_array(fd,'point_ids_json_utf8',encoded,'UInt8');a.set('NumberOfTuples',str(len(encoded)))
        numeric=_all_int64_ids(ids) if emit_numeric_id is None else bool(emit_numeric_id)
        if numeric:integer_array(pd,'point_id',[int(v) for v in ids])
    from .paraview_export import _reference_arrays
    _reference_arrays(tree,data)
    return tree


def export_supplied(path,data):
    """Supplied snapshots use VTU vertices; transient snapshots form physical-time PVD."""
    from .paraview_export import _write,export_pvd
    from .evaluation_data import _time_tolerance
    from .prepared_data import cluster_1d
    config=data['config'];path=Path(path)
    st_dim=len(getattr(config,'spatial_time_bounds',config.bounds)[0])
    full_dim=len(config.bounds[0])
    if not config.is_time_dependent:
        if path.suffix.lower()!='.vtu':raise ValueError('Supplied spatial points need a .vtu filename.')
        _write(path,supplied_document(_project_steady_parametric(data)));return path
    if path.suffix.lower()!='.pvd':raise ValueError('A time series needs a .pvd filename.')
    try:
        points=np.asarray(data['points'],dtype=float)
    except (KeyError,TypeError,ValueError) as error:
        raise ValueError('VTU point export requires finite spatial 1D/2D/3D points and matching fields.') from error
    if points.ndim!=2 or points.shape[1] not in (st_dim,full_dim) or st_dim<2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('VTU point export requires finite spatial 1D/2D/3D points and matching fields.')
    all_ids=data.get('point_ids')
    emit_numeric=_all_int64_ids(all_ids) if all_ids is not None else False
    time_col=st_dim-1
    spatial_dim=st_dim-1
    times=points[:,time_col]
    clusters=cluster_1d(times,_time_tolerance(times))
    frames=[]
    for cluster_id in range(int(clusters.max())+1):
        indices=np.flatnonzero(clusters==cluster_id).tolist()
        time=float(times[indices[0]])
        frame=dict(points=points[indices,:spatial_dim].tolist(),values=[data['values'][i] for i in indices],fields=data.get('fields',['u']),source_rows=indices,_emit_numeric_id=emit_numeric)
        for key in ('point_ids','reference'):
            if data.get(key) is not None:frame[key]=[data[key][i] for i in indices]
        frames.append((time,frame))
    return export_pvd(path,frames,unstructured=True,supplied=True)
