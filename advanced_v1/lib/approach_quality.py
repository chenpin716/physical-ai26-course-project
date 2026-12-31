"""Pre-action distances in mm. Geometry proxy only, never a contact sensor."""
from pathlib import Path
import json
import sys
import numpy as np


def assess(root):
    with np.load(root/'release_trace.npz') as data:
        a = data['actions']
        h = data['hand_xyz_wxyz'][:,:3]
        o = data['objects_xyz_wxyz'][:,:,:3]
        goals = data.get('debug_pose_target')
        names = data['order']
        if data['reset'] or not len(a) or not np.isfinite(h).all() or not np.isfinite(o).all():
            raise ValueError('incomplete or nonfinite motion')
        if goals is not None and (goals.shape != (len(a),3) or not np.isfinite(goals).all()):
            raise ValueError('invalid target trace')
    diag = json.loads((root/'diagnostic.json').read_text())
    rows = []
    problems = []
    if diag['failure_phase'] != -1 or not diag['expert_done'] or diag['retry'] or diag['steps']!=len(a):
        problems.append('incomplete or retried')
    if goals is None:
        problems.append('no measured targets')
    for i,name in enumerate(names):
        phases = [np.flatnonzero((a[:,0]==i)&(a[:,1]==ph)) for ph in range(3)]
        x,y,z = phases
        if not x.size:
            problems.append('missing approach')
            break
        r = dict(uid=str(name),hover=len(x),descent=len(y))
        rows.append(r)
        if goals is not None:
            for ph,ix in enumerate(phases[:2]):
                if not len(ix):
                    continue
                e = 1000*(goals[ix]-h[ix])
                xy = np.linalg.norm(e[:,:2],axis=1)
                r[f'ph{ph}_xy'] = round(float(xy[-1]),3)
                r[f'ph{ph}_z_error'] = round(float(e[-1,2]),3)
                if ph==0:
                    # Signed residual along the final approach, after initial yaw selection.
                    start=min(5,len(ix)-1)
                    direction=e[start,:2]/max(xy[start],1e-6)
                    signed=e[start:,:2]@direction
                    r['cross_mm']=round(float(max(0,-signed.min())),3)
                    r['rebound_mm']=round(float(max(0,signed[signed.argmin():].max())),3) if signed.min()<0 else 0
                    # Once inside the acquisition radius, reject an excursion
                    # beyond the radius plus the controller's alignment margin.
                    arrivals = np.flatnonzero(xy[start:] <= 15)
                    if len(arrivals):
                        r['after_arrival_max_mm'] = round(float(xy[start+arrivals[0]:].max()),3)
                        if r['after_arrival_max_mm'] > 23:
                            problems.append(f'{name} lost alignment')
                    if r['cross_mm']>8 and r['rebound_mm']>8:
                        problems.append(f'{name} oscillation')
                if xy[-1] > (8 if ph==0 else 6):
                    problems.append(f'{name} ph{ph} xy')
        if not y.size or not z.size:
            problems.append(f'{name} incomplete pick')
            break
        floor=169 if name.startswith(('white','orange')) else 133
        for phase,ix in [(1,y),(2,z)]:
            dz=1000*(h[ix,2]-o[ix,i,2])
            r[f'ph{phase}_min']=round(float(dz.min()),3)
            r[f'ph{phase}_frame']=int(ix[dz.argmin()])
            if dz.min()<floor:
                problems.append(f'{name} ph{phase} low')
    return dict(run=root.name,expert_only=True,contact_measured=False,steps=len(a),
                hover_frames=sum(r['hover'] for r in rows),objects=rows,flags=problems)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        result=assess(Path(arg))
        out=Path(__file__).with_name(result['run']+'.approach.json')
        out.write_text(json.dumps(result,indent=2))
        print(result['run'],result['steps'],result['hover_frames'],result['flags'])
        for row in result['objects']:
            print(*row.values())
