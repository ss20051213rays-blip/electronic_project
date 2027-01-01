"""Station A offline multi-frame pose check. Run from repo root, never updates live calibration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as c,numpy as n,json
from src.calibrate import get_aruco_detector,detect_aruco_markers,refine_marker_edges,solve_marker_pose
from src.calibration_manager import CalibrationManager
from src.camera_geometry import CameraModel
from scripts.verify_extrinsic_stage3 import verify_ground_point
def main():
    p=Path('现场记录/采集记录/20_开灯复核')
    m=CalibrationManager(p)
    K,D,res=m.load_intrinsics();L=m.load_field_layout()
    frames=n.load(p/'原帧.npy',mmap_mode='r')
    det=get_aruco_detector()
    def detect(g):
     cs,ids,_=detect_aruco_markers(g,*det)
     return {} if ids is None else {int(i):a.reshape(4,2) for i,a in zip(ids,cs) if i in L}
    g=n.mean(frames,0).round().astype('uint8')
    cam=CameraModel.from_calibration_manager(m)
    dst=n.float32([[80,80],[159,80],[159,159],[80,159]])
    def warp(i,cam=cam):
     """Prior pose defines a search patch only. Require a decoded ID before use."""
     uv=cam.project_points(L[i].corners_world_m).astype('float32')
     return c.getPerspectiveTransform(uv,dst)
    def tile(g,H):
     return c.warpPerspective(g,H,(240,240),flags=c.INTER_CUBIC)
    Hs={i:warp(i) for i in L}
    raw=[];aug=[]
    for f in frames:
     orig=detect(f)
     found=orig.copy()
     for i,H in Hs.items():
      if i in found: continue
      a=tile(f,H)
      otsu=c.threshold(a,0,255,c.THRESH_OTSU)[0]
      bg=n.median(a)
      for alpha in [None,.5,.65,.75,.85]:
       im=a if alpha is None else c.threshold(a,otsu+(bg-otsu)*alpha,255,0)[1]
       d=detect(im)
       if i in d:
        xy=c.perspectiveTransform(d[i][None],n.linalg.inv(H))[0]
        if n.linalg.norm(xy.mean(0)-cam.project_points(L[i].center_world_m))<30:
         found[i]=xy
         break
     raw.append(orig);aug.append(found)
    c.imwrite(str(p/'均值.png'),g)
    (p/'逐帧检测.json').write_text(json.dumps([ [{i:u.tolist() for i,u in d.items()} for d in ds] for ds in [raw,aug]]))
    raw,aug=json.loads((p/'逐帧检测.json').read_text())
    q=json.loads((p/'26张复核.json').read_text())
    tgt=[json.loads(next(p.parent.glob(i+'*/验证.json')).read_text())[0] for i in ['13','16']]+[json.loads(next(p.parent.glob('17*/验证.json')).read_text())['results']['session_8b208636']]
    def stats(ids,ds,im=g):
     X=n.concatenate([L[i].corners_world_m for i in ids]).astype(float)
     pts=n.array([n.median([d[str(i)] for d in ds if str(i) in d],axis=0) for i in ids])
     u=n.concatenate([refine_marker_edges(c.GaussianBlur(im,(3,3),.8),a) for a in pts])
     return X,u,pts.reshape(-1,2)
    def assess(X,u,k=K,d=D,pose=None):
     r,t=solve_marker_pose(X,u,k,d)[:2] if pose is None else pose
     cam=CameraModel(k,d,r,t,res)
     e=n.linalg.norm(cam.project_points(X)-u,axis=1)
     vs=[verify_ground_point(cam,a['pixel_uv'],a['gt_world_xz_m'],float(e.mean()),'test')['ground_error_cm'] for a in tgt]
     print(round(e.mean(),4),e.reshape(-1,4).mean(1).round(2),n.round(vs,2),(-c.Rodrigues(r)[0].T@t).ravel().round(4))
     return dict(rvec=r.tolist(),tvec=t.tolist(),mean_px=float(e.mean()),rms_px=float(n.sqrt(n.mean(e**2))),per_corner=e.reshape(-1,4).tolist(),historical_V_cm=vs)
    def geometric_pose(X,u,k,d):
     """Minimize mean pixel distance via IRLS without dropping any corners."""
     r,t,_=solve_marker_pose(X,u,k,d)
     for _ in range(40):
      proj,J=c.projectPoints(X,r,t,k,d)
      diff=proj.reshape(-1,2)-u
      w=n.repeat(1/n.sqrt(n.maximum(n.linalg.norm(diff,axis=1),.1)),2)
      step=n.linalg.lstsq(J[:,:6]*w[:,None],-diff.ravel()*w,rcond=None)[0]
      r=r+step[:3,None];t=t+step[3:,None]
     return r,t

    ids=list(L)
    X,u,z=stats(ids,aug)
    result={}
    for key,ds in [('direct',raw),('rectified',aug)]:
     result[key]={'counts':{i:sum(str(i) in d for d in ds) for i in ids},'all':sum(len(d)==6 for d in ds)}
    result['original']=assess(X,u,pose=m.load_extrinsic()[:2])
    result['five']=assess(*stats([10,11,12,13,15],raw)[:2])
    result['LM']=assess(X,u)
    result['newK']=assess(X,u,n.array(q['candidate_matrix']),n.array(q['candidate_distortion']))
    r,t=geometric_pose(X,u,K,D)
    result['IRLS']=assess(X,u,pose=(r,t))
    result['ids']=ids
    result['image_points']=u.tolist()
    result['split']=[]
    for i in [0,120]:
     xx,uu,_=stats(ids,aug[i:i+120],frames[i:i+120].mean(0).round().astype('uint8'))
     result['split'].append(assess(xx,uu,pose=geometric_pose(xx,uu,K,D)))
    b=g[490:530,630:675].astype('float32')
    y,x=n.indices(b.shape)
    w=n.maximum(0,c.GaussianBlur(b,(0,0),5)-b-3)*((x-24)**2+(y-19)**2<64)
    uv=[630+(x*w).sum()/w.sum(),490+(y*w).sum()/w.sum()]
    result['V3']=verify_ground_point(CameraModel(K,D,r,t,res),uv,tgt[2]['gt_world_xz_m'],result['IRLS']['mean_px'],'candidate')
    (p/'开灯外参.json').write_text(json.dumps(result,indent=2))
    vis=c.cvtColor(g,c.COLOR_GRAY2BGR)
    for i,pts in zip(ids,u.reshape(-1,4,2)):
     x,y=n.round(pts.min(0)).astype(int)
     color=(40,210,60) if i!=14 else (0,165,255)
     c.polylines(vis,[n.rint(pts).astype(n.int32)],True,color,2,c.LINE_AA)
     c.putText(vis,f'ID {i}',(x,y-8),0,.55,(0,0,0),3,c.LINE_AA)
     c.putText(vis,f'ID {i}',(x,y-8),0,.55,color,1,c.LINE_AA)
    c.imwrite(str(p/'六标记定位.png'),vis)



if __name__ == "__main__":
    main()
