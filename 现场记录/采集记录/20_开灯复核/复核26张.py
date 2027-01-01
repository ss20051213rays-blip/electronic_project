import sys,json,cv2 as c,numpy as n,csv
from pathlib import Path
sys.path.insert(0,str(Path('EE318_Tennis_Trajectory').resolve()))
from src.calibration_manager import CalibrationManager
from scripts.capture_calib_images import detect_corners_full
p=Path('现场记录/采集记录/19_内参复核/20261231_214236')
K,D,size=CalibrationManager('EE318_Tennis_Trajectory/config').load_intrinsics()
g=n.zeros((40,3),n.float32);g[:,:2]=n.mgrid[:8,:5].T.reshape(-1,2)*.05
def load(p):
 out=[]
 for f in sorted(p.glob('calib_*.png')):
  im=c.cvtColor(c.imread(str(f)),c.COLOR_BGR2GRAY)
  assert im.shape[::-1]==size
  ok,x=detect_corners_full(im,(8,5));assert ok
  out.append(x.reshape(-1,2))
 return out
def score(xs,k,d):
 errors=[];angles=[]
 for x in xs:
  ok,r,t=c.solvePnP(g,x,k,d);assert ok
  angles.append(n.degrees(n.arccos(abs(c.Rodrigues(r)[0][2,2]))))
  errors.append(n.mean(n.sum((c.projectPoints(g,r,t,k,d)[0].reshape(-1,2)-x)**2,axis=1)))
 return float(n.sqrt(n.mean(errors))),n.sqrt(errors),angles
xs=load(p)+load(p.parent/'20261231_214807');old=load(Path('EE318_Tennis_Trajectory/data/calibration_images'))
def fit(xs):return c.calibrateCamera([g]*len(xs),xs,size,None,None)[:3]
err,k,d=fit(xs)
a,b,ang=score(xs,K,D)
pts=n.vstack(xs)
print(pts.min(0),pts.max(0),c.contourArea(c.convexHull(pts))/(1280*720),n.round(ang,1))
print(a,b,err,k,d,score(old,K,D)[0],score(old,k,d)[0])
fold=[]
for i in range(4):
 _,u,v=fit([x for j,x in enumerate(xs) if j%4!=i])
 fold.append([float(u[0,0]),float(u[1,1]),score(xs[i::4],u,v)[0]])
print(fold)

(p.parents[1]/'20_开灯复核/26张复核.json').write_text(json.dumps(dict(errors=b.tolist(),extra6=score(xs[20:],K,D)[0],original_on_new=a,original_on_original=score(old,K,D)[0],candidate_on_original=score(old,k,d)[0],candidate_on_new=err,candidate_matrix=k.tolist(),candidate_distortion=d.tolist(),fold_fx_fy_rms=fold,corner_bounds=[pts.min(0).tolist(),pts.max(0).tolist()],tilt_deg=ang),indent=2))
