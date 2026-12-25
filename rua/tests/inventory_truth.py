"""只给裁判读。依据 office.py 几何，坐标是实物的水平投影中心和半尺寸。"""
from collections import defaultdict
import math,statistics,re
T=[]
def mark(group,key,x,y,a=.12,b=None,large=False):
 T.append((group,key,x,y,a,b if b is not None else a,large))
def large(group,key,x,y,a=.3,b=None):mark(group,key,x,y,a,b,True)
for i,xy in enumerate([(.20,-.75),(1.75,1.),(1.975,.25),(-.575,2.325),(1.27,-6.52),(-.18,-6.64),(4.63,-6.64),(1.95,-9.27)]):
 large('椅','椅'+str(i+1),*xy,.30)
large('桌','工作台',-.41,-2.025,1.17,.595)
large('桌','办公桌',.535,2.115,.465,.835)
large('桌','圆桌',-.52,-.57,.40)
large('柜','书柜',2.095,2.125,.225,.675)
large('柜','矮柜',-.315,3.04,.485,.26)
large('柜','茶柜',-1.39,-.815,.21,.215)
large('沙发','沙发',-1.125,.585,.45,.91)
large('植物','实验室盆栽',1.92,-7.8,.27)
large('植物','办公室盆栽',-1.225,3.075,.27)
mark('植物','桌上盆栽',.826,3.02,.07)
for i,xy in enumerate([(-.43,-7.33),(4.38,-7.33),(1.70,-9.96)]):large('桌','实验桌'+str(i+1),*xy,.82,.39)
for i,xy in enumerate([(-.04,-1.96),(1.70,-9.96)]):mark('笔记本','笔记本'+str(i+1),*xy,.185,.115)
for i,xy in enumerate([(.36,1.58),(.775,2.375),(-.43,-7.44),(4.38,-7.44)]):mark('显示器','显示器'+str(i+1),*xy,.10 if i==1 else .26,.26 if i==1 else .10)
for i,(x,y,a,b) in enumerate([(.27,-2.30,.45,.33),(-1.15,-2.05,.33,.4),(-.695,-.515,.155,.105),(-.074,2.995,.15,.185),(.734,1.795,.075,.09),(1.61,1.9,.06,.25),(1.74,1.9,.06,.25),(1.888,3.15,.11,.15),(2.04,2.13,.125,.1)]):mark('箱','箱'+str(i+1),x,y,a,b)
mark("箱","工作台下小纸箱",.48,-1.791,.16,.115)
for group,x,y,a,b in [('书',.75,1.45,.17,.13),('书',2.05,1.95,.2,.5),('杯',.50,1.36,.05,.05),('瓶',1.662,3.131,.09,.09),('路由器',2.19,-.36,.11,.14),('线',2.16,-.62,.16,.20),('插座',2.31,-.81,.02,.115),('开关',2.31,-1.27,.01,.05),('画',-1.56,1.7,.03,.8),('枕',2.15,-1.625,.13,.175),('栏杆',.36,3.38,1.96,.04),('窗',.36,3.57,1.96,.04),('窗',1.825,-10.44,2.675,.05),('窗',-.165,-2.67,1.435,.04),('对联',1.80,-4.34,.89,.04),('福字',.66,-4.74,.28,.35),('机械臂',-.99,-2.12,.6,.5),('灯',1.25,-7.96,.3,2.08)]:
 mark(group,group+str(len(T)),x,y,a,b)
def kind(s):
 if re.search('笔记本|笔电|laptop',s):return '笔记本'
 if re.search('显示器|屏幕|显示屏',s):return '显示器'
 if s=='电脑':return '电脑'
 for pat,g in [('椅|凳','椅'),('桌|工作台','桌'),('沙发','沙发'),('盆栽|植物|绿植|花盆','植物'),('柜|书架','柜'),('箱|盒','箱'),('文件|书本|^书$|本子','书'),('图画|字画|挂画|^画$','画'),('窗|百叶','窗'),('电线|网线','线'),('枕','枕'),('瓶','瓶'),('插座|插排','插座'),('杯','杯'),('福字','福字'),('对联','对联'),('灯','灯')]:
  if re.search(pat,s):return g
 return s
def score(objects,origin):
 x,y,a,_=origin
 hits=defaultdict(list);errors=[]
 for o in objects:
  u=x+math.cos(a)*o['x']-math.sin(a)*o['y'];v=y+math.sin(a)*o['x']+math.cos(a)*o['y']
  g=kind(o['label'])
  q=(o['id'],o['label'],round(u,2),round(v,2))
  dist,cen,key=min(((math.hypot(max(0,abs(u-x0)-w),max(0,abs(v-y0)-h)),math.hypot(u-x0,v-y0),k)
   for group,k,x0,y0,w,h,big in T if g==group or g=='电脑' and group in ('显示器','笔记本')), default=(99,99,None))
  if dist>.18:errors.append(q)
  else:hits[key].append((round(cen,3),*q))
 gaps=[v[0] for h in hits.values() for v in h]
 return dict(total=len(objects),error=len(errors),dup=sum(len(h)-1 for h in hits.values()),miss=[k for _,k,*_,large in T if large and k not in hits],median=round(statistics.median(gaps),3) if gaps else None,maximum=max(gaps,default=None),laptops=[len(hits.get('笔记本'+str(i),[])) for i in (1,2)],hits=hits,errors=errors)
