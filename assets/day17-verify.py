"""연속 좌표 box·NMS·시간 환산의 자체 예제를 검산한다."""
import math
anchor=(50,40,20,10); delta=(.1,-.2,math.log(2),math.log(.5))
x,y,w,h=anchor;tx,ty,tw,th=delta
pred=(x+w*tx,y+h*ty,w*math.exp(tw),h*math.exp(th))
assert pred==(52,38,40,5)
px,py,pw,ph=pred
encoded=((px-x)/w,(py-y)/h,math.log(pw/w),math.log(ph/h))
assert all(abs(a-b)<1e-12 for a,b in zip(encoded,delta))
assert (px-pw/2,py-ph/2,px+pw/2,py+ph/2)==(32,35.5,72,40.5)
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
 area=lambda x:(x[2]-x[0])*(x[3]-x[1])
 return inter/(area(a)+area(b)-inter)
boxes=[(0,0,10,10),(1,1,11,11),(20,20,30,30)]
scores=[.9,.8,.7];order=sorted(range(3),key=lambda i:-scores[i]);keep=[]
while order:
 i=order.pop(0);keep.append(i);order=[j for j in order if iou(boxes[i],boxes[j])<=.5]
assert keep==[0,2] and abs(iou(boxes[0],boxes[1])-81/119)<1e-12
assert 141+10+47==198
print('box:',pred,'IoU:',iou(boxes[0],boxes[1]),'NMS:',keep,'FPS:',1000/198)
print('PASS')
