import sys, json
sys.path.insert(0, 'tests')
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.scene_projection import scene_projection

doc=scene(objects=[box('desk','Desk',(-1,0,3),(1,.8,1)),box('lamp','Lamp',(1,0,4),(.4,1.8,.4)),box('cabinet','Cabinet',(2,0,6),(1,2,.5))],walls=[box('wall','Wall',(0,0,8),(10,3,.2))],characters=[character('person','Person',(0,0,4))])
for mode in ('static','moving'):
    keys=[keyframe(0,(0,1.5,-1),(0,1.3,4),60)]
    if mode == 'moving': keys.append(keyframe(10,(3,1.5,0),(0,1.3,4),60))
    a,_=analyze(doc,camera_doc([shot('s',0,10,keys)],10),10)
    encoded=json.dumps(scene_projection(a),ensure_ascii=False,separators=(',',':')).encode('utf-8')
    print(mode,len(encoded))
