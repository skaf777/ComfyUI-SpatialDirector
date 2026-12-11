"""Independent checks against a real semantic_facts/2 fixture and the hand-written RCS.
Run with the private fixture and golden RCS paths; they are not bundled or uploaded.
"""
import argparse
import copy
import json
from pathlib import Path
import re
import sys
import unittest
from rcs_shot_projection import Projection, local_footprint, camera_station_relation

FIXTURE=None
GOLDEN=None


def real():return json.loads(Path(FIXTURE).read_text(encoding='utf-8-sig'))['registry']


def f(registry,shot,subject,predicate,value):
    found=next((x for x in registry['facts'] if x.get('shot_id')==shot and x['subject_id']==subject and x['predicate']==predicate),None)
    if found is None:
        found={'fact_id':f'test_{len(registry["facts"])}','shot_id':shot,'subject_id':subject,'predicate':predicate,'value':value};registry['facts'].append(found)
    else:found['value']=value
    return found


class ProjectionTests(unittest.TestCase):
    def setUp(self):self.r=real();self.p=Projection(self.r)
    def test_manual_reference_cast(self):
        golden=Path(GOLDEN).read_text(encoding='utf-8-sig');sections=re.split(r'^SHOT \d+ \| ',golden,flags=re.M)[1:]
        self.assertEqual(len(sections),len(self.r['shots']))
        total=0
        for sec,shot in zip(sections,self.r['shots']):
            cast=sec.split('CAST',1)[1].split('COMPOSITION:',1)[0]
            wanted=[int(m.group(1)) for m in re.finditer(r'(?m)^\w+ \| <Subject (\d+)> \| Picture \d+ \| (?!outside|no confirmed|behind)',cast)]
            lines,claims,ids=self.p.shot(shot['shot_id']);actual=[self.p.numbers[k] for k in ids]
            self.assertEqual(actual,wanted,(shot['shot_id'],actual,wanted));total+=len(ids)
            # Time comes from actual frame membership, not rounded storyboard time.
            expected=re.match(r'(\d+\.\d+)–(\d+\.\d+) s',sec)
            frames=shot['frame_indices'];fps=self.r['fps']
            self.assertAlmostEqual(frames[0]/fps,float(expected.group(1)),places=3)
            self.assertAlmostEqual((frames[-1]+1)/fps,float(expected.group(2)),places=3)
            for claim in claims:self.assertTrue(all(k in self.p.i.by_id for k in claim.facts))
        self.assertEqual(total,11)
    def test_reference_bindings_from_real_registry(self):
        text=Path(GOLDEN).read_text(encoding='utf-8-sig')
        for e in self.p.i.characters:
            k=e['source_id'];m=re.search(r'^'+re.escape(e['label'])+r' \| <Picture (\d+)> \| <Subject (\d+)> \| (\w+) mannequin',text,re.M)
            self.assertIsNotNone(m);self.assertEqual(int(m.group(1)),e['picture']);self.assertEqual(int(m.group(2)),self.p.numbers[k]);self.assertEqual(m.group(3),self.p.reference_colour(k))
    def test_golden_depths(self):
        golden=Path(GOLDEN).read_text(encoding='utf-8-sig');sections=re.split(r'^SHOT \d+ \| ',golden,flags=re.M)[1:]
        for sec,shot in zip(sections,self.r['shots']):
            cast=sec.split('CAST',1)[1].split('COMPOSITION:',1)[0]
            for line in cast.splitlines():
                m=re.search(r'^(.+?) \| <Subject \d+> \| Picture \d+ \|.*?depth ([\d.]+) m',line)
                if m:
                    k=next(e['source_id'] for e in self.p.i.characters if e['label']==m.group(1))
                    self.assertAlmostEqual(float(self.p.depth(shot['shot_id'],k)),float(m.group(2)),delta=.02)
    def test_world_stations_and_pairs(self):
        c=self.p.staging();t=' '.join(x.text for x in c)
        self.assertIn('Chara and Tair share the same north side',t)
        self.assertIn('Niza and Irma share the same south side',t)
        self.assertIn('Niza and Tair stand opposite one another across',t)
        self.assertIn('Chara and Irma stand opposite one another across',t)
        self.assertNotIn('Chara and Tair stand opposite one another across',t)
        self.assertIn('with Central research workstation on the anatomical left',t)
        self.assertIn('with Central research workstation on the anatomical right',t)
    def test_golden_final_shot(self):
        lines,claims,cast=self.p.shot('shot_04');t='\n'.join(lines)
        self.assertEqual(cast,['chara','irma','niza']);self.assertIn('nearly horizontally, receding toward screen-left',t)
        self.assertIn('Niza | <Subject 1> | Picture 1 | screen-extreme-right',t)
        self.assertIn('outside the frame at opening',t)
        self.assertNotIn('throughout',t)
    def test_missing_axis_not_invented(self):
        self.assertIsNone(self.p.i.one('shot_01',self.p.i.support_id(),'screen_axis'))
        lines,_,_=self.p.shot('shot_01');self.assertNotIn('long axis projects',lines[0])
    def test_single_cast_does_not_assert_whole_shot(self):
        lines,_,cast=self.p.shot('shot_03');t='\n'.join(lines)
        self.assertEqual(cast,['tair']);self.assertIn('near-plane visibility unresolved',t);self.assertNotIn('throughout',t)
        self.assertIn('transparent appearance',t);self.assertNotIn('is seen through',t)
    def test_sector_end_corner_inside_and_rotated(self):
        e={'x_m':0.,'z_m':0.,'width_m':3.2,'depth_m':1.5,'yaw_deg':0.}
        self.assertEqual(local_footprint(e,(-2.55,1.55,.001))['sector'],'end')
        self.assertEqual(local_footprint(e,(-2.55,1.55,-.001))['sector'],'end')
        self.assertEqual(local_footprint(e,(-2.55,1.55,-1.))['sector'],'corner')
        self.assertEqual(local_footprint(e,(1.,1.55,.1))['sector'],'inside')
        self.assertEqual(local_footprint(e,(1.,1.55,-2.))['sector'],'side')
        e['yaw_deg']=90.;self.assertEqual(local_footprint(e,(0.,1.55,-2.55))['sector'],'end')
    def test_west_end_latest_report_regression(self):
        # The four depths and horizontal bounds are from the latest user RCS.
        # Vertical bounds and exact lateral camera coordinate are synthetic; this
        # is a controlled regression case, not a reconstruction of its hidden data.
        r=self.r;s='shot_03';a=self.p.i.support_id();obj=self.p.entity(a)
        for z in (-.001,.001):
            cv=copy.deepcopy(self.p.i.value(s,'camera','camera_relation'));cv.update(x_m=obj['x_m']-obj['width_m']/2-.95,z_m=z,direction_world='east',target_x_m=3.,target_z_m=z,y_m=1.55,target_y_m=1.,fov_y_deg=55.)
            f(r,s,'camera','camera_relation',cv)
            for k,depth,x0,x1,y0,y1 in [('tair',1.41,0,.20,.17,1),('chara',3.80,.33,.40,.39,.64),('irma',3.75,.63,.68,.39,.67),('niza',1.38,.80,1,.31,1)]:
                f(r,s,k,'visibility',{'category':'V','basis':'raster_visible','projection_status':'visible'})
                f(r,s,k,'screen_bounds',{'x_min':x0,'x_max':x1,'y_min':y0,'y_max':y1,'bounds_type':'visible'})
                f(r,s,k,'depth',{'centre_m':depth})
            p=Projection(r);lines,claims,cast=p.shot(s);t='\n'.join(lines)
            self.assertEqual(cast,['tair','chara','irma','niza'])
            self.assertIn('off the west short end',t)
            self.assertIn('Tair and Niza (1.38–1.41 m); then Chara and Irma (3.75–3.8 m)',t)
            self.assertNotIn('on the same long-edge side as the camera',t);self.assertNotIn('across the long sides from the camera',t)
            self.assertNotIn('Along the camera line',t)
    def test_final_shot_overlap_latest_report(self):
        r=self.r;s='shot_04'
        for y in [(.1,.27),(.40,.57)]:
            f(r,s,'chara','screen_bounds',{'x_min':.44,'x_max':.56,'y_min':.30,'y_max':.85,'bounds_type':'visible'})
            f(r,s,'niza','screen_bounds',{'x_min':.50,'x_max':.55,'y_min':y[0],'y_max':y[1],'bounds_type':'visible'})
            f(r,s,'chara','depth',{'centre_m':2.21});f(r,s,'niza','depth',{'centre_m':5.21})
            p=Projection(r);claims=p.overlap_claims(s,['chara','niza']);self.assertEqual(len(claims),1);t=claims[0].text
            self.assertIn('farther centre depth by 3 m',t)
            if y[1]<.3:self.assertIn('without rectangle overlap',t)
            else:self.assertIn('visible rectangles overlap',t)
            self.assertNotIn('hidden by',t)
    def test_moving_character_world_station_not_reused(self):
        f(self.r,'shot_02','chara','character_move',{'kind':'character_move'})
        p=Projection(self.r);self.assertIsNotNone(p.i.station_at('shot_01','chara'));self.assertIsNone(p.i.station_at('shot_02','chara'))
    def test_invalid_bounds_fail_closed(self):
        f(self.r,'shot_01','chara','screen_bounds',{'x_min':.75,'x_max':.70,'y_min':.33,'y_max':.57})
        with self.assertRaises(ValueError):Projection(self.r).shot('shot_01')
    def test_conflicting_bounds_fail_closed(self):
        orig=self.p.i.one('shot_01','chara','screen_bounds');extra=copy.deepcopy(orig);extra['fact_id']='conflict';extra['value']['x_min']=.11;self.r['facts'].append(extra)
        with self.assertRaises(ValueError):Projection(self.r).shot('shot_01')
    def test_no_anchor_scene(self):
        r=copy.deepcopy(self.r);r['facts']=[f for f in r['facts'] if f['predicate'] not in ('support','relative_position','containment','screen_axis')]
        p=Projection(r);self.assertIsNone(p.i.support_id());lines,_,cast=p.shot('shot_01');self.assertEqual(len(cast),4);self.assertTrue(lines[0].startswith('CAMERA:'))
        self.assertIn('Initial world centre:', ' '.join(x.text for x in p.staging()))
    def test_repeated_result_is_deterministic(self):
        for s in self.r['shots']:
            a=self.p.shot(s['shot_id']);b=Projection(self.r).shot(s['shot_id']);self.assertEqual(a,b)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('fixture');ap.add_argument('golden');args=ap.parse_args();FIXTURE=args.fixture;GOLDEN=args.golden
    unittest.main(argv=[sys.argv[0]],verbosity=2)
