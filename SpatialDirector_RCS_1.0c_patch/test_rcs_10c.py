"""Verify the upgrade against a private, caller-supplied semantic facts export.
No fixture data are bundled; regression expectations below refer to generic
properties and the actual supplied registry, not hardcoded scene names.
"""
import json,sys,unittest,copy,math
from pathlib import Path
from rcs_shot_projection import Projection,span
from install_rcs_10c import rewrite
FIXTURE=sys.argv.pop(1)
class Tests(unittest.TestCase):
    def setUp(self):
        self.r=json.loads(Path(FIXTURE).read_text(encoding='utf-8-sig'))['registry'];self.p=Projection(self.r)
    def test_visible_entities_and_vertical_extents(self):
        total=0
        for sh in self.r['shots']:
            s=sh['shot_id'];lines,claims,cast=self.p.shot(s);ids={i for c in claims for i in c.facts}
            for f in self.r['facts']:
                if f.get('shot_id')!=s or f['predicate']!='visibility' or f['value']['category']!='V':continue
                e=f['subject_id'];ent=self.p.entity(e)
                if ent['kind'] in ('opening','placeholder'):continue
                self.assertIn(f['fact_id'],ids)
                b=self.p.i.one(s,e,'screen_bounds');self.assertIn(b['fact_id'],ids)
                if ent['kind']=='character':
                    line=next(l for l in lines if l.startswith(self.p.name(e)+' | <Subject'))
                    self.assertIn('vertical extent '+span(b['value'],'y'),line)
                    total+=1
        self.assertGreater(total,0)
    def test_optics_events(self):
        expected=[f for f in self.r['facts'] if f['predicate']=='camera_move' and 'FOV' in str(f['value'].get('detail'))]
        got=[c for sh in self.r['shots'] for c in self.p.temporal_supplement(sh['shot_id']) if c.kind=='optics_change']
        self.assertEqual({f['fact_id'] for f in expected},{i for c in got for i in c.facts})
        self.assertTrue(all('vertical field of view' in c.text for c in got))
    def test_projection_events_do_not_invent_visible_exit(self):
        got=[c for sh in self.r['shots'] for c in self.p.temporal_supplement(sh['shot_id']) if c.kind=='projection_change']
        expected=[f for f in self.r['facts'] if f['predicate']=='visibility_change' and f['value'].get('after') in ('BEHIND','B','NEAR_CLIP') and self.p.entity(f['subject_id'])['kind']=='character']
        self.assertEqual({f['fact_id'] for f in expected},{i for c in got for i in c.facts})
        for c in got:self.assertIn('not a confirmed visible entrance or exit',c.text)
    def test_narrow_range(self):
        self.assertEqual(span({'x_min':.136,'x_max':.142}),'13.6–14.2%')
    def test_world_wall_order(self):
        claims=self.p.wall_equipment();evidence={k for c in claims for k in c.facts}
        for f in self.r['facts']:
            if f['predicate']=='relative_position' and f['value'].get('relation')=='near_wall' and not f.get('shot_id'):
                self.assertIn(f['fact_id'],evidence)
    def test_wall_labels_distinct(self):
        labels=[self.p.wall(e['source_id']) for e in self.r['entities'] if e['kind']=='wall']
        self.assertEqual(len(labels),len(set(labels)))
    def test_all_supported_offsets_are_evidence_bound(self):
        for c in self.p.support_relations():
            fs=[self.p.i.by_id[k] for k in c.facts];self.assertEqual(sum(f['predicate']=='support' for f in fs),2)
            self.assertEqual(sum(f['predicate']=='physical_position' for f in fs),2)
            self.assertIn('centre offset',c.text)
    def test_station_nearest_object_preserved(self):
        claims=self.p.staging();evidence={k for c in claims for k in c.facts}
        for f in self.r['facts']:
            if f['predicate']=='relative_position' and f['value'].get('relation')=='nearest_object' and f['subject_id'] in self.p.i.station:
                self.assertIn(f['fact_id'],evidence)
    def test_qualified_object_identity_consistent(self):
        for k,e in self.p.i.entities.items():
            name=self.p.name(k)
            if '(along ' not in name:continue
            self.assertIn('(along ',name)
            for sh in self.r['shots']:
                s=sh['shot_id']
                if self.p.visible(s,k):self.assertIn(name,self.p.object_clause(s,k).text)
    def test_installer_exact_markers_and_compile(self):
        # A synthetic syntax harness tests the transformations and fail-closed
        # behavior, NOT a run of the full ComfyUI serializer.
        src='''def serialize(registry, realizer, analysis):
    lines = ['RESOLVED CINEMATIC SCENE v1.0b']
    realizer._world()
    world_fragments = list(realizer.fragments)
    for fragment in world_fragments:
        if fragment.template_id in ('world_extent_v1', 'wall_groups_v1', 'wall_equipment_v1'):
            pass
    room_extent = _room_extent_text(registry, realizer, support_id, support_box, support_label)
    from .rcs_projection_bridge import make_projection
    projection = make_projection(registry, realizer, analysis)
    world_claims = projection.staging()
    for shot in registry.shots:
        perf = 'Authored direction (spatial wording is unverified; '
        changes.extend(_raster_changes(view, states, {k: e.label for k, e in entities.items()}, fps, character_ids=character_ids))
        if changes:
            lines.append('CHANGES: ' + ' '.join(changes))
'''
        changed=rewrite(src);compile(changed,'synthetic_harness','exec');self.assertIn('v1.0c',changed);self.assertEqual(changed.count('projection = make_projection'),1)
        with self.assertRaises(ValueError):rewrite(changed)
if __name__=='__main__':unittest.main(verbosity=2)
