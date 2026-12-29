import copy
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from keyframe_fixtures import PNG
from spatial_director.cinematic_keyframes import autonomous as a, library, h3_adapter
from spatial_director.cinematic_keyframes.unified_nodes import SpatialDirectorVisionDirectorV2, SpatialDirectorKeyframeControlV2


def timeline(shots=1, times=None):
    times = times or [[('K01', 0.0)]]
    duration = shots * 2.0
    return {'schema': a.TIMELINE_SCHEMA, 'fps': 24, 'duration_s': duration, 'prompt': 'A scene unfolds.',
        'shots': [{'shot_id': f'S{i+1:02}', 'start_s': i*2.0, 'end_s': (i+1)*2.0,
            'transition_in': 'START' if i == 0 else 'CUT',
            'keyframes': [{'card_id': code, 'time_s': t, 'role': 'START' if j == 0 else 'ACTION'}
                          for j, (code, t) in enumerate(times[i])]} for i in range(shots)]}


def take(duration=2):
    return {'duration_s': duration, 'take_id': 'take-1'}


def native(positive, latent, frame_index, vae, image):
    return [[embedding, {**meta, 'minimax_keyframes': [*meta.get('minimax_keyframes', []),
              {'resolved_frame_index': frame_index}]}] for embedding, meta in positive]


class AutonomousTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {'SPATIALDIRECTOR_SHOT_LIBRARY_ROOT': self.tmp.name})
        self.env.start()
        library.add_images('TEST', [{'filename': f'{i}.png', 'data': PNG} for i in range(7)])
        self.manifest = library.copy_manifest_for_runtime('TEST', enabled=True)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def pack(self, doc):
        return a.build_autonomous_keyframe_data(doc, self.manifest, take(doc['duration_s']))

    def run_guides(self, doc, positive=None, frames=243, add=native):
        packet = a.load_autonomous_keyframe_data(self.pack(doc))
        positive = positive if positive is not None else [[object(), {'minimax_refs': [object() for _ in range(9)], 'audio': object()}]]
        with mock.patch.object(h3_adapter, 'latent_size', return_value={'frames': frames}), \
             mock.patch.object(h3_adapter, 'load_image', return_value=object()), \
             mock.patch.object(h3_adapter, 'add_guide', side_effect=add):
            # attach_guides default loader is bound at definition, so provide a test loader.
            original = h3_adapter.attach_guides
            with mock.patch.object(h3_adapter, 'attach_guides', side_effect=lambda *args, **kw: original(*args, loader=lambda *x: object(), **kw)):
                return a.execute_autonomous(positive, object(), object(), packet)

    def test_one_and_five_keys_repeated_card(self):
        self.assertEqual(len(json.loads(self.pack(timeline()))['guides']), 1)
        doc = timeline(times=[[('K01',0),('K02',.25),('K01',.5),('K04',1),('K05',1.5)]])
        self.assertEqual([g['frame_index'] for g in json.loads(self.pack(doc))['guides']], [0,6,12,24,36])
        self.assertEqual(len(self.run_guides(doc)[1]['guides']), 5)

    def test_two_and_four_shots(self):
        doc = timeline(2, [[('K01',0),('K02',.5),('K03',1)], [('K04',2),('K05',2.5),('K06',3)]])
        result, output, text = self.run_guides(doc)
        self.assertEqual([x['frame_index'] for x in output['guides']], [0,12,24,48,60,72])
        self.assertIn('CUT | 048', text)
        doc = timeline(4, [[('K01',0)],[('K02',2)],[('K03',4)],[('K04',6)]])
        self.assertEqual(len(json.loads(self.pack(doc))['shots']), 4)

    def test_example_and_latent_tail(self):
        doc = {'schema':a.TIMELINE_SCHEMA,'fps':24,'duration_s':10.,'prompt':'Example', 'shots':[
            {'shot_id':'S01','start_s':0.,'end_s':6.,'transition_in':'START','keyframes':[
                {'card_id':c,'time_s':t,'role':r} for c,t,r in [('K01',0.,'START'),('K02',1.5,'ACTION'),('K03',3.5,'ACTION'),('K05',5.,'END')]]},
            {'shot_id':'S02','start_s':6.,'end_s':10.,'transition_in':'CUT','keyframes':[
                {'card_id':c,'time_s':t,'role':r} for c,t,r in [('K06',6.,'START'),('K07',8.,'ACTION')]]}]}
        out, data, text = self.run_guides(doc)
        self.assertEqual([g['frame_index'] for g in data['guides']], [0,36,84,120,144,192])
        self.assertIn('H3 LATENT FRAMES: 243', text)
        with self.assertRaisesRegex(ValueError, 'shorter'): self.run_guides(doc, frames=239)

    def test_invalid_timing_and_missing_cards(self):
        for doc in [timeline(times=[[('K99',0)]]), timeline(times=[[('K01',0),('K02',.01)]]),
                    timeline(times=[[('K01',0),('K02',2)]]), timeline(times=[[('K01',.1)]])]:
            with self.subTest(doc=doc), self.assertRaises(ValueError): self.pack(doc)
        doc = timeline(); doc['shots'][0]['start_s'] = .1
        with self.assertRaises(ValueError): self.pack(doc)
        doc = timeline(); doc['shots'][0]['keyframes'][0]['time_s'] = float('nan')
        with self.assertRaises(ValueError): self.pack(doc)

    def test_half_up(self):
        doc = timeline(times=[[('K01',0),('K02',0.5/24)]])
        self.assertEqual(json.loads(self.pack(doc))['guides'][1]['frame_index'],1)

    def test_corrupt_file_and_uuid(self):
        data = json.loads(self.pack(timeline()))
        data['guides'][0]['card_uuid'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'UUID|mismatch'): a.load_autonomous_keyframe_data(json.dumps(data))
        path = library.image_path('TEST', self.manifest['cards'][0]); path.write_bytes(b'bad')
        with self.assertRaises(ValueError): self.pack(timeline())
        changed = library.load_manifest('TEST')
        changed['cards'][0]['sha256'] = hashlib.sha256(b'bad').hexdigest()
        library.save_manifest('TEST', changed)
        self.manifest = library.copy_manifest_for_runtime('TEST', enabled=True)
        with self.assertRaisesRegex(ValueError, 'readable image'): self.pack(timeline())

    def test_references_audio_and_latent(self):
        refs = [object() for _ in range(9)]; audio = object(); embed = object(); latent = object()
        positive = [[embed, {'minimax_refs': refs, 'audio': audio}]]
        result, _, text = self.run_guides(timeline(), positive)
        self.assertIs(result[0][0], embed); self.assertIs(result[0][1]['minimax_refs'], refs)
        self.assertIs(result[0][1]['audio'], audio); self.assertNotIn('minimax_keyframes', positive[0][1])
        self.assertIn('AUDIO: PRESERVED', text)

    def test_existing_guide_and_partial_failure(self):
        positive = [[object(), {'minimax_keyframes':[{'resolved_frame_index':0}]}]]
        with self.assertRaisesRegex(ValueError, 'conflicts'): self.run_guides(timeline(), positive)
        doc = timeline(times=[[('K01',0),('K02',1)]])
        with mock.patch.object(h3_adapter, 'existing_guides', return_value=[{'resolved_frame_index': 10, 'frames': 20}]):
            with self.assertRaisesRegex(ValueError, 'conflicts'): self.run_guides(doc)
        doc = timeline(times=[[('K01',0),('K02',1)]])
        def failing(pos, lat, idx, vae, image):
            if idx: raise ValueError('failure')
            return native(pos, lat, idx, vae, image)
        positive = [[object(), {}]]
        with self.assertRaises(ValueError): self.run_guides(doc, positive, add=failing)
        self.assertNotIn('minimax_keyframes', positive[0][1])

    def test_native_wrong_index_fails(self):
        def wrong(pos, lat, idx, vae, image): return native(pos, lat, idx+1, vae, image)
        with self.assertRaisesRegex(ValueError, 'indexes'): self.run_guides(timeline(), add=wrong)

    def test_manual_node_no_scene_or_llm_and_cache(self):
        packet = '[SCENE LOCK]\nRoom\n[TAKE PROMPT]\nAction\n[TAKE PACKET JSON]\n' + json.dumps({'project_id':'p','scene_id':'s','take_id':'t','duration_s':2}) + '\n[/TAKE PACKET JSON]'
        doc = timeline(); raw = json.dumps(doc)
        with mock.patch('spatial_director.cinematic_keyframes.vision_director.direct', side_effect=AssertionError('LLM called')):
            out = SpatialDirectorVisionDirectorV2.execute('', '', packet, library='TEST', autonomous=True, autonomous_timeline=raw)
        self.assertEqual(out.args[0], doc['prompt'])
        self.assertEqual(json.loads(out.args[1])['schema'], a.DATA_SCHEMA)
        doc['shots'][0]['keyframes'].append({'card_id':'K02','time_s':1,'role':'ACTION'})
        f1 = SpatialDirectorVisionDirectorV2.fingerprint_inputs(storyboard_input=packet, library='TEST', autonomous=True, autonomous_timeline=raw)
        f2 = SpatialDirectorVisionDirectorV2.fingerprint_inputs(storyboard_input=packet, library='TEST', autonomous=True, autonomous_timeline=json.dumps(doc))
        self.assertNotEqual(f1,f2)
        result = SpatialDirectorVisionDirectorV2.execute('', '', packet, library='TEST', autonomous=True)
        self.assertIn('[AUTONOMOUS_ANALYSIS]', result.result[2])

    def test_stock_add_guide_without_debug_data(self):
        from test_h3_keyframe_adapter import empty_latent, FakeVideoVAE, conditioning
        doc = timeline(times=[[('K01', 0), ('K02', 1)]])
        latent, _ = empty_latent(48)
        samples = latent['samples']
        versions = [tensor._version for tensor in samples.tensors]
        positive = conditioning([{'kind': 'image', 'id': n} for n in range(9)])
        original_refs = positive[0][1]['minimax_refs']
        result = SpatialDirectorKeyframeControlV2.execute(positive, latent, FakeVideoVAE(), self.pack(doc))
        self.assertEqual([g['resolved_frame_index'] for g in result.args[0][0][1]['minimax_keyframes']], [0,24])
        self.assertIs(result.args[0][0][1]['minimax_refs'], original_refs)
        self.assertIn('DEBUG_DATA: NOT REQUIRED', result.args[2])
        self.assertIs(latent['samples'], samples)
        self.assertEqual([tensor._version for tensor in samples.tensors], versions)

    def test_replace_photo_for_one_occurrence_preserves_timing_and_prompt(self):
        from test_h3_keyframe_adapter import empty_latent, FakeVideoVAE, conditioning
        doc = timeline(times=[[('K01',0),('K01',0.5),('K02',1)]])
        packed = self.pack(doc)
        latent, _ = empty_latent(48)
        def execute(overrides='', packet=packed):
            return SpatialDirectorKeyframeControlV2.execute(conditioning(), latent, FakeVideoVAE(),
                                                          packet, photo_overrides=overrides)
        original = execute()
        editor = original.ui['sd_photo_editor'][0]
        card = editor['cards'][3]
        def selection(target):
            return json.dumps({'scope':editor['scope'], 'choices':{'1':target}})
        recorded = []
        attach = h3_adapter.attach_guides
        def attach_recording(*args, **kwargs):
            def load(path, checksum):
                recorded.append((path.name, checksum))
                return h3_adapter.load_image(path, checksum)
            return attach(*args, loader=load, **kwargs)
        with mock.patch.object(h3_adapter, 'attach_guides', side_effect=attach_recording):
            result = execute(selection(card))
        rows = json.loads(result.args[1])['guides']
        self.assertEqual([(g['code'],g['frame_index']) for g in rows],[('K01',0),('K04',12),('K02',24)])
        self.assertEqual(recorded[1], (self.manifest['cards'][3]['image_file'],card['sha256']))
        self.assertEqual([r['resolved_frame_index'] for r in result.args[0][0][1]['minimax_keyframes']], [0,12,24])
        self.assertEqual(result.ui['sd_photo_editor'][0], editor)
        self.assertEqual(json.loads(packed)['prompt'], doc['prompt'])
        self.assertIn('Manual photo', result.args[2])
        with self.assertRaisesRegex(ValueError, 'changed or is disabled'):
            execute(selection({**card, 'sha256':'bad'}))
        other = self.pack({**doc, 'prompt':'A different scene.'})
        fresh = execute(selection(card), other)
        self.assertEqual(json.loads(fresh.args[1])['guides'][1]['code'],'K01')

    def test_gallery_revision_changed(self):
        data = self.pack(timeline())
        library.update_card('TEST', self.manifest['cards'][0]['card_id'], enabled=False)
        with self.assertRaisesRegex(ValueError, 'gallery changed'): a.load_autonomous_keyframe_data(data)

if __name__ == '__main__': unittest.main()
